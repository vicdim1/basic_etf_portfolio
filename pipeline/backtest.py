"""Section 6. Backtest: replay each portfolio through the ml4t-backtest engine, with or without costs."""

import polars as pl
from ml4t.backtest import BacktestConfig, DataFeed, Engine, ExecutionMode, RebalanceConfig, Strategy, TargetWeightExecutor
from ml4t.backtest.config import ExecutionPrice, RebalanceMode, ShareType, SlippageType
from ml4t.backtest.execution import LinearImpact

from .data import assert_development_only


def make_backtest_inputs(bt: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The two tables the backtest engine needs, for one portfolio. Development rows only.

    prices    one row per ETF per day: actual open, high, low, close, and the lagged volume
              (the previous session's volume, the only one known at the open).
    signals   one row per ETF per trade day: the weight to hold from then on.
              A trade day is the session after a rebalance date: decide at the close, trade at the next open.
    """
    development = bt.filter(pl.col("data_split") == "is_development")
    assert_development_only(development, "backtest inputs")

    prices = development.select(
        "timestamp",
        "symbol",
        pl.col("market_open").alias("open"),
        pl.col("market_high").alias("high"),
        pl.col("market_low").alias("low"),
        pl.col("market_close").alias("close"),
        "volume",
    )
    # each session and the one after it
    sessions = (
        development.select("timestamp").unique().sort("timestamp")
        .with_columns(pl.col("timestamp").shift(-1).alias("trade_timestamp"))
    )
    signals = (
        development.filter(pl.col("rebalance_flag"))
        .join(sessions, on="timestamp")
        .filter(pl.col("trade_timestamp").is_not_null())          # a rebalance on the last session has no trade day
        .select(
            pl.col("trade_timestamp").alias("timestamp"),
            "symbol",
            pl.col("weight").alias("target_weight"),
            pl.lit(True).alias("rebalance_target"),
        )
        .sort("timestamp", "symbol")
    )
    return prices, signals


class WeightStrategy(Strategy):
    """Hands each trade day's target weights to the engine. All share arithmetic is the engine's."""

    def __init__(self) -> None:
        self.executor = TargetWeightExecutor(
            RebalanceConfig(
                allow_fractional=True,
                max_single_weight=1.0,                 # the limits were already applied in section 5
                max_gross_leverage=1.0,
                rebalance_mode=RebalanceMode.SNAPSHOT,
            )
        )

    def on_data(self, timestamp, data, context, broker) -> None:
        # no signals today: do nothing, keep holding
        if not any(bar.get("signals", {}).get("rebalance_target") for bar in data.values()):
            return
        targets = {
            asset: float(bar.get("signals", {}).get("target_weight", 0.0))
            for asset, bar in data.items()
        }
        self.executor.execute(targets, data, broker)


def run_backtest(
    bt: pl.DataFrame,
    initial_cash: float,
    cost_model: dict | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Replay one portfolio through the backtest engine, development dates only.

    Orders are filled at the open of the trade day and the portfolio is valued at each day's open.

    cost_model   None for free trading, or dict(spread_bps, impact_coefficient):
                   participation    = shares traded / previous session's volume
                   impact per share = impact_coefficient x participation x open
                   buy fill         = (open + impact) x (1 + spread_bps / 10,000); a sell is the mirror image

    Returns:
      daily   timestamp, net_return (after costs), transaction_cost (cost / previous day's value),
              gross_return (net_return + transaction_cost), value (per unit invested, after costs)
      fills   one row per trade
    """
    prices, signals = make_backtest_inputs(bt)
    feed = DataFeed(prices_df=prices, signals_df=signals, price_col="open")
    config = BacktestConfig(
        initial_cash=float(initial_cash),
        execution_price=ExecutionPrice.OPEN,
        mark_price=ExecutionPrice.OPEN,
        execution_mode=ExecutionMode.SAME_BAR,         # the one-session wait is already in the signals
        share_type=ShareType.FRACTIONAL,
        rebalance_mode=RebalanceMode.SNAPSHOT,
        skip_cash_validation=True,
        slippage_type=SlippageType.PERCENTAGE if cost_model else SlippageType.NONE,
        slippage_rate=cost_model["spread_bps"] / 10_000 if cost_model else 0.0,
    )
    impact = LinearImpact(coefficient=cost_model["impact_coefficient"]) if cost_model else None
    result = Engine(feed, WeightStrategy(), config, market_impact_model=impact).run()

    daily = result.to_equity_dataframe().select(
        "timestamp",
        pl.col("return").alias("net_return"),
        (pl.col("equity") / initial_cash).alias("value"),
    )
    fills = result.to_fills_dataframe()

    # cost of a fill = how far the fill price is from the open, on the losing side, x shares
    worse_by = (
        pl.when(pl.col("side") == "buy")
        .then(pl.col("price") - pl.col("reference_price"))
        .otherwise(pl.col("reference_price") - pl.col("price"))
        .clip(lower_bound=0.0)
    )
    cost_per_day = (
        fills.with_columns((worse_by * pl.col("quantity").abs() + pl.col("commission")).fill_null(0.0).alias("cost_money"))
        .group_by("timestamp")
        .agg(pl.col("cost_money").sum())
        .with_columns(pl.col("timestamp").dt.replace_time_zone("UTC"))
    )
    daily = (
        daily.join(cost_per_day, on="timestamp", how="left")
        .with_columns(
            pl.col("cost_money").fill_null(0.0),
            pl.col("value").shift(1).fill_null(1.0).alias("previous_value"),
        )
        .with_columns(
            (pl.col("cost_money") / (pl.col("previous_value") * initial_cash)).clip(lower_bound=0.0).alias("transaction_cost")
        )
        .with_columns((pl.col("net_return") + pl.col("transaction_cost")).alias("gross_return"))
        .select("timestamp", "net_return", "transaction_cost", "gross_return", "value")
    )
    assert_development_only(daily, "backtest result")
    return daily, fills


def run_backtests(
    positions: dict[str, pl.DataFrame],
    initial_cash: float,
    cost_model: dict | None = None,
) -> dict[str, dict[str, pl.DataFrame]]:
    """Run every portfolio through the same engine, dates and cost model.

    Returns results[name] = {"daily": ..., "fills": ...}.
    """
    results = {}
    for name, bt in positions.items():
        daily, fills = run_backtest(bt, initial_cash, cost_model)
        results[name] = {"daily": daily, "fills": fills}
    return results
