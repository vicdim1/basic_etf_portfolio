"""Section 1. Prepare data: load prices, flag the holdout, lag by one session, flag the eligible universe."""

from datetime import date

import polars as pl
from ml4t.data.validation import OHLCVValidator

from . import config


def load_data(path:str)-> pl.DataFrame:
    price = pl.read_parquet(path)
    missing = [names for names in config.REQUIRED if names not in price.columns]
    if missing:
        raise ValueError(f'Missing columns:{missing}')
    return price.sort(['timestamp','symbol'])


def validate_prices(price: pl.DataFrame) -> pl.DataFrame:
    """Quality gate on the raw prices, one ETF at a time (the validator handles one symbol per call).

    Stops the run on any error or critical issue: nulls, negative prices or volume, high below low,
    duplicate or unordered dates. Warnings do not stop the run; they are returned as a table.
    """
    validator = OHLCVValidator()
    errors, warnings = [], []
    for (symbol,), bars in price.group_by("symbol", maintain_order=True):
        for issue in validator.validate(bars).issues:
            row = {"symbol": symbol, "severity": issue.severity.value, "check": issue.check, "message": issue.message}
            (errors if issue.severity.value in ("error", "critical") else warnings).append(row)
    if errors:
        shown = "; ".join(f"{e['symbol']} {e['check']}: {e['message']}" for e in errors[:5])
        raise ValueError(f"{len(errors)} price errors. First: {shown}")
    schema = {"symbol": pl.String, "severity": pl.String, "check": pl.String, "message": pl.String}
    return pl.DataFrame(warnings, schema=schema)


def lagged_price(price:pl.DataFrame,data_lag:int)->pl.DataFrame:
    price = price.with_columns(
        pl.col("timestamp").shift(data_lag).over("symbol").alias("source_timestamp"),
        pl.col("open").alias("market_open"),
        pl.col("high").alias("market_high"),
        pl.col("low").alias("market_low"),
        pl.col("close").alias("market_close"),
        pl.col("volume").alias("market_volume"),
        *(pl.col(name).shift(data_lag).over("symbol").alias(name) for name in config.NUMERIC)
    )
    price = price.filter(pl.col('source_timestamp').is_not_null())
    return price


def add_data_split(price: pl.DataFrame, holdout_start_date: date) -> pl.DataFrame:
    """Flag each row as development or holdout. The holdout is kept, not cut."""
    return price.with_columns(
        pl.when(pl.col("timestamp").dt.date() >= holdout_start_date)
        .then(pl.lit("is_holdout"))
        .otherwise(pl.lit("is_development"))
        .alias("data_split")
    )


def get_universe(
    price: pl.DataFrame,
    universe_liquidity_window: int,
    universe_min_history: int,
    universe_min_median_dollar_volume: float,
) -> pl.DataFrame:
    """Eligibility flag per ETF and date, from lagged values: enough history and enough dollar volume.

    A flag, not a filter: ineligible rows stay in the table.
    """
    total_days = pl.col("timestamp").cum_count().over("symbol", order_by="timestamp")
    dollar_volume = pl.col("close") * pl.col("volume")
    dv_median = dollar_volume.rolling_median(window_size=universe_liquidity_window).over(
        "symbol", order_by="timestamp"
    )
    return price.with_columns(
        total_days.alias("total_days"),
        dollar_volume.alias("dollar_volume"),
        dv_median.alias("dollar_volume_rolling_median"),
        ((total_days >= universe_min_history) & (dv_median >= universe_min_median_dollar_volume))
        .fill_null(False)
        .alias("eligible"),
    )


def assert_development_only(frame: pl.DataFrame, name: str) -> None:
    """Holdout guard. Stops the run if any holdout row is in the table."""
    holdout_rows = frame.filter(pl.col("timestamp").dt.date() >= config.holdout_start_date).height
    if holdout_rows > 0:
        raise ValueError(f"{name}: {holdout_rows} holdout rows found. The holdout must stay closed.")
