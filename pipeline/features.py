"""Section 3. Feature engineering: raw features per ETF on the lagged close, then z-scores per date."""

import polars as pl
from ml4t.engineer import compute_features


def make_features(
    price: pl.DataFrame,
    ma_gaps: dict[str, tuple[int, int]],
    momentum_windows: list[int],
    volatility_window: int,
) -> pl.DataFrame:
    """The raw features, computed per ETF on the lagged close.

    <name> for each entry of ma_gaps    fast mean / slow mean - 1
    mom_<n> for each momentum window    close / close n sessions ago - 1
    neg_vol_<n>                         minus the n-session standard deviation of daily returns
    """
    sma_windows = sorted({window for pair in ma_gaps.values() for window in pair})
    spec = (
        [{"name": "sma", "params": {"period": w}, "output": f"sma_{w}"} for w in sma_windows]
        + [{"name": "rocp", "params": {"timeperiod": w}, "output": f"mom_{w}"} for w in momentum_windows]
        + [{"name": "rocp", "params": {"timeperiod": 1}, "output": "returns"}]          # daily return, for the volatility
    )
    price = compute_features(price, spec, group_col="symbol", timestamp_col="timestamp")
    # the volatility reads the `returns` column, so it needs a second call
    price = compute_features(
        price,
        [{"name": "realized_volatility", "params": {"period": volatility_window, "annualize": False}, "output": "volatility"}],
        group_col="symbol", timestamp_col="timestamp",
    )
    price = price.with_columns(
        *[(pl.col(f"sma_{fast}") / pl.col(f"sma_{slow}") - 1).alias(name) for name, (fast, slow) in ma_gaps.items()],
        (-pl.col("volatility")).alias(f"neg_vol_{volatility_window}"),
    ).drop(*[f"sma_{w}" for w in sma_windows], "returns", "volatility")
    return price.sort("timestamp", "symbol")


def gen_feature_zscores(price: pl.DataFrame, raw_cols: list[str]) -> pl.DataFrame:
    """Z-score each feature across all ETFs on the same date. New columns get the suffix _z."""
    mean_expr = pl.col(raw_cols).mean().over("timestamp")
    std_expr = pl.col(raw_cols).std().over("timestamp")
    return price.with_columns(((pl.col(raw_cols) - mean_expr) / std_expr).name.suffix("_z"))
