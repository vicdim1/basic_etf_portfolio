"""Section 2. Target variable: the forward return from the next open, and its per-date z-score."""

from datetime import date

import polars as pl
from ml4t.engineer.labeling import fixed_time_horizon_labels


def make_labels(
    price: pl.DataFrame,
    horizon: int,
    entry_offset: int,
    holdout_start: date,
) -> pl.DataFrame:
    """Label, exit date and target for every row.

    label             open[t + entry_offset + horizon] / open[t + entry_offset] - 1, on actual opens:
                      decide at the close of t, enter at the next open, hold `horizon` sessions.
    label_exit_date   the date of the exit open. Kept on every row; the purge check needs it.
    blanking          a development label whose exit date is in the holdout is emptied.
    target            the label z-scored across all ETFs with a label on that date.
    """
    # the package gives open[t + horizon] / open[t] - 1 on each row
    price = fixed_time_horizon_labels(
        price,
        horizon=horizon,
        method="returns",
        price_col="market_open",
        group_col="symbol",
        timestamp_col="timestamp",
    )
    package_col = f"label_return_{horizon}p"
    price = price.with_columns(
        # move it up `entry_offset` rows per ETF, so the return starts at the next open
        pl.col(package_col).shift(-entry_offset).over("symbol", order_by="timestamp").alias("label"),
        pl.col("timestamp").dt.date().shift(-(entry_offset + horizon)).over("symbol", order_by="timestamp").alias("label_exit_date"),
    ).drop(package_col)

    reaches_holdout = (pl.col("data_split") == "is_development") & (pl.col("label_exit_date") >= holdout_start)
    price = price.with_columns(
        pl.when(reaches_holdout).then(None).otherwise(pl.col("label")).alias("label")
    )

    mean_etf = pl.col("label").mean().over("timestamp")
    std_etf = pl.col("label").std().over("timestamp")
    price = price.with_columns(
        pl.when(std_etf > 0).then((pl.col("label") - mean_etf) / std_etf).otherwise(None).alias("target")
    )
    return price.sort("timestamp", "symbol")
