"""Section 5. Portfolio: rebalance calendar, rank and pick, weigh and hold, hard limits."""

from datetime import date

import numpy as np
import polars as pl


def add_rebalance_dates(price: pl.DataFrame, frequency: int) -> pl.DataFrame:
    """Number the sessions and mark the rebalance dates.

    Adds:
      session_number   0 on the first date in the table, then 1, 2, ... (same for every ETF on a date)
      rebalance_flag   True when the session number divides by `frequency`
    """
    return price.with_columns(
        (pl.col("timestamp").rank("dense") - 1).alias("session_number")
    ).with_columns(
        ((pl.col("session_number") % frequency) == 0).alias("rebalance_flag")
    )


def rank_and_pick(
    price: pl.DataFrame,
    score_col: str | None,
    held_names: int | None = None,
    selection_fraction: float | None = None,
) -> pl.DataFrame:
    """On each rebalance date, rank the ETFs that are eligible and have a score, and mark the top ones.

    score_col   the column to rank by. None means no ranking: every eligible ETF counts the same
                (with selection_fraction=1.0 this holds everything eligible: the benchmark).

    Give exactly one of:
      held_names          pick the top N
      selection_fraction  pick the top ceil(fraction x eligible scored ETFs)
    Works for any score column: the model score or the baseline's `ma_gap`.

    Returns a table for one portfolio, with:
      rank_score        the column that was ranked
      can_pick          rebalance date, eligible and scored
      ranking           1 = highest score, among the ETFs that can be picked that day
      eligible_scored   how many ETFs could be picked that day
      in_top            True for the picks
    """
    if (held_names is None) == (selection_fraction is None):
        raise ValueError("give exactly one of held_names or selection_fraction")

    rank_score = pl.col(score_col) if score_col is not None else pl.lit(1.0)
    bt = price.with_columns(rank_score.alias("rank_score"))
    bt = bt.with_columns(
        (pl.col("rebalance_flag") & pl.col("eligible") & pl.col("rank_score").is_not_null()).alias("can_pick")
    )
    bt = bt.with_columns(
        pl.when(pl.col("can_pick")).then(pl.col("rank_score"))
        .rank("ordinal", descending=True)
        .over("timestamp")
        .alias("ranking"),
        pl.col("can_pick").sum().over("timestamp").alias("eligible_scored"),
    )
    if selection_fraction is None:
        slots = pl.lit(held_names)
    else:
        slots = (selection_fraction * pl.col("eligible_scored")).ceil()
    return bt.with_columns((pl.col("ranking") <= slots).fill_null(False).alias("in_top"))


def weigh_and_hold(bt: pl.DataFrame, held_names: int | None = None) -> pl.DataFrame:
    """Carry each pick forward to the next rebalance date and give every held ETF an equal target weight.

    held_names   the fixed count used in rank_and_pick: each held ETF gets 1 / held_names.
                 Leave empty when the picks were a share of the eligible ETFs:
                 each held ETF then gets 1 / (number held that day).
    Adds:
      held            True on every session the ETF is in the portfolio
      target_weight   the planned weight, 0 when not held
    """
    bt = bt.with_columns(
        pl.when(pl.col("can_pick") & pl.col("in_top")).then(True)      # picked on this rebalance date
        .when(pl.col("rebalance_flag")).then(False)                    # a rebalance date, and not picked
        .forward_fill()                                                # in between: keep the last decision
        .over("symbol", order_by="timestamp")
        .fill_null(False)
        .alias("held")
    )
    if held_names is not None:
        weight = pl.lit(1 / held_names)
    else:
        weight = 1 / pl.col("held").sum().over("timestamp")
    return bt.with_columns(
        pl.when(pl.col("held")).then(weight).otherwise(0.0).alias("target_weight")
    )


def apply_limits(
    bt: pl.DataFrame,
    max_position_weight: float,
    gross_exposure_limit: float,
    max_rebalance_turnover: float,
) -> pl.DataFrame:
    """Hard limits on the target weights, applied on each rebalance date in this order:

    1. position cap   clip every weight to between 0 and max_position_weight
    2. gross cap      if the weights sum to more than gross_exposure_limit, scale them down
    3. turnover cap   turnover = sum of |target - weight held now| = share sold + share bought.
                      If it is above the limit, move only part of the way:
                      new = held + (target - held) x limit / turnover

    Step 3 depends on what is held now, so the rebalances are processed in date order.
    Keeps `target_weight` as the plan. Adds `weight`: what is held after the limits,
    carried forward to the next rebalance date. `held` is updated to match `weight`.
    """
    # one row per rebalance date, one column per ETF
    wide = (
        bt.filter(pl.col("rebalance_flag"))
        .pivot(on="symbol", index="timestamp", values="target_weight")
        .sort("timestamp")
    )
    symbols = sorted(c for c in wide.columns if c != "timestamp")
    targets = np.nan_to_num(wide.select(symbols).to_numpy())

    held_now = np.zeros(len(symbols))          # weights held before the rebalance
    limited = np.zeros_like(targets)
    for i in range(len(targets)):
        target = np.clip(targets[i], 0.0, max_position_weight)          # 1. position cap
        gross = float(np.abs(target).sum())
        if gross > gross_exposure_limit:                                # 2. gross cap
            target = target * gross_exposure_limit / gross
        change = target - held_now
        turnover = float(np.abs(change).sum())
        if turnover > max_rebalance_turnover:                           # 3. turnover cap
            target = held_now + change * max_rebalance_turnover / turnover
        held_now = target
        limited[i] = held_now

    limited_long = (
        pl.DataFrame(limited, schema=symbols)
        .with_columns(wide["timestamp"])
        .unpivot(index="timestamp", variable_name="symbol", value_name="limited_weight")
    )
    bt = bt.join(limited_long, on=["timestamp", "symbol"], how="left", maintain_order="left")
    bt = bt.with_columns(
        # carry the limited weights forward until the next rebalance date
        pl.when(pl.col("rebalance_flag")).then(pl.col("limited_weight"))
        .forward_fill()
        .over("symbol", order_by="timestamp")
        .fill_null(0.0)
        .alias("weight")
    ).drop("limited_weight")
    return bt.with_columns((pl.col("weight") > 1e-12).alias("held"))


def build_positions(
    price: pl.DataFrame,
    score_col: str | None = None,
    held_names: int | None = None,
    selection_fraction: float | None = None,
    limits: dict | None = None,
) -> pl.DataFrame:
    """One portfolio from start to finish: rank and pick, weigh and hold, then the limits.

    Model      build_positions(price, "scores", held_names=40, limits=portfolio_limits)
    Baseline   build_positions(price, "ma_gap", held_names=15)
    Benchmark  build_positions(price, None, selection_fraction=1.0)

    The result always has `target_weight` (the plan) and `weight` (what is held).
    Without limits the two are the same.
    """
    bt = rank_and_pick(price, score_col, held_names, selection_fraction)
    bt = weigh_and_hold(bt, held_names)
    if limits is not None:
        return apply_limits(bt, **limits)
    return bt.with_columns(pl.col("target_weight").alias("weight"))


def summarize_positions(positions: dict[str, pl.DataFrame], start: date, end: date) -> pl.DataFrame:
    """One row per portfolio for rebalance dates from `start` up to (not including) `end`."""
    row_date = pl.col("timestamp").dt.date()
    rows = []
    for name, bt in positions.items():
        on_rebalance = bt.filter(pl.col("rebalance_flag")).with_columns(
            (pl.col("weight") - pl.col("weight").shift(1).over("symbol", order_by="timestamp").fill_null(0.0))
            .abs().alias("change")
        ).filter((row_date >= start) & (row_date < end))
        per_date = on_rebalance.group_by("timestamp").agg(
            pl.col("held").sum().alias("held"),
            pl.col("weight").sum().alias("weight_total"),
            pl.col("weight").max().alias("largest_weight"),
            pl.col("change").sum().alias("turnover"),
        ).sort("timestamp")
        rows.append({
            "portfolio": name,
            "rebalances": per_date.height,
            "held_min": per_date["held"].min(),
            "held_max": per_date["held"].max(),
            "weight_total_min": round(per_date["weight_total"].min(), 4),
            "largest_weight": round(per_date["largest_weight"].max(), 4),
            "mean_turnover": round(per_date["turnover"][1:].mean(), 3),      # first rebalance is the initial purchase
            "max_turnover": round(per_date["turnover"][1:].max(), 3),
        })
    return pl.DataFrame(rows)
