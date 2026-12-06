"""Section 4a and 4b. Walk-forward folds and the preprocessing learned inside each fold."""

from datetime import date

import numpy as np
import polars as pl
from ml4t.engineer.preprocessing import PreprocessingPipeline
from skfolio.model_selection import WalkForward

from .data import assert_development_only


def build_fold_table(
    price: pl.DataFrame,
    start_valid_date: date,
    validation_window: int,
    purge: int,
) -> pl.DataFrame:
    """One row per fold: expanding training window, a purge gap, then a validation block.

    The split is made on the list of development dates, not on rows.
    The last validation block is kept even if it is shorter than validation_window.
    """
    development = price.filter(pl.col("data_split") == "is_development")
    assert_development_only(development, "fold dates")
    dates = development.select(pl.col("timestamp").dt.date().unique().sort()).to_series().to_list()

    first_valid_index = dates.index(start_valid_date)        # sessions before the first validation day
    cv = WalkForward(
        test_size=validation_window,
        train_size=first_valid_index - purge,                # first training window ends `purge` sessions earlier
        expand_train=True,
        purged_size=purge,
        reduce_test=True,                                    # keep the short last block
    )
    positions = np.arange(len(dates)).reshape(-1, 1)         # the splitter only counts rows
    return pl.DataFrame([
        {
            "fold": k,
            "train_start": dates[train_idx[0]],
            "train_end": dates[train_idx[-1]],
            "valid_start": dates[valid_idx[0]],
            "valid_end": dates[valid_idx[-1]],
            "valid_sessions": len(valid_idx),
        }
        for k, (train_idx, valid_idx) in enumerate(cv.split(positions), start=1)
    ])


def assign_folds(price: pl.DataFrame, fold_table: pl.DataFrame) -> pl.DataFrame:
    """Add `fold`: the fold whose validation block contains the row's date.

    Empty for rows before the first validation day and for holdout rows.
    """
    row_date = pl.col("timestamp").dt.date()
    is_development = pl.col("data_split") == "is_development"
    fold = pl.lit(None, dtype=pl.Int64)
    for row in fold_table.iter_rows(named=True):
        in_block = is_development & row_date.is_between(row["valid_start"], row["valid_end"])
        fold = pl.when(in_block).then(pl.lit(row["fold"], dtype=pl.Int64)).otherwise(fold)
    return price.with_columns(fold.alias("fold"))


def check_purge(price: pl.DataFrame, fold_table: pl.DataFrame) -> None:
    """Purge check. Stops the run if a training label reaches into its fold's validation block."""
    row_date = pl.col("timestamp").dt.date()
    is_development = pl.col("data_split") == "is_development"
    for row in fold_table.iter_rows(named=True):
        leaking = price.filter(
            is_development
            & (row_date <= row["train_end"])
            & pl.col("label").is_not_null()
            & (pl.col("label_exit_date") >= row["valid_start"])
        ).height
        if leaking > 0:
            raise ValueError(f"fold {row['fold']}: {leaking} training labels exit on or after {row['valid_start']}")


def fit_fold_preprocess(
    train_window: pl.DataFrame,
    feature_cols: list[str],
    clip_low: float,
    clip_high: float,
) -> tuple[PreprocessingPipeline, dict[str, float], PreprocessingPipeline]:
    """Learn one fold's preprocessing numbers from its training window only.

    Order matters: the clip bounds, median, mean and std all come from real values.
    Empty values are filled later, so the filled-in medians never count as data.
    """
    clip = PreprocessingPipeline(
        {c: {"transform": "winsorize", "confidence": 1.0} for c in feature_cols},
        winsorize_limits=(clip_low, clip_high),
    ).fit(train_window)
    clipped = clip.transform(train_window)
    medians = {c: clipped[c].median() for c in feature_cols}
    scale = PreprocessingPipeline(
        {c: {"transform": "standardize", "confidence": 1.0} for c in feature_cols},
    ).fit(clipped)
    return clip, medians, scale


def build_fold_slices(
    price: pl.DataFrame,
    fold_table: pl.DataFrame,
    feature_cols: list[str],
    clip_low: float,
    clip_high: float,
) -> tuple[dict[int, dict[str, pl.DataFrame]], pl.DataFrame]:
    """Training and validation tables per fold, with that fold's preprocessing applied: fill -> clip -> standardize.

    The numbers are learned from every row in the training window, eligible or not.
    They are applied to eligible rows only. Rows are sorted by date then ETF,
    because boosting samples rows by position.
    Returns the slices and a table of the learned numbers.
    """
    row_date = pl.col("timestamp").dt.date()
    is_development = pl.col("data_split") == "is_development"

    model_rows = (
        price.filter(is_development & pl.col("eligible"))
        .select("timestamp", "symbol", "fold", "target", *feature_cols)
        .sort("timestamp", "symbol")
    )
    assert_development_only(model_rows, "model rows")

    slices, stats = {}, []
    for row in fold_table.iter_rows(named=True):
        k = row["fold"]
        train_window = price.filter(
            is_development & (row_date >= row["train_start"]) & (row_date <= row["train_end"])
        )
        assert_development_only(train_window, f"fold {k} training window")
        clip, medians, scale = fit_fold_preprocess(train_window.select(feature_cols), feature_cols, clip_low, clip_high)

        filled = model_rows.with_columns([pl.col(c).fill_null(medians[c]) for c in feature_cols])
        ready = scale.transform(clip.transform(filled))

        slices[k] = {
            # training: eligible rows up to train_end that have a target
            "train": ready.filter((row_date <= row["train_end"]) & pl.col("target").is_not_null()),
            # validation: eligible rows in this fold's block
            "valid": ready.filter(pl.col("fold") == k),
        }
        assert_development_only(slices[k]["train"], f"fold {k} train")
        assert_development_only(slices[k]["valid"], f"fold {k} valid")

        clip_stats, scale_stats = clip.to_dict()["statistics"], scale.to_dict()["statistics"]
        for c in feature_cols:
            stats.append({
                "fold": k, "feature": c,
                "low": clip_stats[c]["lower"], "high": clip_stats[c]["upper"],
                "median": medians[c], "mean": scale_stats[c]["mean"], "std": scale_stats[c]["std"],
            })
    return slices, pl.DataFrame(stats)
