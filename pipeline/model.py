"""Section 4c. Model: fit LightGBM on each fold's training rows and score its validation rows."""

import numpy as np
import polars as pl
from lightgbm import LGBMRegressor

from .data import assert_development_only


def gen_model(
    xtrain: np.ndarray,
    ytrain: np.ndarray,
    x_valid: np.ndarray,
    params: dict,
) -> np.ndarray:
    """Fit one model on the training rows and score the validation rows.

    params   the LightGBM settings (config.lightgbm_params).
    Returns the scores.
    """
    model = LGBMRegressor(**params)
    model.fit(xtrain, ytrain)
    return model.predict(x_valid)


def score_folds(
    price: pl.DataFrame,
    fold_slices: dict[int, dict[str, pl.DataFrame]],
    score_col: str,
    feature_cols: list[str],
    params: dict,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Run the model through every fold and put its out-of-sample score on the main table.

    Returns (price with `score_col`, the stacked predictions).
    Safe to re-run: an existing `score_col` is replaced, not duplicated.
    """
    pred_list = []
    for k, fold in fold_slices.items():
        train, valid = fold["train"], fold["valid"]
        assert_development_only(train, f"fold {k} train")
        assert_development_only(valid, f"fold {k} valid")

        scores = gen_model(
            train.select(feature_cols).to_numpy(),
            train["target"].to_numpy(),
            valid.select(feature_cols).to_numpy(),
            params,
        )
        pred_list.append(
            valid.select("timestamp", "symbol", "fold").with_columns(pl.Series(score_col, scores))
        )

    pred_table = pl.concat(pred_list)

    price = price.drop(score_col, strict=False).join(
        pred_table.select("timestamp", "symbol", score_col),
        on=["timestamp", "symbol"],
        how="left",
        maintain_order="left",
    )
    return price, pred_table
