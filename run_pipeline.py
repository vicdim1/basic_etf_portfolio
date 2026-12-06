"""Run the regression_v3 pipeline end to end: prices in, three backtested portfolios and a logged run out.

    python run_pipeline.py                      run everything and write the run to the run log
    python run_pipeline.py --note "wider MA"    label the run in the ledger
    python run_pipeline.py --no-log             run without writing to the run log

Settings live in pipeline/config.py. Tables of the latest run are written to results/.
Only development dates (before the holdout start) are scored, traded and reported.
"""

import argparse
import time

import polars as pl

from pipeline import config
from pipeline.backtest import run_backtests
from pipeline.data import add_data_split, assert_development_only, get_universe, lagged_price, load_data, validate_prices
from pipeline.evaluate import by_year, compare_sharpe, report_table, summarize_backtests
from pipeline.features import gen_feature_zscores, make_features
from pipeline.folds import assign_folds, build_fold_slices, build_fold_table, check_purge
from pipeline.model import score_folds
from pipeline.portfolio import add_rebalance_dates, build_positions, summarize_positions
from pipeline.target import make_labels


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def run_pipeline(note: str = "course settings, pipeline run", log: bool = True) -> dict:
    """Run sections 1 to 8 in order and return the main tables."""
    started = time.time()
    is_development = pl.col("data_split") == "is_development"

    if not config.data_price_path.exists():
        raise SystemExit(f"Price file not found: {config.data_price_path}\nIt is not part of this repository. See data/README.md for where to get it.")

    section("1. Prepare data")
    raw = load_data(config.data_price_path)
    price_warnings = validate_prices(raw)
    price = add_data_split(raw, config.holdout_start_date)
    price = lagged_price(price, config.data_lag)
    price = get_universe(
        price, config.universe_liquidity_window, config.universe_min_history, config.universe_min_median_dollar_volume
    )
    print(f"Raw rows: {raw.height:,}   ETFs: {raw['symbol'].n_unique()}   {raw['timestamp'].min().date()} to {raw['timestamp'].max().date()}")
    print(f"Quality gate passed: no errors, {price_warnings.height} warnings")
    print(f"Rows after the {config.data_lag}-session lag: {price.height:,}   Eligible rows: {price['eligible'].sum():,}")

    section("2. Target")
    price = make_labels(price, config.label_horizon, config.label_entry_offset, config.holdout_start_date)
    has_label = pl.col("label").is_not_null()
    print(f"Rows with a label: development {price.filter(is_development & has_label).height:,}   holdout {price.filter(~is_development & has_label).height:,}")

    section("3. Features")
    price = make_features(price, config.feature_ma_gaps, config.feature_momentum_windows, config.feature_volatility_window)
    price = gen_feature_zscores(price, config.feature_raw_cols)
    print("Rows with a value:  " + "   ".join(f"{c} {price[c].is_not_null().sum():,}" for c in config.feature_raw_cols))

    section("4. Folds, fold preprocessing and model")
    fold_table = build_fold_table(price, config.split_start_valid_date, config.split_validation_window, config.purge)
    price = assign_folds(price, fold_table)
    check_purge(price, fold_table)
    in_fold = price.filter(pl.col("fold").is_not_null())
    assert_development_only(in_fold, "validation rows")
    print(f"Folds: {fold_table.height}   Validation dates: {in_fold['timestamp'].n_unique():,}   Purge check passed")

    fold_slices, fold_stats = build_fold_slices(
        price, fold_table, config.feature_cols, config.feature_clip_low, config.feature_clip_high
    )
    price, pred = score_folds(price, fold_slices, "scores", config.feature_cols, config.lightgbm_params)
    print(f"Scored rows: {pred.height:,}   Largest score: {pred['scores'].max():.4f}")

    section("5. Portfolio")
    price = add_rebalance_dates(price, config.portfolio_rebalance_frequency)
    positions = {
        "model": build_positions(price, "scores", held_names=config.portfolio_model_held, limits=config.portfolio_limits),
        "baseline": build_positions(price, config.portfolio_baseline_score, held_names=config.portfolio_baseline_held),
        "benchmark": build_positions(price, None, selection_fraction=1.0),
    }
    position_summary = summarize_positions(positions, config.split_start_valid_date, config.holdout_start_date)
    print(position_summary)

    section("6. Backtest")
    results = run_backtests(positions, config.backtest_initial_cash, config.cost_model)
    backtest_summary = summarize_backtests(results, config.split_start_valid_date)
    print(backtest_summary)

    section("7. Evaluate")
    report_net = report_table(results, config.split_start_valid_date, "net_return")
    report_gross = report_table(results, config.split_start_valid_date, "gross_return")
    yearly = by_year(results, config.split_start_valid_date).with_columns(
        (pl.col("model") - pl.col("benchmark")).alias("model_minus_benchmark"),
        (pl.col("model") - pl.col("baseline")).alias("model_minus_baseline"),
    )
    comparisons = pl.DataFrame([
        {"comparison": f"model minus {other}",
         **compare_sharpe(results["model"]["daily"], results[other]["daily"], config.split_start_valid_date,
                          config.bootstrap_block_sessions, config.bootstrap_repetitions, config.bootstrap_seed)}
        for other in ("baseline", "benchmark")
    ])
    print("After costs")
    print(report_net)
    print("Before costs")
    print(report_gross)
    print("By year, after costs")
    print(yearly.select("year", "model", "benchmark", "baseline", "model_minus_benchmark", "model_minus_baseline", "model_cost"))
    print("Is the gap real? Sharpe gap with a 95% interval")
    print(comparisons)

    tables = {
        "fold_table": fold_table,
        "fold_stats": fold_stats,
        "position_summary": position_summary,
        "backtest_summary": backtest_summary,
        "report_after_costs": report_net,
        "report_before_costs": report_gross,
        "by_year": yearly,
        "comparisons": comparisons,
    }
    config.results_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.write_csv(config.results_dir / f"{name}.csv")
    pred.write_parquet(config.results_dir / "scores.parquet")
    for name, result in results.items():
        result["daily"].write_parquet(config.results_dir / f"daily_{name}.parquet")
    print(f"\nTables written to {config.results_dir}")

    if log:
        section("8. Run log")
        # imported here so that --no-log does not need MLflow
        from pipeline import run_log

        settings = run_log.collect_settings(config.run_setting_names)
        code_fingerprint, code_covered = run_log.fingerprint_code()
        fingerprints = {
            "settings": run_log.fingerprint_settings(settings),
            "data": run_log.fingerprint_file(config.data_price_path),
            "code": code_fingerprint,
        }
        print(f"Settings: {len(settings)} recorded   Code: {len(code_covered)} functions and classes covered")
        for name, value in fingerprints.items():
            print(f"{name + ' fingerprint':<21}{value[:16]}")

        run_id = run_log.log_run(
            note=note,
            settings=settings,
            fingerprints=fingerprints,
            results=results,
            report_net=report_net,
            report_gross=report_gross,
            comparisons=comparisons,
            tables={"by_year": yearly, "fold_table": fold_table, "fold_stats": fold_stats},
        )
        run_log.set_reference(run_id)          # only takes effect while there is no reference yet
        print(run_log.run_ledger())
        metrics = run_log.collect_metrics(results, report_net, report_gross, comparisons)
        tables["against_reference"] = run_log.check_against_reference(fingerprints, metrics)

    print(f"\nDone in {time.time() - started:.0f} seconds")
    return {"price": price, "positions": positions, "results": results, **tables}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the regression_v3 pipeline end to end.")
    parser.add_argument("--note", default="course settings, pipeline run", help="label for this run in the run log")
    parser.add_argument("--no-log", action="store_true", help="do not write this run to the run log")
    args = parser.parse_args()

    with pl.Config(tbl_rows=20, tbl_cols=12, tbl_width_chars=200, float_precision=6):
        run_pipeline(note=args.note, log=not args.no_log)
