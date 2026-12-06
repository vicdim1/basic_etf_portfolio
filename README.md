# basic_etf_portfolio

A basic ETF portfolio pipeline. It ranks 100 US-listed ETFs once every 21 sessions with a LightGBM model, holds the top 40 at equal weight, backtests that portfolio with trading costs, and compares it with a simple moving-average rule and an equal-weight benchmark.

This is the `regression_v3` work: first as one notebook, now also as a pipeline of `.py` files that runs end to end with one command.

**The price data is not in this repository.** It comes from Stefan Jansen's ML4T: Foundations course and is licensed course material. See [Get the data](#get-the-data).

## Credits

- **Methodology:** follows the [ML4T: Foundations](https://ml4trading.io/learn/foundations/) course by Stefan Jansen: the one-session lag, the eligible universe, labels at the next open, per-date z-scores, walk-forward folds with a purge gap, preprocessing learned inside each fold, the sealed holdout, the cost model and the bootstrap comparison.
- **Data:** the price panel is taken from the course, unchanged. It is licensed course material, so it is not committed here. Details are in [data/README.md](data/README.md).
- **Pipeline:** the code here is our own. It was written from scratch, package-first, and checked against the course's results at every section. It is not a copy of the course's `pipeline/` scripts.
- **Packages:** `ml4t-data`, `ml4t-engineer`, `ml4t-backtest` and `ml4t-diagnostic` are Stefan Jansen's open-source libraries. The rest are `skfolio`, `arch`, LightGBM, MLflow and polars.

## Layout

```
run_pipeline.py          runs sections 1 to 8 in order
pipeline/
  config.py              0. every setting, in one place
  data.py                1. load, quality gate, one-session lag, holdout flag, universe
  target.py              2. label (21-session return from the next open) and target
  features.py            3. six features and their per-date z-scores
  folds.py               4a, 4b. walk-forward folds and fold preprocessing
  model.py               4c. LightGBM, fitted and scored fold by fold
  portfolio.py           5. rebalance dates, rank and pick, weights, limits
  backtest.py            6. ml4t-backtest engine, with and without costs
  evaluate.py            7. summary tables, by-year table, Sharpe-gap bootstrap
  run_log.py             8. settings, fingerprints, MLflow ledger, reference check
notebooks/
  regression_v3.ipynb    the original notebook, with the step-by-step cells and outputs
data/
  README.md              what the price file is and where to get it
  prices.parquet         the course price panel (you add this; it is not committed)
```

## Get the data

The pipeline reads `data/prices.parquet`. The file is not in this repository.

- **Course students:** copy `data/prices.parquet` from your private fork of the course repository into this repository's `data/` folder.
- **Everyone else:** build the same seven-column file from Yahoo Finance. See [data/README.md](data/README.md).

## Set up

Needs Python 3.13 and [uv](https://docs.astral.sh/uv/). From the repository root:

```
uv sync
```

This builds `.venv` from `uv.lock` with the exact package versions the results were checked on.

## Run

```
uv run python run_pipeline.py
```

About 1 to 2 minutes. Options:

| Option | What it does |
|---|---|
| `--note "text"` | Labels the run in the ledger |
| `--no-log` | Runs without writing to the run log |

Each run prints its tables, writes them to `results/`, and adds one line to the MLflow run log in `run_log/`. Neither folder is committed.

To try an idea, change a setting in `pipeline/config.py` and run again. The run log then shows how every number moved against the reference run. A run with the same settings, data and code as an earlier one is not logged twice.

The notebook runs from `notebooks/` with the same environment and writes to the same run log.

## Expected results

Development period, 2010-01-04 to 2023-12-29, 3,522 sessions. The pipeline and the notebook both give these numbers, and they equal the course's.

| Portfolio | Sharpe before costs | Sharpe after costs | Final value after costs |
|---|---|---|---|
| Model (top 40 by score) | 0.603610 | 0.570253 | 2.915558 |
| Baseline (top 15 by MA gap) | 0.404800 | 0.341519 | 1.780035 |
| Benchmark (all eligible, equal weight) | 0.580055 | 0.578329 | 2.581767 |

| Sharpe gap after costs | Gap | 95% interval | Verdict |
|---|---|---|---|
| Model minus baseline | +0.2287 | -0.0511 to +0.5438 | not resolved |
| Model minus benchmark | -0.0081 | -0.1060 to +0.1003 | not resolved |

With the settings as committed and the course price file, the run prints settings fingerprint `7f101a59bc672c7c` and data fingerprint `1fda7b376e99eddd`.

## Things to know

- **The holdout is closed.** Rows from 2024-01-01 are kept in the table and flagged, but never scored, traded or reported. 2024-25 was used once for the final holdout test, so it cannot be used again to choose between ideas.
- **The model is level with the benchmark after costs.** A new feature set is interesting when it moves that gap, not only the gap over the baseline.
- **Order sizing.** `ml4t-backtest` 0.1.6 sizes orders with the trade day's close while filling at the open. This is accepted here so the results match the course.
- **Package versions.** The `ml4t-*` packages are tied to each other by version. Do not upgrade one on its own.
- **Code fingerprint.** It covers every function and class in sections 1 to 7. Logic written outside a function is not covered, so new features belong in `make_features` or in a function of their own.
