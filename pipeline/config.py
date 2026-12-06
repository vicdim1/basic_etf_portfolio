"""Section 0. Config: every setting of the pipeline in one place.

To try something, change a value here and run `python run_pipeline.py`.
A new setting must also be added to `run_setting_names`, so the run log records it.
"""

from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# --- Data ---
data_price_path = REPO_ROOT / "data" / "prices.parquet"      # the course's 100-ETF daily panel, see data/README.md
data_lag = 1                      # sessions; features see yesterday's bar
REQUIRED = ["timestamp", "symbol", "open", "high", "low", "close", "volume"]
NUMERIC = ["open", "high", "low", "close", "volume"]

# --- Holdout and walk-forward splits (expanding training window) ---
holdout_start_date = date(2024, 1, 1)
split_start_valid_date = date(2010, 1, 4)      # first validation session
split_validation_window = 252                  # sessions per validation block

# --- Universe (eligibility) ---
universe_min_history = 252                     # sessions of history needed
universe_liquidity_window = 63                 # sessions for the median dollar volume
universe_min_median_dollar_volume = 1_000_000

# --- Target ---
label_horizon = 21                             # sessions held
label_entry_offset = 1                         # sessions between the decision and the entry open
purge = label_entry_offset + label_horizon     # sessions skipped between training end and validation start

# --- Features (on the lagged close) ---
feature_ma_gaps = {                            # name: (fast window, slow window); feature = fast mean / slow mean - 1
    "ma_gap": (20, 100),
    "ma_gap_50_200": (50, 200),
}
feature_momentum_windows = [21, 63, 252]       # mom_<n> = close / close n sessions ago - 1
feature_volatility_window = 63                 # neg_vol_<n> = minus the n-session std of daily returns
feature_raw_cols = ["ma_gap", "ma_gap_50_200", "mom_21", "mom_63", "mom_252", "neg_vol_63"]   # the model's features, in this order
feature_cols = [f"{c}_z" for c in feature_raw_cols]                                          # z-scored per date

# --- Fold preprocessing ---
feature_clip_low = 0.01                        # lower clip quantile, learned per fold
feature_clip_high = 0.99                       # upper clip quantile, learned per fold

# --- Model ---
lightgbm_params = dict(
    n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=200,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
    random_state=42, n_jobs=1, verbosity=-1,
)

# --- Portfolio ---
portfolio_rebalance_frequency = 21             # sessions between rebalances
portfolio_model_held = 40                      # the model holds the top 40 by score
portfolio_baseline_held = 15                   # the baseline holds the top 15 by ma_gap
portfolio_baseline_score = "ma_gap"            # the simple rule the model has to beat
portfolio_limits = dict(                       # hard limits on the model portfolio
    max_position_weight=0.03,                  # no ETF above 3%
    gross_exposure_limit=1.0,                  # never more than 100% invested
    max_rebalance_turnover=1.0,                # sold + bought per rebalance: replace at most half
)

# --- Backtest ---
backtest_initial_cash = 1_000_000              # money scale; the impact cost depends on order size
annualization_sessions = 252                   # sessions per year, for the Sharpe ratio
cost_model = dict(                             # both numbers are assumptions, not measured
    spread_bps=5.0,                            # one-way spread in basis points, assumed for liquid ETFs
    impact_coefficient=0.1,                    # price impact per unit of participation, the library default
)

# --- Evaluate ---
bootstrap_block_sessions = 21                  # length of each reshuffled chunk of days
bootstrap_repetitions = 1_000                  # number of made-up histories
bootstrap_seed = 42                            # fixes the random draws, so the interval repeats

# --- Outputs (both folders stay on this machine; they are not committed) ---
results_dir = REPO_ROOT / "results"            # tables and daily returns of the latest run
run_log_dir = REPO_ROOT / "run_log"            # MLflow: one database file and the saved files
run_log_experiment = "regression_v3"
run_setting_names = [                          # the settings recorded with every run; add new ones here
    "data_lag",
    "holdout_start_date", "split_start_valid_date", "split_validation_window",
    "universe_min_history", "universe_liquidity_window", "universe_min_median_dollar_volume",
    "label_horizon", "label_entry_offset", "purge",
    "feature_ma_gaps", "feature_momentum_windows", "feature_volatility_window",
    "feature_raw_cols", "feature_cols", "feature_clip_low", "feature_clip_high",
    "lightgbm_params",
    "portfolio_rebalance_frequency", "portfolio_model_held", "portfolio_baseline_held",
    "portfolio_baseline_score", "portfolio_limits",
    "backtest_initial_cash", "annualization_sessions", "cost_model",
    "bootstrap_block_sessions", "bootstrap_repetitions", "bootstrap_seed",
]
