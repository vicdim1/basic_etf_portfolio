"""Section 7. Evaluate: summary tables, results by year, and the bootstrap test of a Sharpe gap."""

from datetime import date

import numpy as np
import polars as pl
from arch.bootstrap import MovingBlockBootstrap
from ml4t.diagnostic.evaluation.portfolio_analysis.metrics import annual_return, annual_volatility, max_drawdown
from ml4t.diagnostic.metrics.risk_adjusted import sharpe_ratio

from . import config


def sharpe(returns) -> float:
    """Annualised Sharpe ratio of daily returns: mean / sample standard deviation x sqrt(sessions per year).

    Takes a polars Series or a numpy array.
    """
    r = np.asarray(returns, dtype=float)
    return float(r.mean() / r.std(ddof=1) * np.sqrt(config.annualization_sessions))


def summarize_backtests(results: dict[str, dict[str, pl.DataFrame]], start: date) -> pl.DataFrame:
    """One row per portfolio, from `start` to the end of the run."""
    rows = []
    for name, result in results.items():
        report = result["daily"].filter(pl.col("timestamp").dt.date() >= start)
        trades = result["fills"].filter(pl.col("timestamp").dt.date() >= start).height
        rows.append({
            "portfolio": name,
            "sessions": report.height,
            "sharpe_before_costs": round(sharpe(report["gross_return"]), 6),
            "sharpe_after_costs": round(sharpe(report["net_return"]), 6),
            "final_value_after_costs": round((1 + report["net_return"]).product(), 6),
            "total_cost": round(report["transaction_cost"].sum(), 6),
            "trades": trades,
        })
    return pl.DataFrame(rows)


def report_table(
    results: dict[str, dict[str, pl.DataFrame]],
    start: date,
    return_col: str = "net_return",
) -> pl.DataFrame:
    """One row per portfolio, from `start` to the end of the run.

    return_col   "net_return" for after costs (the default), "gross_return" for before costs.

    final_value         what 1 invested at `start` became
    annual_return       the steady yearly rate that gives final_value
    annual_volatility   standard deviation of daily returns, scaled to a year
    max_drawdown        the largest fall from an earlier high
    sharpe              annual return per unit of volatility
    """
    rows = []
    for name, result in results.items():
        report = result["daily"].filter(pl.col("timestamp").dt.date() >= start)
        returns = report[return_col].to_numpy()
        rows.append({
            "portfolio": name,
            "start": report["timestamp"].min().date(),
            "end": report["timestamp"].max().date(),
            "sessions": report.height,
            "sharpe": sharpe_ratio(returns, periods_per_year=config.annualization_sessions),
            "annual_return": annual_return(returns, periods_per_year=config.annualization_sessions),
            "annual_volatility": annual_volatility(returns, periods_per_year=config.annualization_sessions),
            "max_drawdown": max_drawdown(returns),
            "final_value": float(np.prod(1 + returns)),
        })
    return pl.DataFrame(rows)


def by_year(results: dict[str, dict[str, pl.DataFrame]], start: date) -> pl.DataFrame:
    """Return per calendar year for each portfolio, after costs, and the cost each one paid.

    A year's return chains its daily returns: (1 + r1) x (1 + r2) x ... - 1.
    Columns: year, one return column per portfolio, then one `<name>_cost` column per portfolio.
    """
    table = None
    for name, result in results.items():
        yearly = (
            result["daily"].filter(pl.col("timestamp").dt.date() >= start)
            .group_by(pl.col("timestamp").dt.year().alias("year"))
            .agg(
                ((1 + pl.col("net_return")).product() - 1).alias(name),
                pl.col("transaction_cost").sum().alias(f"{name}_cost"),
            )
        )
        table = yearly if table is None else table.join(yearly, on="year")
    names = list(results)
    return table.sort("year").select("year", *names, *[f"{n}_cost" for n in names])


def compare_sharpe(
    a_daily: pl.DataFrame,
    b_daily: pl.DataFrame,
    start: date,
    block: int,
    repetitions: int,
    seed: int,
    return_col: str = "net_return",
) -> dict:
    """Is portfolio A's Sharpe really above portfolio B's? Paired moving-block bootstrap of the gap.

    Each draw rebuilds a history from random chunks of `block` consecutive days,
    taking the same days from both portfolios, and records Sharpe(A) - Sharpe(B).
    The 95% interval is the middle 95% of those gaps.

    verdict   "ahead" if the whole interval is above 0, "behind" if wholly below, otherwise "not resolved".
    """
    a = a_daily.filter(pl.col("timestamp").dt.date() >= start)
    b = b_daily.filter(pl.col("timestamp").dt.date() >= start)
    if a["timestamp"].to_list() != b["timestamp"].to_list():
        raise ValueError("the two portfolios must cover the same dates in the same order")
    a_returns, b_returns = a[return_col].to_numpy(), b[return_col].to_numpy()
    if len(a_returns) < 2 * block:
        raise ValueError(f"need at least {2 * block} daily returns")

    draws = MovingBlockBootstrap(block, a_returns, b_returns, seed=np.random.default_rng(seed))
    gaps = np.array([sharpe(sample[0]) - sharpe(sample[1]) for sample, _ in draws.bootstrap(repetitions)])
    low, high = np.quantile(gaps, [0.025, 0.975])
    return {
        "sharpe_a": sharpe(a_returns),
        "sharpe_b": sharpe(b_returns),
        "gap": sharpe(a_returns) - sharpe(b_returns),
        "low_95": float(low),
        "high_95": float(high),
        "share_a_not_ahead": float((gaps <= 0).mean()),
        "verdict": "ahead" if low > 0 else "behind" if high < 0 else "not resolved",
    }
