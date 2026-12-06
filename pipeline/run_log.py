"""Section 8. Run log: settings, three fingerprints (settings, data, code) and the MLflow ledger."""

import hashlib
import inspect
import json
import os
import platform
import tempfile
from datetime import date
from importlib.metadata import version as package_version
from pathlib import Path

import polars as pl

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")      # silence MLflow's hint aimed at AI assistants
import mlflow

from . import backtest, config, data, evaluate, features, folds, model, portfolio, target

CODE_MODULES = [data, target, features, folds, model, portfolio, backtest, evaluate]      # what the code fingerprint covers


def collect_settings(names: list[str]) -> dict:
    """Gather the named settings from config.py into one dictionary. Dates become text so the result can be saved."""
    settings = {}
    for name in names:
        if not hasattr(config, name):
            raise KeyError(f"setting {name!r} is listed in run_setting_names but not defined in config.py")
        value = getattr(config, name)
        settings[name] = value.isoformat() if isinstance(value, date) else value
    return settings


def fingerprint_settings(settings: dict) -> str:
    """A code that changes when any setting changes."""
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def fingerprint_file(path: str) -> str:
    """A code that changes when the file changes by even one byte."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint_code() -> tuple[str, list[str]]:
    """A code that changes when any pipeline function or class is edited.

    Covers every function and class defined in the modules of CODE_MODULES (sections 1 to 7).
    The config and the run-log helpers are not covered: settings have their own fingerprint.
    Returns the fingerprint and the names it covers.
    """
    covered = {}
    for module in CODE_MODULES:
        for name, obj in vars(module).items():
            if (
                (inspect.isfunction(obj) or inspect.isclass(obj))
                and obj.__module__ == module.__name__
                and not name.startswith("_")
            ):
                covered[f"{module.__name__.split('.')[-1]}.{name}"] = obj
    digest = hashlib.sha256()
    for name in sorted(covered):
        digest.update(name.encode())
        digest.update(inspect.getsource(covered[name]).encode())
    return digest.hexdigest(), sorted(covered)


def open_run_log() -> None:
    """Point MLflow at the run log on this machine, creating it on first use."""
    config.run_log_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(config.run_log_dir / 'mlflow.db').resolve().as_posix()}")
    if mlflow.get_experiment_by_name(config.run_log_experiment) is None:
        mlflow.create_experiment(config.run_log_experiment, artifact_location=(config.run_log_dir / "files").resolve().as_uri())
    mlflow.set_experiment(config.run_log_experiment)


def collect_metrics(
    results: dict[str, dict[str, pl.DataFrame]],
    report_net: pl.DataFrame,
    report_gross: pl.DataFrame,
    comparisons: pl.DataFrame,
) -> dict[str, float]:
    """The numbers of one run, by name. Used both to log a run and to check it against the reference."""
    metrics = {}
    gross = {row["portfolio"]: row for row in report_gross.iter_rows(named=True)}
    for row in report_net.iter_rows(named=True):
        name = row["portfolio"]
        daily = results[name]["daily"].filter(pl.col("timestamp").dt.date() >= row["start"])
        metrics.update({
            f"{name}.sharpe_after_costs": row["sharpe"],
            f"{name}.sharpe_before_costs": gross[name]["sharpe"],
            f"{name}.annual_return": row["annual_return"],
            f"{name}.annual_volatility": row["annual_volatility"],
            f"{name}.max_drawdown": row["max_drawdown"],
            f"{name}.final_value": row["final_value"],
            f"{name}.total_cost": daily["transaction_cost"].sum(),
        })
    for row in comparisons.iter_rows(named=True):
        key = "gap." + row["comparison"].replace(" ", "_")
        metrics.update({
            key: row["gap"],
            f"{key}.low_95": row["low_95"],
            f"{key}.high_95": row["high_95"],
            f"{key}.share_not_ahead": row["share_a_not_ahead"],
        })
    return {key: float(value) for key, value in metrics.items()}


def log_run(
    note: str,
    settings: dict,
    fingerprints: dict[str, str],
    results: dict[str, dict[str, pl.DataFrame]],
    report_net: pl.DataFrame,
    report_gross: pl.DataFrame,
    comparisons: pl.DataFrame,
    tables: dict[str, pl.DataFrame] | None = None,
    force: bool = False,
) -> str:
    """Write one run to the MLflow run log and return its id.

    A run with the same three fingerprints is the same specification, not a new trial:
    it is not logged again unless force=True.

    Stored: the settings as parameters; the fingerprints, package versions and note as tags;
    the report and comparison numbers as metrics; the daily returns and `tables` as files.
    """
    open_run_log()
    same = " and ".join(f"tags.{name}_fingerprint = '{value}'" for name, value in fingerprints.items())
    earlier = mlflow.search_runs(experiment_names=[config.run_log_experiment], filter_string=same)
    if len(earlier) > 0 and not force:
        run_id = earlier["run_id"].iloc[0]
        print(f"Already logged as run {run_id[:8]} (same settings, data and code). Nothing written.")
        return run_id

    # parameters: one entry per setting; nested settings become "name.key"
    params = {}
    for name, value in settings.items():
        if isinstance(value, dict):
            params.update({f"{name}.{key}": inner for key, inner in value.items()})
        else:
            params[name] = json.dumps(value) if isinstance(value, list) else value
    metrics = collect_metrics(results, report_net, report_gross, comparisons)

    packages = ["polars", "numpy", "lightgbm", "scikit-learn", "skfolio", "arch", "mlflow",
                "ml4t-data", "ml4t-engineer", "ml4t-backtest", "ml4t-diagnostic"]
    tags = {f"{name}_fingerprint": value for name, value in fingerprints.items()}
    tags.update({f"version.{p}": package_version(p) for p in packages})
    tags.update({"version.python": platform.python_version(), "note": note})

    with mlflow.start_run(run_name=note) as run:
        mlflow.log_params(params)
        mlflow.set_tags(tags)
        mlflow.log_metrics(metrics)
        mlflow.log_dict(settings, "settings.json")
        with tempfile.TemporaryDirectory() as folder:
            for name, result in results.items():
                result["daily"].write_parquet(Path(folder) / f"daily_{name}.parquet")
            for name, table in (tables or {}).items():
                table.write_parquet(Path(folder) / f"{name}.parquet")
            mlflow.log_artifacts(folder)
    print(f"Logged run {run.info.run_id[:8]}: {len(params)} parameters, {len(metrics)} metrics, {len(results) + len(tables or {}) + 1} files")
    return run.info.run_id


def run_ledger() -> pl.DataFrame:
    """Every run in the log, oldest first, with its headline numbers. This is the trial ledger."""
    open_run_log()
    runs = mlflow.search_runs(experiment_names=[config.run_log_experiment], order_by=["attributes.start_time ASC"])
    if len(runs) == 0:
        return pl.DataFrame()
    def column(name):
        return runs[name].tolist() if name in runs.columns else [None] * len(runs)
    return pl.DataFrame({
        "run": [run_id[:8] for run_id in runs["run_id"]],
        "logged": [stamp.strftime("%Y-%m-%d %H:%M") for stamp in runs["start_time"]],
        "reference": [value == "true" for value in column("tags.reference")],
        "note": column("tags.note"),
        "model_sharpe": column("metrics.model.sharpe_after_costs"),
        "benchmark_sharpe": column("metrics.benchmark.sharpe_after_costs"),
        "baseline_sharpe": column("metrics.baseline.sharpe_after_costs"),
        "model_minus_benchmark": column("metrics.gap.model_minus_benchmark"),
        "model_minus_baseline": column("metrics.gap.model_minus_baseline"),
        "settings": [str(value)[:8] for value in column("tags.settings_fingerprint")],
        "data": [str(value)[:8] for value in column("tags.data_fingerprint")],
        "code": [str(value)[:8] for value in column("tags.code_fingerprint")],
    })


def set_reference(run_id: str, replace: bool = False) -> str:
    """Mark one run as the reference: the result later runs are compared with. Returns the reference's id.

    If a reference already exists it is kept, unless replace=True.
    """
    open_run_log()
    client = mlflow.tracking.MlflowClient()
    current = mlflow.search_runs(experiment_names=[config.run_log_experiment], filter_string="tags.reference = 'true'")
    if len(current) > 0 and not replace:
        return current["run_id"].iloc[0]
    for old_id in current["run_id"] if len(current) > 0 else []:
        client.delete_tag(old_id, "reference")
    client.set_tag(run_id, "reference", "true")
    print(f"Run {run_id[:8]} is now the reference.")
    return run_id


def check_against_reference(
    fingerprints: dict[str, str],
    metrics: dict[str, float],
    tolerance: float = 1e-8,
) -> pl.DataFrame:
    """Compare this run's numbers with the reference run's.

    Same three fingerprints as the reference: every number must match, or an error is raised.
    Different fingerprints: no error. The table shows how each number moved.
    """
    open_run_log()
    found = mlflow.search_runs(experiment_names=[config.run_log_experiment], filter_string="tags.reference = 'true'")
    if len(found) == 0:
        raise ValueError("no reference run yet: call set_reference(run_id) first")
    reference = found.iloc[0]
    changed = [name for name, value in fingerprints.items() if reference[f"tags.{name}_fingerprint"] != value]

    table = pl.DataFrame([
        {"metric": key, "reference": float(reference[f"metrics.{key}"]), "this_run": value}
        for key, value in metrics.items() if f"metrics.{key}" in reference.index
    ]).with_columns((pl.col("this_run") - pl.col("reference")).alias("change"))

    if not changed:
        worst = table["change"].abs().max()
        if worst > tolerance:
            moved = table.filter(pl.col("change").abs() > tolerance)["metric"].to_list()
            raise ValueError(f"same settings, data and code as the reference, but {len(moved)} numbers moved (largest {worst:.2e}): {moved[:5]}")
        print(f"Same settings, data and code as reference {reference['run_id'][:8]}: all {table.height} numbers match (largest difference {worst:.1e}).")
    else:
        print(f"Changed against reference {reference['run_id'][:8]}: {', '.join(changed)}. The table shows how the numbers moved.")
    return table
