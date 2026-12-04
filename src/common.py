"""Shared helpers: seeding, Monte Carlo statistics, metric tables and figures."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config  # noqa: E402

METRIC_COLUMNS = ["experiment", "check", "value", "reference", "tolerance", "passed", "note"]


def make_rng(seed: int | None = None, offset: int = 0) -> np.random.Generator:
    """Generator seeded from ``config.SEED`` (+ ``offset``) unless ``seed`` is given."""
    return np.random.default_rng(config.SEED + offset if seed is None else seed)


def mean_se(x: np.ndarray, axis: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Sample mean and Monte Carlo standard error along ``axis``."""
    x = np.asarray(x, dtype=float)
    n = x.shape[axis]
    assert n > 1, "need at least two samples"
    return x.mean(axis=axis), x.std(axis=axis, ddof=1) / np.sqrt(n)


def metric_row(experiment: str, check: str, value: float, tolerance: float,
               reference: float = 0.0, note: str = "") -> dict:
    """One verification row: passed iff |value - reference| <= tolerance."""
    value, reference, tolerance = float(value), float(reference), float(tolerance)
    return {"experiment": experiment, "check": check, "value": value, "reference": reference,
            "tolerance": tolerance, "passed": bool(abs(value - reference) <= tolerance), "note": note}


def results_path(name: str, suffix: str) -> Path:
    """Path ``results/<name><suffix>``; the directory is created if needed."""
    out = Path(config.RESULTS_DIR)
    out.mkdir(parents=True, exist_ok=True)
    return out / f"{name}{suffix}"


def save_table(df: pd.DataFrame, name: str) -> Path:
    """Write an aggregate table (rows are parameter settings / checks, never dates) to results/<name>.csv."""
    path = results_path(name, ".csv")
    df.to_csv(path, index=False)
    return path


def save_metrics(rows: list[dict], name: str) -> pd.DataFrame:
    """Write the verification rows to results/<name>_metrics.csv and return them."""
    df = pd.DataFrame(rows, columns=METRIC_COLUMNS)
    save_table(df, f"{name}_metrics")
    return df


def save_figure(fig: plt.Figure, name: str) -> Path:
    """Save a static figure to results/<name>.png and close it."""
    path = results_path(name, ".png")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def run_cli(run: Callable[[bool], pd.DataFrame], description: str) -> None:
    """Command-line entry point shared by the experiments: ``--full`` selects the paper-scale configuration."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--full", action="store_true", help="use the paper-scale configuration")
    args = parser.parse_args()
    df = run(args.full)
    print(df.to_string(index=False))
    print(f"\npassed {int(df['passed'].sum())}/{len(df)} checks")
