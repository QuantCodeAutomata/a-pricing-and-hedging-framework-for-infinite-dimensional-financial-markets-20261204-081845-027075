"""Aggregate the verification rows of all experiments into results/summary.csv."""

import glob
from pathlib import Path

import pandas as pd

from src import config
from src.common import save_table


def run() -> pd.DataFrame:
    """Count checks and passes per experiment from results/exp*_metrics.csv."""
    frames = [pd.read_csv(p) for p in sorted(glob.glob(str(Path(config.RESULTS_DIR) / "exp*_metrics.csv")))]
    allrows = pd.concat(frames, ignore_index=True)
    summary = (allrows.groupby("experiment")["passed"].agg(n_checks="size", n_passed="sum").reset_index())
    summary["order"] = summary["experiment"].str.extract(r"(\d+)").astype(int)
    summary = summary.sort_values("order").drop(columns="order")
    save_table(summary, "summary")
    return summary


if __name__ == "__main__":
    print(run().to_string(index=False))
