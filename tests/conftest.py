"""Shared pytest configuration: quick experiment runs write to a temporary results directory."""

from pathlib import Path

import pytest

from src import config


@pytest.fixture(autouse=True)
def _isolated_results_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the committed results/ files untouched by test runs."""
    monkeypatch.setattr(config, "RESULTS_DIR", str(tmp_path))
