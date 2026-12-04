# Guide for coding agents

Implements numerical checks of *A Pricing and Hedging Framework for Infinite-Dimensional Financial Markets*
(Hanchao Liu, HEC Montréal): thirteen experiments (`exp1`-`exp13`) covering Sections 2-4 of the paper. The paper is
theoretical; all inputs are simulated, no market data or API keys are used.

## Layout
- `src/`: flat library modules; `src/config.py` holds every parameter as a module-level variable (`*_PAPER` = paper-scale value, `*_RUN` = default executed value).
- `data/generate_synthetic.py`: synthetic market construction (the only data code).
- `exp/exp<N>.py`: one experiment each, run from the repository root as `python -m exp.exp<N> [--full]`; `exp/summary.py` aggregates the checks into `results/summary.csv`.
- `tests/`: pytest suite for `src/` and the experiment workflows.
- `results/`: `exp<N>_metrics.csv` (one row per check: `experiment,check,value,reference,tolerance,passed,note`), supporting tables, static `.png` plots, `RESULTS.md`.

## Commands
- Setup: `pip install -r requirements.txt` (QuantLib is used for one-dimensional cross-checks).
- Tests: `python -m pytest` (about 2.5 minutes); `python -m pytest -m "not market_data"` is equivalent, since no test uses market data.
- Experiments: `python -m exp.exp<N>` (default configuration) or `python -m exp.exp<N> --full` (paper-scale configuration; run times are noted next to the `*_PAPER` values in `src/config.py`). `exp2 --full` is estimated at 2-3 hours.
- Everything: `./reproduce.sh`.

## Conventions
- Parameters only in `src/config.py`; deviations from the paper are described only in `results/RESULTS.md`.
- Seeds are fixed; experiments call `src/` functions with their documented signatures.
- Only aggregate tables and static images go to `results/`; no date- or bar-indexed series, no `.html`.
- Rerunning an experiment overwrites its files in `results/`; after a rerun, check the numbers and verdicts in `results/RESULTS.md` against the new files and update them by hand.
