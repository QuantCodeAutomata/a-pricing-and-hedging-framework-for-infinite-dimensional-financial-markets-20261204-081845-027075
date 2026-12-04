#!/usr/bin/env bash
# Runs the tests and every experiment; exp2 runs at its default size (its paper-scale run is estimated at 2-3 hours).
set -euo pipefail
python -m pytest -q
for i in 1 3 4 5 6 7 8 9 10 11 12 13; do
  python -m exp."exp$i" --full
done
python -m exp.exp2
python -m exp.summary
