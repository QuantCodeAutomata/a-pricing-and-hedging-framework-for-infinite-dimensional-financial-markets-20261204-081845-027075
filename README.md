# A Pricing and Hedging Framework for Infinite-Dimensional Financial Markets

Paper: Hanchao Liu, *A Pricing and Hedging Framework for Infinite-Dimensional Financial Markets*
(Department of Decision Sciences, HEC Montréal).

The paper extends the Black–Scholes framework to asset prices that are Hilbert-space-valued stochastic evolution
equations `dX = (AX + F(X))dt + B(X)dW` with an accumulation group `S(t) = e^{tA}`: Girsanov change of measure and
discounted martingales (Section 2), Yosida approximations and the Hilbert-valued Kolmogorov and Black–Scholes
equations (Theorem 2.4, Corollary 2.5), exact replication for strong and mild solutions (Theorems 2.6, 2.7),
real-valued claims for `A = rI` (Theorem 2.8, Proposition 2.9), no-arbitrage and completeness (Section 3), and
geometric Brownian motion in Hilbert space with pricing examples (Section 4).

The paper is theoretical and has no empirical tables. This repository checks its statements numerically: each
experiment instantiates a concrete market on a finite truncation of `l^2` (or a Fourier truncation of `L^2(0,2π)`),
verifies the identities, equations and convergence statements, and writes aggregate verification tables
(`results/exp<N>_metrics.csv`, one row per check) and static plots. No market data is used; all inputs are simulated
(`data/generate_synthetic.py`).

## Layout
- `src/` library modules; `src/config.py` holds every parameter (`*_PAPER` paper-scale value, `*_RUN` default executed value)
- `exp/` experiment scripts; `exp/summary.py` aggregates the checks
- `tests/` pytest suite; `data/generate_synthetic.py` synthetic market construction; `results/` tables, plots, `RESULTS.md`

| Experiment | Content (paper reference) |
|---|---|
| `exp1` | Hilbert-valued market: mild vs strong solution, Girsanov, discounted martingale, Remark 1 (Section 2) |
| `exp2` | Yosida approximations, Kolmogorov and Black–Scholes equations (Lemmas 2.1–2.3, Theorem 2.4, Corollary 2.5) |
| `exp3` | Replication with operator-valued strategies, strong solutions (Theorem 2.6) |
| `exp4` | Replication for mild solutions, Clark–Ocone (Theorem 2.7) |
| `exp5` | Real-valued claims, `A = rI`, delta hedging (Theorem 2.8, Proposition 2.9) |
| `exp6` | No-arbitrage in the lattice order (Section 3.1) |
| `exp7` | Completeness and asymptotic completeness (Section 3.2) |
| `exp8` | Geometric Brownian motion in Hilbert space (Section 4.1, Theorem 4.1) |
| `exp9` | Kolmogorov equation under weakened smoothness (Proposition 4.2, Theorem 4.3) |
| `exp10` | Example 1: Hilbert-valued calls, equation (2.141) |
| `exp11` | Example 2: real-valued diagonal calls, Theorem 4.4 |
| `exp12` | Example 3: arithmetic basket option |
| `exp13` | Segmented markets in `R^2` (Section 4.3) |

## Usage
```
pip install -r requirements.txt
python -m pytest                 # all tests
python -m exp.exp1               # default configuration
python -m exp.exp1 --full        # paper-scale configuration
python -m exp.summary            # results/summary.csv
./reproduce.sh                   # tests + all experiments
```
Seeds are fixed. Estimated `--full` run times are given next to the `*_PAPER` values in `src/config.py` and in
`results/RESULTS.md`. The paper-scale configuration of `exp2` is estimated at 2–3 hours; `reproduce.sh` runs it at the
default size, and `python -m exp.exp2 --full` runs the paper-scale one.
