# Results

Paper: Hanchao Liu, *A Pricing and Hedging Framework for Infinite-Dimensional Financial Markets* (Department of
Decision Sciences, HEC Montréal).

The paper is theoretical and reports no numerical tables or figures. Each experiment below instantiates a concrete market
on a finite truncation of `l^2` (or a Fourier truncation of `L^2(0,2π)`), and checks the paper's identities, equations and
convergence statements. A check passes when its measured value lies within the stated tolerance of the theoretical
reference value: Monte Carlo checks use `|z| <= 4` (or an equivalent band), analytic identities use machine-precision
tolerances (1e-9 to 1e-13), and rate checks compare a log-log slope with the theoretical rate. Every row is in
`results/exp<N>_metrics.csv` (columns `experiment,check,value,reference,tolerance,passed,note`); `results/summary.csv`
counts the rows. Verdicts: **reproduced** = all checks of the experiment pass; the paper gives no numbers to compare
with, so there is no "partially" or "not reproduced" row. All inputs are simulated; no market data is used.

Configuration of the final run: `--full` (paper-scale configuration of `src/config.py`) for experiments 1 and 3-13;
experiment 2 ran at its default (reduced) configuration (see Deviations).

| Experiment | Paper reference | Checks | Passed | Verdict |
|---|---|---|---|---|
| exp1 | Section 2: strong/mild solutions, Girsanov, martingale (Eqs. 2.1-2.10, Remark 1) | 38 | 38 | reproduced |
| exp2 | Theorem 2.4, Corollary 2.5, Lemmas 2.1-2.3 | 32 | 32 | reproduced (reduced scale) |
| exp3 | Theorem 2.6 | 21 | 21 | reproduced |
| exp4 | Theorem 2.7 | 17 | 17 | reproduced |
| exp5 | Theorem 2.8, Proposition 2.9 | 31 | 31 | reproduced |
| exp6 | Section 3.1 | 45 | 45 | reproduced |
| exp7 | Section 3.2 (Theorems 3.3, 3.7, Proposition 3.6) | 45 | 45 | reproduced |
| exp8 | Section 4.1, Theorem 4.1 | 45 | 45 | reproduced |
| exp9 | Proposition 4.2, Assumption 4.1, Theorem 4.3 | 50 | 50 | reproduced |
| exp10 | Example 1, Eq. (2.141) | 22 | 22 | reproduced |
| exp11 | Theorem 4.4, Example 2 | 39 | 39 | reproduced |
| exp12 | Example 3 | 35 | 35 | reproduced |
| exp13 | Section 4.3 | 31 | 31 | reproduced |

## General Hilbert-valued market dynamics: mild vs. strong solutions, Girsanov risk-neutral measure, and the discounted-price martingale property (Section 2)
Setup: `H = R^N`, `U = R^M` with `lambda_j ∝ 1/j^2`, diagonal non-scalar `A`, `B(x) = Σ_k <x,b_k> Γ_k`, `F(x) = B(x)θ`;
tables `exp1_*.csv`, plots `exp1_*.png`. Results (`exp1_metrics.csv`, 38/38 pass): strong vs. mild path
representation agree at the scheme rate (log-log slopes 0.52 and 0.53 vs. strong order 0.5; mild-vs-strong gap slope 1.0); the weak form (2.3) telescopes
to 1.9e-15; `E^P[dQ/dP] = 1` (value 1 within 0.0027); `W^Q` has mean/covariance consistent with `Q dt` (max |z| 2.5 and
1.9) and passes KS tests; `E^Q[S(-t)X_t] = x` (max |z| 1.6) and the conditional martingale checks (max |z| 2.0); the
importance-sampling estimate `E^P[(dQ/dP)S(-T)X_T]` agrees with `x` (|z| 0.15). Remark 1: `θ̂ = B^+F` recovers `θ` to 5e-15 when `B` is injective
(`N=12, M=6`) and recovers only the range component when `M > N` (`N=4, M=10`, kernel part nonzero). Errors fall with dt, N, M and the path count
(slope -0.499 in paths).

## Yosida approximations and numerical verification of the infinite-dimensional Kolmogorov and Black-Scholes equations (Theorem 2.4, Corollary 2.5)
Translation group on `L^2(0,2π)` with Fourier multipliers (`exp2_*.csv`, `exp2_*.png`; 32/32 pass). `S_n(t) → S(t)` strongly at rate
`1/n` (slope -0.996 for smooth data, generator error slope -1.0), the group is unitary (1e-16), the Yosida generator
matches its resolvent form (2e-13); Lemma 2.2 gives slope -2 for `E||(S_n-S)R||^2`; the Lemma 2.3 derivative
representations agree with finite differences (9e-8 and 6e-7 for the linear flow; 3.7e-3 and 4.9e-3 inside the Monte Carlo band for the quadratic payoff); the identity (2.51) holds for
`n = 4, 64, 1024, ∞` (|z| ≈ 1.0); `u_n → u` and `∂_t u_n → ∂_t u` at rate `1/n` (slopes -1.01, -1.0); the Kolmogorov equation (2.47) residual has
|z| = 1.95; the Black-Scholes residual (2.72) is 8.8e-4 against a tolerance of 2.7e-3, and `V(T,x) = G(x)` holds.

## Exact replication with operator-valued strategies for strong solutions: spanning by the bank account and its generator image (Theorem 2.6)
`N` in 2-10 with non-constant rates (`exp3_*.csv`, `exp3_*.png`; 21/21 pass). `{B_t, AB_t}` has rank 2 (rank 1 for constant `r`, as the negative
control); the analytic Greeks match finite differences (≤ 6.1e-7); (2.86) holds to 8.9e-16 and 8.3e-17; `V = φX + θB` to 8.9e-16; the projection construction equals the minimum-Frobenius
solution to 1.3e-15; (2.79) and the PDE (2.21) hold to 3.5e-9; terminal replication error 1.2e-15; `D_xV` is a genuine full matrix; the self-financing integration error falls with dt at slope 0.499
(reference 0.5, tolerance 0.2); the discounted value is a Q-martingale (max |z| 1.71 for both the mean and the conditional-mean checks); the Monte Carlo standard error falls at slope -0.505 in the path count.

## Exact replication for mild solutions via the Hilbert-valued Clark-Ocone formula (Theorem 2.7)
Diagonal GBM market (`exp4_*.csv`, `exp4_*.png`; 17/17 pass). The key identity (2.98) holds to 1.3e-13; the exact exponential
step reproduces the closed-form `D_s X_T` to 8.7e-16 and the Euler/Milstein restarts of the flow (2.102) converge at slopes 0.501/0.996; the pathwise Cameron-Martin derivative has error slope 2 in the window `h`; the
Clark-Ocone integrand from closed forms matches the regression (max relative L2 error 5.7e-3, max |z| 3.68); (2.106) gives `V = φX + θB` exactly (0); the terminal
replication error decays at slope 0.493 in dt; `S(-t)V_t` is a Q-martingale (max |z| 1.34 and 1.84).

## Real-valued contingent claims with A = rI: the infinite-dimensional Black-Scholes PDE and self-financing delta hedging (Theorem 2.8, Proposition 2.9)
Non-diagonal linear `B` (`exp5_*.csv`, `exp5_*.png`; 31/31 pass). The flow identity (2.120) holds to 1.4e-16 for commuting `Γ_k` and is
violated by the commutator for non-commuting `Γ_k` (one-step discrepancy equals the commutator to 1.1e-16), so the assumption behind (2.120) is
needed; PDE (2.122) residual |z| <= 0.9 (Monte Carlo), 1.4e-10 for the exactly priced quadratic claim, 7e-7 for the Gauss-Hermite claim; the
delta-hedging P&L has mean consistent with 0 (max |z| 1.6 and 1.9) and standard deviation decaying at slopes 0.503 and 0.486 in dt; `e^{-rt}V_t` is a martingale (max |z| 1.8).

## No-arbitrage in the Hilbert-lattice order: verification of the <=-arbitrage-free property and its obstruction mechanism (Section 3.1)
(`exp6_*.csv`, `exp6_*.png`; 45/45 pass). The Q-order axioms (reflexivity, antisymmetry, transitivity, lattice sup/inf, cone characterization) hold with 0 violations; among 254 admissible portfolios in each of two families with `V_0 = 0` (dense with
constant `r`, and diagonal with non-constant `r`; 100,000 paths each), no arbitrage event occurs (count 0 in both families), the Clopper-Pearson upper bounds on the frequency of terminal values in the cone are
0.265 and 0.192, and the sample means of `V_T` are consistent with 0 (max |z| 3.95 and 3.41) as are the conditional martingale checks (max |z| 2.45 and 3.13). Mechanism: for `F` outside the closure of the range,
`φ = P_t F` produces a deterministic nonzero drift of `S(-t)V_t` with vanishing stochastic part (7.1e-16) and a gain equal to the drift integral; the arbitrage-type
event has frequency 1; the in-range control has drift 6.6e-17. Range subtlety: truncated residuals are zero, the shift norms grow without bound,
the bounded-norm residual is positive and decays at slope -1.01 (reference -1), and is 0.787 of the tail floor (tolerance band 0.5 around 0.5).

## Market completeness: solvability of the replication operator equation and asymptotic completeness under noise truncation (Section 3.2)
(`exp7_*.csv`, `exp7_*.png`; 45/45 pass). `T R = Z` holds to 1.9e-16 in each truncated market and `φ` equals the Black-Scholes delta to 6.7e-16; `T` depends only on `X^n` (0 change); (3.15) satisfies `V = φX + θB` to 8.2e-16;
`||ξ^n − ξ||^2` decays at exponents -0.997 (call), -2.49 (linear polynomial claim) and -0.413 (incomplete claim)
against -1, -2.5 and -0.4; the replication error of the call, the bank-account construction and the polynomial claim decays at rates 0.489, 0.487 and 0.499 in dt (reference 0.5), and `||V^n_T − ξ||` decreases with `n`; for the constructed claim
`||φ^n|| ∝ n^{0.3}` (slope 0.30, growth factor 7.94 over the range of `n`), diverging, whereas the
bounded claims have `||φ^n|| ≤ 1` (excess ≤ 4.4e-16). Theorem 3.7: the shift is unique (kernel dimension 0) and equals the closed form (1.4e-16), with least-squares residual 1.5e-16, whenever the market is complete; with more noise than assets (kernel dimension 4) the shift is not unique and a random `Z` is not attainable.

## Geometric Brownian motion in Hilbert space: coordinate structure, series convergence, and existence/uniqueness of the risk-neutral measure (Section 4.1, Theorem 4.1)
(`exp8_*.csv`, `exp8_*.png`; 45/45 pass). OLS recovers the log-drifts and volatilities of the coordinates under `P` and `Q` (max |z| 2.44, 3.64, 2.60, 2.55 against a band of 4.98); the second moment `E||X_t||^2` (1.72 at t = 0.5, 1.81 at t = 1) matches the closed form and the series tail vanishes pathwise and in `L^2`;
`||θ||^2 = 0.522` equals its closed form; `(Σx)θ = (M−A)x` to 0; `E^P[dQ/dP] = 1` within 0.0105 and its second moment (1.70) matches the closed form (1.69);
discounted means equal `x^i` (max |z| 3.0 under `Q`, 2.06 by `P`-reweighting) and the conditional martingale check has max |z| 2.13; no coordinate is non-positive; uniqueness: the shift system has rank 100 and
solution error 1.8e-16, while the contrast with zero initial coordinates has rank deficiency 97 and a non-unique shift. Parameter studies: (4.21) gives `π^2/6 = 1.64`; (4.23)
diverges with growth exponent 3 for every `r ≠ 0` tested (0.05, 0.5, 1, 2; for `r = 0` the exponent is 1); the flexibility construction gives sums 1/3 (geometric `a`) and
1.64 (polynomial `a`).

## Kolmogorov equation under weakened payoff smoothness: differentiation under Bochner integrals and finite-N Gaussian truncation (Proposition 4.2, Assumption 4.1, Theorem 4.3)
(`exp9_*.csv`, `exp9_*.png`; 50/50 pass). For the tanh payoff and the kinked call payoff, tensor Gauss-Hermite, Sobol QMC and plain Monte Carlo agree
with the one-dimensional reference (|z| ≤ 1.41; Gauss-Hermite 6.8e-15 for tanh); the identities (4.63), (4.65), (4.67), (4.68) agree with finite differences
(≤ 4.5e-8 for tanh; 4.6e-12 and 3.3e-14 for the call); the finite-N equation (4.61) residual is 4e-17 (Gauss-Hermite); the convergence (4.70)-(4.74) holds below the
Lipschitz tail bounds; the limit equation (4.75) has residual 6e-17 and the Black-Scholes form (4.76) has relative residual 1.2e-7 (tanh) and 1.2e-5 (call);
for the call payoff the Gauss-Hermite error is 4.5e-4 (tolerance 4.9e-4, limited by the kink).
The integration-by-parts check (4.65) for the call payoff is a Monte Carlo check (|z| = 2.7).

## Example 1: closed-form pricing of Hilbert-space-valued European call options and the coordinatewise weak Black-Scholes equation (2.141)
(`exp10_*.csv`, `exp10_*.png`; 22/22 pass). Closed form (4.86) vs. Monte Carlo (|z| ≤ 2.4, standard error slope -0.496); `0 ≤ V_i ≤ x_i` holds on
the whole grid; the terminal distance decays as `sqrt(τ)` (slope 0.5); Greeks (4.91) agree with finite differences (4e-8, 6e-7); the estimates (4.92)-(4.94) hold (maximum
ratios 5.5e-3, 7.4e-5, 0.66) and the one in (4.94) blows up as `τ^{-1}` (slope -1); per-coordinate PDE (4.95) residual 3e-16; the assembled residual of (2.141) is 3e-16 (analytic) and 4.8e-7
(finite differences); QuantLib per-coordinate NPVs agree to 2.1e-16.

## Example 2 / Theorem 4.4: real-valued diagonal call options under a common interest rate and the real-valued Black-Scholes equation
(`exp11_*.csv`, `exp11_*.png`; 39/39 pass). Condition (4.20) partial sums for (4.21) reach `π^2/(6c)` (1.64 at `c = 1`); weighted-sum price (4.102) vs.
Monte Carlo (|z| ≤ 1.1) for geometric and polynomial decay of `a`; truncation error below the bound (ratio ≤ 0.05) at rates -0.5 (polynomial) and -0.705 (geometric); PDE (4.100) analytic residuals
≤ 2e-17, finite-difference residuals ≤ 3.4e-6 of second order; (2.142)-(2.143) residual equals the tail expression; QuantLib agrees to 3e-16; hedging P&L has mean consistent with 0 (|z| ≤ 1.6), standard deviation slope -0.49, and the
self-financing defect has order 0.99.

## Example 3: arithmetic basket options on Hilbert-space-valued assets and their semi-closed form via conditional one-dimensional Black-Scholes (Section 4.2)
(`exp12_*.csv`, `exp12_*.png`; 35/35 pass). Conditioning identity (4.107): the `(N-1)`-dimensional Gauss-Hermite integral equals the direct `N`-dimensional
integral (N = 4: 0.0280; N = 5: 0.0404) and Monte Carlo/QMC agree within their bands (conditioning reduces the variance to 3% and 4% of the direct estimator); `Γ` is continuous at `K`
(1e-12) and 1-Lipschitz (constant 1); `E|A_N − A_∞|` decays at rates -0.693 (geometric, reference -0.693) and -0.985 (polynomial, reference -1); the semi-closed form (4.111) (price 0.0567) agrees with brute-force
Monte Carlo through Monte Carlo over `A_∞`, QMC over the conditioning, and kernel-density quadrature; the PDE (4.100) residual is 1.7e-7 and -9.3e-6 at the two test points; QuantLib agrees with `Γ` to 1.1e-16.

## Segmented markets: pricing and replication of two-market contingent claims in H = R^2 (Section 4.3)
`r_1 = 0.03`, `r_2 = 0.05`, `σ_1 = 0.2`, `σ_2 = 0.3` (`exp13_*.csv`, `exp13_*.png`; 31/31 pass). Two-dimensional quadrature agrees with closed forms
(1.2e-4 for the kinked claim); Greeks match central differences (≤ 1.3e-6); the explicit matrix (4.127) solves `ΨB = R` and `ΨAB = Q` to 9e-16, equals the least-squares and symbolic solutions; the Gram
determinant of `(B_t, AB_t)` is positive for `r_1 ≠ r_2` and 8.7e-19 for `r_1 = r_2`; (4.128), (2.79) and the market-by-market decomposition (4.131) hold pathwise to ≤ 1e-15; the
terminal replication error decays at slope 0.49; `S(-t)V_t` is a martingale (max |z| 1.9). Incomplete-market illustration: the market-1-only hedge
leaves a variance that does not vanish as dt → 0 (finest/coarsest ratio 0.985) and matches the predicted `E∫ e^{2 r_1(T-s)}(∂_{x_2}V_1 σ_2 X^2)^2 ds` (difference 9e-5 within a band of 5.3e-4).

## Deviations from the paper
- The paper gives no parameter values, payoffs or truncation levels for any numerical instantiation; all of them (`src/config.py`) are choices of this replication. The paper's statements are verified on those instances only; pass/fail tolerances are set by this replication, not by the paper.
- exp2 (Theorem 2.4, Corollary 2.5) ran at a reduced configuration: 32 Fourier modes instead of 128, time step 1/64 instead of 1/256 and 20,000 paths instead of 100,000. The paper-scale configuration exceeded the replication's time limit (estimated 2-3 hours); run it with `python -m exp.exp2 --full`. No identity of the experiment failed at the reduced scale.
- Second moment of the Hilbert-valued GBM (exp8, Section 4.1): the coordinates are one-dimensional GBMs with drift `mu_i` and volatility `sqrt(lambda_i)`, hence `E||X_t||^2 = Σ_i (x^i)^2 exp((2 mu_i + lambda_i) t)`. The expression without the `lambda_i` term is rejected by the data (z = 22.7 and 31.3 against -0.44 and -0.48 with the term; `exp8_second_moment.csv`), and the version with the `lambda_i` term is the one used.
- exp5: the flow identity (2.120) is an assumption of Theorem 2.8 (Assumption 2.3(2)); it holds for the commuting `Γ_k` used in the PDE and hedging checks and is reported to fail for non-commuting `Γ_k` by exactly the commutator.
- exp6: the lattice order is the coordinatewise Q-order (4.83); the event `{0 < V_T}` is read as "`V_T` in `H_+` with at least one strictly positive coordinate". The mechanism and range-subtlety checks illustrate the paper's discussion and do not establish the converse of Corollary 3.2.
- exp7: the incompleteness demonstration claim is constructed by this replication for the diagonal model (the paper only asserts the existence of such a claim through Proposition 3.6).
- exp10-exp13 cross-check each one-dimensional leg against QuantLib's `AnalyticEuropeanEngine` (day-count Actual/365, maturities in whole days).

## Not reproduced
Nothing to report: the paper has no numerical results, and every statement of the selected experiments is verified numerically, except that the paper-scale configuration of exp2 was not run (see Deviations).
