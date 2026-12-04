"""All experiment parameters as module-level variables.

Each variable has a comment with its meaning, unit and source. For parameters that were
reduced for run time, ``*_PAPER`` holds the value of the paper-scale configuration and
``*_RUN`` the executed one; ``--full`` of an experiment selects the paper-scale value.
The paper (Liu, "A Pricing and Hedging Framework for Infinite-Dimensional Financial
Markets") gives no numerical values for the synthetic instances; every value below is
an instantiation of the paper's abstract objects ("not specified in the paper").
"""

# ---------------------------------------------------------------- global
SEED = 20240601  # base seed of every experiment (not specified in the paper)
RESULTS_DIR = "results"  # output directory for aggregate tables and static figures
MC_Z = 4.0  # half-width in standard errors of a Monte Carlo acceptance band (not specified in the paper)
T_MATURITY = 1.0  # maturity T in years (Section 2; T = 1 in the experiment designs)

# ---------------- exp12: Example 3, arithmetic basket options and semi-closed form (Section 4.2, (4.104)-(4.111))
EXP12_RATE = 0.03  # common interest rate r (per year; Example 3 uses a common rate; value not specified in the paper)
EXP12_TAU = 1.0  # time to maturity tau = T - t in years (T = 1, t = 0; = 365/365 so that QuantLib's Actual365Fixed matches exactly)
EXP12_LAM_C = 0.04  # lambda_i = c / i^2 with c = 0.04, i.e. first-asset volatility 0.2 (Section 4.2; c not specified in the paper)
EXP12_STRIKE = 1.0  # strike K > 0 of the basket call (4.104); sum_i a_i x_i = 1, so K = 1 is at the money before drift (not specified)
EXP12_N_MAX = 40  # truncation level standing in for N = infinity (tail <= 2^-40 e^{r tau}; not specified in the paper)
EXP12_N_LIST = [2, 3, 4, 6, 8, 12]  # truncation levels N of the finite-N prices (4.105) in the convergence tables
EXP12_N_SMALL = 4  # dimension N of the tensor Gauss-Hermite comparison (N <= 5 so that the node set fits in memory)
EXP12_GH_NODES_RUN = [8, 16, 32]  # Gauss-Hermite nodes per dimension used in the quadrature convergence table (executed)
EXP12_GH_NODES_PAPER = [8, 16, 32, 48]  # paper-scale list of nodes per dimension (not specified in the paper)
EXP12_GH_NODES_QUICK = [8, 16]  # nodes per dimension in the quick (test) configuration
EXP12_N_PATHS_RUN = 1_000_000  # Monte Carlo samples per estimator (executed by default, chunked)
EXP12_N_PATHS_PAPER = 10_000_000  # paper-scale sample size; the --full run takes about 10 times the default run time
EXP12_N_PATHS_QUICK = 40_000  # sample size of the quick (test) configuration
EXP12_CHUNK = 100_000  # Monte Carlo chunk size bounding the memory of the Gaussian sample matrix
EXP12_QMC_LOG2_RUN = 15  # log2 of the points per scrambled Sobol sequence (executed)
EXP12_QMC_LOG2_PAPER = 18  # paper-scale log2 of the points per scrambled Sobol sequence
EXP12_QMC_LOG2_QUICK = 11  # log2 of the points per Sobol sequence in the quick configuration
EXP12_QMC_REPS = 10  # independent scrambles giving the QMC standard error
EXP12_KDE_SAMPLES_RUN = 20_000  # samples of A_inf for the kernel density estimate of its law nu (4.111) (executed)
EXP12_KDE_SAMPLES_PAPER = 100_000  # paper-scale kernel density sample size
EXP12_KDE_SAMPLES_QUICK = 4_000  # kernel density sample size in the quick configuration
EXP12_PDE_PATHS_RUN = 400_000  # samples of the conditional representation for the PDE residual (4.100)/(2.143) (executed)
EXP12_PDE_PATHS_PAPER = 4_000_000  # paper-scale sample size of the PDE residual
EXP12_PDE_PATHS_QUICK = 40_000  # sample size of the PDE residual in the quick configuration
EXP12_PDE_REL_STEP = 2e-3  # relative central-difference step in x_i and absolute step (years) in t of the PDE residual
EXP12_PDE_N = 12  # number of coordinates entering the PDE sum (terms i > 12 carry weight a_i^2 <= 2^-26; not specified)
EXP12_QL_TAU_DAYS = [73, 182, 365]  # maturities in days (Actual365Fixed) of the QuantLib cross-check, tau = days/365
EXP12_QL_A_VALUES = [0.0, 0.3, 0.6, 0.9, 0.99]  # values a < K of the conditioning variable in the QuantLib cross-check
EXP12_POLY_EXPONENT = 2.0  # second coefficient sequence a_i = i^-2 (slower L^1 decay than a_i = 2^-i; not specified)
EXP12_POLY_N_MAX = 4000  # truncation standing in for N = infinity for the polynomial coefficients
EXP12_POLY_N_LIST = [5, 10, 20, 40, 80, 160]  # truncation levels of the polynomial L^1 convergence study
EXP12_POLY_PATHS = 20_000  # samples of the polynomial L^1 convergence study

# ---------------- exp3: Theorem 2.6, exact replication with operator-valued strategies (strong solutions)
EXP3_N_LIST = [2, 3, 4]  # dimensions N of H = R^N in the dimension study (Section 4.1 truncations; not specified in the paper)
EXP3_N_MAIN = 3  # dimension of the main market (not specified in the paper)
EXP3_VOL1 = 0.25  # volatility of the first coordinate, lam_i = vol1^2 / i^2 (not specified in the paper)
EXP3_GH_NODES = 8  # Gauss-Hermite nodes per coordinate of the tensor rule (numerical, not in the paper)
EXP3_GH_NODES_ID_LIST = [24, 20, 14]  # nodes per coordinate of the high-accuracy rule for N in EXP3_N_LIST (numerical)
EXP3_STEPS_LIST_PAPER = [10, 20, 40, 80, 160, 320]  # rebalancing dates per year, dt study (not specified in the paper)
EXP3_STEPS_LIST_RUN = [10, 20, 40, 80, 160]  # executed set of rebalancing counts
EXP3_STEPS_LIST_QUICK = [8, 16, 32]  # tests
EXP3_PATHS_PAPER = 20000  # Monte Carlo paths, paper-scale (est. --full runtime ~15 min)
EXP3_PATHS_RUN = 2000  # executed paths (run time ~4 min)
EXP3_PATHS_QUICK = 400  # tests
EXP3_PATHS_LIST_RUN = [1000, 2000, 4000, 8000, 16000, 32000]  # path counts of the path study (terminal martingale mean error)
EXP3_N_STATES = 300  # sampled states (t, X_t) for the machine-precision identities (numerical)
EXP3_FD_REL_STEP = 1e-4  # relative step of the central finite differences (numerical)
EXP3_MC_BATCH = 500  # states per vectorised batch (memory control)
EXP3_MARTINGALE_TIMES = [0.25, 0.5, 0.75, 1.0]  # times at which S(-t)V(t,X_t) is sampled (Eq. 2.92)

# ---------------- exp1: Hilbert-valued market dynamics, Girsanov and mild vs strong solutions (Section 2)
EXP1_N_ASSETS = 8  # N, dimension of the truncated H = R^N (not specified in the paper; spec range 4-32)
EXP1_N_NOISE = 6  # M, dimension of the truncated noise space U = R^M (not specified in the paper)
EXP1_N_TERMS = 3  # K, number of terms of B(x)u = sum_k <x,b_k> Gamma_k u (not specified in the paper)
EXP1_ETA_SCALE = 0.5  # eta_j = scale / j, U0-coordinates of the constant Girsanov shift theta (2.5); ||theta||^2_{U0} ~ 0.4, moderate so that dQ/dP has a light tail
EXP1_N_STEPS_MC = 50  # Euler steps of the Monte Carlo experiments (dt = T/50; bias O(dt) is far below the Monte Carlo error)
EXP1_N_PATHS_PAPER = 1_000_000  # paths of the Girsanov / martingale experiments, paper-scale (estimated run time of --full ~ 15 min)
EXP1_N_PATHS_RUN = 100_000  # executed by default
EXP1_N_PATHS_QUICK = 4_000  # tiny configuration used by the tests
EXP1_N_PATHS_CONV_PAPER = 100_000  # paths of the dt/N/M convergence studies, paper-scale
EXP1_N_PATHS_CONV_RUN = 20_000  # executed by default
EXP1_N_PATHS_CONV_QUICK = 1_000  # tiny configuration used by the tests
EXP1_CHUNK = 2_000  # paths simulated per chunk (memory control)
EXP1_STEPS_LIST = (4, 8, 16, 32, 64, 128)  # number of time steps of the dt-convergence study (dt = T / steps)
EXP1_STEPS_REF = 1_024  # time steps of the very fine reference solution on the same Brownian paths
EXP1_STEPS_LIST_QUICK = (4, 8, 16, 32)  # tiny configuration used by the tests
EXP1_STEPS_REF_QUICK = 256  # tiny configuration used by the tests
EXP1_N_TRUNC_LIST = (2, 4, 8, 16, 32)  # space truncations N of the N-convergence study (reference N = 32)
EXP1_M_TRUNC_LIST = (1, 2, 4, 8, 16)  # noise truncations M of the M-convergence study (reference M = 16)
EXP1_N_WEAK_TEST = 4  # number of test vectors h in H of the weak-form check (2.3)
EXP1_PINV_N_STATES = 200  # sampled states X_t for the pseudo-inverse test (Remark 1)
EXP1_PINV_CONFIGS = ((12, 6), (4, 10))  # (N, M) with N >= M (injective B) and N < M (non-injective B)
EXP1_KS_P_MIN = 0.001  # acceptance level of the Kolmogorov-Smirnov p-value (not specified in the paper)

# ---------------- exp9: Kolmogorov equation under weakened payoff smoothness, finite-N Gaussian truncation (Section 4.1, (4.51)-(4.76))
EXP9_T_EVAL = 0.5  # time t in (0, T) at which the identities (4.61)-(4.69) are verified (T = 1; value not specified in the paper)
EXP9_T_GRID = [0.1, 0.25, 0.5, 0.75, 1.0]  # grid of t over which the sup in (4.70)-(4.74) is taken (not specified in the paper)
EXP9_N_TENSOR = 4  # dimension N of the tensor Gauss-Hermite / Sobol / Monte Carlo identities (N <= 5; not specified in the paper)
EXP9_N_FULL = 2048  # number of stored coordinates standing in for N = infinity in the convergence study (not specified in the paper)
EXP9_N_LIST = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]  # truncation levels N of the convergence study (4.70)-(4.74)
EXP9_N_LIST_QUICK = [2, 8, 32, 128]  # truncation levels in the quick (test) configuration
EXP9_X_POWER = 1.5  # x_i = i^-1.5, so that x is in l^2 (Section 4.1 needs x in H; the decay is not specified in the paper)
EXP9_MONEYNESS = 1.0  # strikes K_i = moneyness * x_i of the coordinatewise calls (4.84), at the money (not specified in the paper)
EXP9_GH_NODES_RUN = [8, 16, 32]  # Gauss-Hermite nodes per dimension (tensor rule on R^N) executed by default
EXP9_GH_NODES_PAPER = [8, 16, 32, 48]  # paper-scale list of nodes per dimension (--full)
EXP9_GH_NODES_QUICK = [8, 16]  # nodes per dimension in the quick configuration
EXP9_GL_NODES = 160  # Gauss-Legendre nodes per piece of the one-dimensional reference integrals (kinks are break points)
EXP9_QMC_LOG2_RUN = 15  # log2 of the points per scrambled Sobol sequence (executed)
EXP9_QMC_LOG2_PAPER = 18  # paper-scale log2 of the points per Sobol sequence
EXP9_QMC_LOG2_QUICK = 11  # log2 of the points per Sobol sequence in the quick configuration
EXP9_QMC_REPS = 10  # independent scrambles giving the QMC standard error
EXP9_MC_PATHS_RUN = 400_000  # iid Monte Carlo samples (executed)
EXP9_MC_PATHS_PAPER = 4_000_000  # paper-scale iid Monte Carlo sample size
EXP9_MC_PATHS_QUICK = 20_000  # iid Monte Carlo samples in the quick configuration
EXP9_FD_STEP = 1e-5  # central-difference step in t (years) for finite differences of u^N (relative step in x: EXP9_FD_REL_STEP_X)
EXP9_FD_REL_STEP_X = 1e-3  # relative central-difference step in x_i

# ---------------- exp4: Theorem 2.7, mild replication via the Hilbert-valued Clark-Ocone formula
EXP4_N_MAIN = 6  # number of coordinates N of the main diagonal market (Section 4.1 truncation; the design asks for N = 2..10)
EXP4_N_LIST = [2, 4, 6, 10]  # dimensions of the dimension study
EXP4_VOL1 = 0.3  # volatility of the first coordinate, lam_i = vol1^2 / i^2 (not specified in the paper)
EXP4_MONEYNESS = 1.0  # strikes K_i = moneyness * x0_i, x0_i = 1 (Eq. 4.84; not specified in the paper)
EXP4_GAIN = 4.0  # steepness of the smooth payoffs a_i tanh(gain (x - K_i)) (not specified in the paper)
EXP4_GH_NODES = 48  # Gauss-Hermite nodes of the one-dimensional quadrature (numerical)
EXP4_STEPS_LIST_PAPER = [10, 20, 40, 80, 160, 320]  # rebalancing dates per year, dt study
EXP4_STEPS_LIST_RUN = [10, 20, 40, 80, 160]  # executed set (measured runtime of the default run ~2.3 min)
EXP4_STEPS_LIST_QUICK = [8, 16, 32]  # tests
EXP4_PATHS_PAPER = 100_000  # Monte Carlo paths, paper-scale (measured --full runtime ~17 min)
EXP4_PATHS_RUN = 20_000  # executed paths
EXP4_PATHS_QUICK = 2_000  # tests
EXP4_PATHS_LIST_RUN = [1000, 2000, 4000, 8000, 16000, 32000]  # path counts of the path study
EXP4_BATCH = 5_000  # paths per vectorised batch (memory control)
EXP4_FLOW_PATHS_RUN = 20_000  # paths of the flow-identity study (Eq. 2.102)
EXP4_FLOW_PATHS_QUICK = 4_000  # tests
EXP4_FLOW_START = 0.5  # restart time s of the flow identity and of the Cameron-Martin check (not specified in the paper)
EXP4_FLOW_STEPS_LIST = [10, 20, 40, 80, 160]  # grid sizes on [s, T] of the flow-identity study
EXP4_CM_BASE_STEPS = 32  # grid size on [s, T] of the Cameron-Martin check
EXP4_CM_WINDOWS = [16, 8, 4, 2, 1]  # shift windows h = window * dt of the Cameron-Martin check
EXP4_REGRESSION_PATHS_PAPER = 200_000  # paths of the Clark-Ocone regression, paper-scale
EXP4_REGRESSION_PATHS_RUN = 100_000  # executed paths
EXP4_REGRESSION_PATHS_QUICK = 30_000  # tests
EXP4_REGRESSION_TIMES = [0.25, 0.5]  # times s at which Z_s is regressed (accepted)
EXP4_REGRESSION_TIME_LATE = 0.8  # late time reported only (polynomial basis cannot resolve the call kink; table only)
EXP4_REGRESSION_DEGREE = 7  # polynomial degree of the regression basis in X_s (numerical)
EXP4_REGRESSION_STEPS = 20  # grid size on [s, T] of the pathwise derivative (numerical)
EXP4_KEY_STATES = 2000  # sampled states (s, X_s) of the key-identity check (Eq. 2.98)
EXP4_MARTINGALE_TIMES = [0.25, 0.5, 0.75, 1.0]  # times at which S(-t)V_t is sampled

# ---------------- exp5: A = rI, pricing PDE and delta hedging (Theorem 2.8, Proposition 2.9)
EXP5_N_ASSETS = 6  # N, dimension of H = R^N (not specified in the paper; spec range 5-20)
EXP5_N_NOISE = 4  # M, dimension of U = R^M (not specified in the paper; spec range 5-30; kept small so that Gauss-Hermite in M dimensions is exact enough)
EXP5_RATE = 0.03  # common interest rate r of A = rI and the bank account beta_t = e^{rt} (per year; not specified in the paper)
EXP5_CLAIM_STRIKES = (1.0, 0.0)  # K_c of the smooth claim G(x) = sum_c w_c s log(1+exp((<a_c,x>-K_c)/s)) (not specified in the paper)
EXP5_CLAIM_WEIGHTS = (1.0, 0.5)  # w_c of the smooth claim (not specified in the paper)
EXP5_CLAIM_SCALE = 0.1  # smoothing scale s of the softplus claim (G' and G'' bounded and Lipschitz, as required in Section 2.2)
EXP5_TAUS = (0.9, 0.5, 0.25)  # times to maturity tau = T - t of the PDE test points (years)
EXP5_N_STATES = 2  # states x per tau: x0 and one lognormal perturbation of x0 (6 (t,x) points in total)
EXP5_N_STEPS_MC = 190  # Euler steps over the horizon 0.95 = max(tau) + h of the PDE/flow simulation (dt = 0.005)
EXP5_FD_STEPS = 10  # steps of the central time difference of d_tV (h = 10 dt = 0.05)
EXP5_N_PATHS_PAPER = 400_000  # paths of the PDE / tangent-flow Monte Carlo, paper-scale (estimated run time of --full ~ 7 min)
EXP5_N_PATHS_RUN = 100_000  # executed by default
EXP5_N_PATHS_QUICK = 4_000  # tiny configuration used by the tests
EXP5_CHUNK = 5_000  # paths per chunk (memory control)
EXP5_N_NODES = 7  # Gauss-Hermite nodes per noise dimension (converged to 1e-7 against 11 nodes)
EXP5_N_FINE = 128  # steps of the exact fine grid on which the hedge is evaluated (T = 1)
EXP5_REBALANCE_STEPS = (2, 4, 8, 16, 32, 64, 128)  # numbers of rebalancing dates of the hedging study
EXP5_N_PATHS_HEDGE_QUAD_PAPER = 40_000  # hedged paths for the exactly priced quadratic claim, paper-scale
EXP5_N_PATHS_HEDGE_QUAD_RUN = 10_000  # executed by default
EXP5_N_PATHS_HEDGE_QUAD_QUICK = 1_500  # tiny configuration used by the tests
EXP5_N_PATHS_HEDGE_GH_PAPER = 1_000  # hedged paths for the softplus claim (Gauss-Hermite prices at every date), paper-scale
EXP5_N_PATHS_HEDGE_GH_RUN = 300  # executed by default
EXP5_N_PATHS_HEDGE_GH_QUICK = 100  # tiny configuration used by the tests
EXP5_N_FINE_QUICK = 32  # tiny configuration used by the tests
EXP5_REBALANCE_STEPS_QUICK = (2, 4, 8, 16, 32)  # tiny configuration used by the tests

# ---------------- exp13: segmented markets, pricing and replication of two-market claims in H = R^2 (Section 4.3)
EXP13_R1 = 0.03  # risk-free rate of market 1, B^1_t = exp(r1 t) (Eq. 4.112; value fixed by the experiment design)
EXP13_R2 = 0.05  # risk-free rate of market 2, B^2_t = exp(r2 t), r1 != r2 (Eq. 4.112)
EXP13_SIGMA1 = 0.2  # volatility of asset 1 (Eq. 4.113; design value)
EXP13_SIGMA2 = 0.3  # volatility of asset 2 (Eq. 4.113; design value)
EXP13_X0 = 1.0  # initial price of both assets X^i_0 (not specified in the paper)
EXP13_K1 = 1.0  # strike of the market-1 call leg in G_1 (Eq. 4.117; not specified in the paper)
EXP13_K2 = 1.0  # strike of the cross-market call leg in G_1 (not specified in the paper)
EXP13_C = 0.5  # weight of the cross-market leg (x_2 - K2)^+ in G_1 (not specified in the paper)
EXP13_K3 = 0.0  # strike of the spread G_2 = (x_1 - x_2 - K3)^+; 0 gives the exchange option with a closed form (not specified)
EXP13_GH_NODES_LIST = [25, 50, 100, 200, 300]  # nodes per dimension of the 2-D Gauss-Hermite convergence study on the kinked payoff
EXP13_GH_NODES_SMOOTH = 60  # nodes per dimension for the smoothed claim (analytic-integrand Greeks check)
EXP13_EPS_SMOOTH = 0.1  # smoothing width of psi_eps(y) = eps log(1 + exp(y/eps)) in the Greeks check (numerical)
EXP13_STATES = 200  # number of sampled states (t, x) for the Greeks and identity checks
EXP13_MC_PATHS_RUN = 400_000  # paths of the conditional Monte Carlo price check
EXP13_STEPS_LIST_PAPER = [25, 50, 100, 200, 400]  # rebalancing dates, dt study (paper design: 50-400)
EXP13_STEPS_LIST_RUN = [25, 50, 100, 200]  # executed set
EXP13_STEPS_LIST_QUICK = [10, 20, 40]  # tests
EXP13_PATHS_PAPER = 100_000  # paths of the hedging study, paper-scale (measured --full runtime ~2.2 min)
EXP13_PATHS_RUN = 50_000  # executed paths (measured runtime of the default run ~35 s)
EXP13_PATHS_QUICK = 4_000  # tests
EXP13_BATCH = 10_000  # paths per vectorised batch (memory control)
EXP13_MARTINGALE_FRACTIONS = [0.25, 0.5, 0.75, 1.0]  # fractions of T at which S(-t) V_t is sampled
EXP13_PATHS_LIST_RUN = [1000, 2000, 4000, 8000, 16000, 32000]  # path counts of the path study

# ---------------- exp2: Yosida approximations, Kolmogorov and Black-Scholes equations on L2(0,2pi) (Section 2.1, Theorem 2.4, Cor. 2.5)
EXP2_N_MODES_PAPER = 128  # positive Fourier modes K of the real field H = L2(0,2pi) (not specified in the paper)
EXP2_N_MODES_RUN = 32  # executed number of positive Fourier modes (reduced for run time)
EXP2_N_MODES_QUICK = 16  # modes in the test configuration
EXP2_T = 0.5  # time horizon of the group/Yosida/Kolmogorov checks in years (not specified in the paper)
EXP2_DT_PAPER = 1.0 / 256.0  # time step of the exponential scheme at paper scale (years)
EXP2_DT_RUN = 1.0 / 64.0  # executed time step of the exponential scheme (years)
EXP2_DT_QUICK = 1.0 / 32.0  # time step in the test configuration (years)
EXP2_PATHS_PAPER = 100000  # Monte Carlo paths at paper scale (not specified in the paper); estimated run time of --full about 2-3 hours (scales with modes x steps x paths relative to the 90 s default run)
EXP2_PATHS_RUN = 20000  # executed Monte Carlo paths
EXP2_PATHS_QUICK = 2000  # paths in the test configuration
EXP2_PATH_CHUNK = 2000  # paths simulated per chunk (memory bound, numerical)
EXP2_NOISE_SCALE = 0.5  # c in lam_k = c (1+k^2)^-2, eigenvalues of Q (not specified in the paper)
EXP2_GAMMA_POWER = 3.0  # smoothing multiplier (1+|k|)^-p of Gamma in B(x)u = <x,b> Gamma(u) (Section 2.1 example, p = 3)
EXP2_YOSIDA_N = [4, 16, 64, 256, 1024, 4096]  # Yosida parameters n of A_n = n A R(n,A) (Lemma 2.1), numerical
EXP2_TRACE_MODES = 4  # noise modes m (2m+1 basis elements of U0) in the trace sums of the Monte Carlo residuals; truncation error in table exp2_convergence_dt (numerical)
EXP2_CV_HALF_WINDOW = 4  # central time-difference half width in steps for d_t u (numerical)
EXP2_FD_STEP = 1e-3  # finite-difference step in x for Lemma 2.3 checks (numerical)
EXP2_K_LIST = [8, 16, 32, 64]  # Fourier truncation levels of the convergence table (numerical)
EXP2_DT_LIST = [1.0 / 8.0, 1.0 / 16.0, 1.0 / 32.0, 1.0 / 64.0]  # time steps of the weak/strong convergence table (years)

# ---------------- exp7: market completeness and asymptotic completeness (Section 3.2, Section 4.1)
EXP7_N_OP_PAPER = 1000  # N, number of coordinates of the operator checks, paper-scale (spec range 10^2-10^3); dense SVDs, measured run time of --full about 100 s
EXP7_N_OP_RUN = 128  # executed by default
EXP7_N_OP_QUICK = 16  # tiny configuration used by the tests
EXP7_VOL1 = 0.2  # volatility of the first coordinate, lam_i = vol1^2 / i^lam_power (Section 4.1; not specified numerically in the paper)
EXP7_LAM_POWER = 2.0  # decay exponent of the noise eigenvalues lam_i (trace class for > 1; not specified in the paper)
EXP7_N_STATES = 4  # sampled states X_s per truncation n in the operator checks (paper-scale 6)
EXP7_STRIKE_MONEYNESS = 1.0  # K_i = moneyness * x_i for the call claims g_i(x) = (x - K_i)^+ (Section 4.1)
EXP7_POLY_RATE = 0.75  # claim xi^i = a_i X^i_T with a_i = i^(-rate), in l^2 for rate > 1/2 (Section 4.1, weighted coordinate claims)
EXP7_GEO_RATE = 0.5  # claim xi^i = a_i X^i_T with a_i = rate^i
EXP7_INCOMPLETE_POWER = 0.3  # claim xi^i = c_i (X^i_T - x_i e^{r_i T}) with c_i = i^power; in L^2(Omega;H) iff power < 1/2, and ||phi^n||_{L(H)} = n^power diverges (Prop. 3.6)
EXP7_N_TAIL = 1_000_000  # number of coordinates in the closed-form tail sums approximating the infinite market
EXP7_N_PATHS_PAPER = 400_000  # Monte Carlo paths of the L2-error / isometry checks, paper-scale
EXP7_N_PATHS_RUN = 100_000  # executed by default
EXP7_N_PATHS_QUICK = 10_000  # tiny configuration used by the tests
EXP7_N_MC_COORD = 32  # coordinates simulated in the Monte Carlo checks of E||xi^n - xi||^2
EXP7_N_ISO_TIMES = 32  # midpoint times of the Ito-isometry check E int ||Z||^2 ds = E||M_T - M_0||^2
EXP7_N_CO_COORD = 6  # coordinates of the Clark-Ocone check
EXP7_N_CO_STATES = 4  # conditioning states per coordinate and time in the Clark-Ocone check
EXP7_N_PATHS_INNER_PAPER = 1_000_000  # inner paths of the Clark-Ocone conditional expectations, paper-scale
EXP7_N_PATHS_INNER_RUN = 200_000  # executed by default
EXP7_N_PATHS_INNER_QUICK = 40_000  # tiny configuration used by the tests
EXP7_HEDGE_STEPS = (8, 16, 32, 64, 128, 256)  # rebalancing dates of the replication study (T = 1)
EXP7_HEDGE_STEPS_QUICK = (8, 16, 32, 64)  # tiny configuration used by the tests
EXP7_N_HEDGE_COORD = 8  # coordinates hedged in the replication study (n = 1, 2, 4, 8 truncated markets)
EXP7_N_PATHS_HEDGE_PAPER = 20_000  # hedged paths, paper-scale
EXP7_N_PATHS_HEDGE_RUN = 5_000  # executed by default
EXP7_N_PATHS_HEDGE_QUICK = 1_500  # tiny configuration used by the tests
EXP7_CONTRAST = (4, 8)  # (assets, noise sources) of the non-injective market in the Theorem 3.7 contrast
EXP7_ALPHA_MU_GAP = 1.0  # exponent of mu_i - r_i = lam_i^gap in diagonal_market (Eq. 4.11: sum (mu-r)^2/lam < infinity)

# ---------------- exp10: Example 1, closed-form Hilbert-valued call options and the coordinatewise weak Black-Scholes equation (Section 2.3 (2.141), Section 4.1 (4.83)-(4.95))
EXP10_VOL1 = 0.2  # volatility of the first coordinate, lam_i = vol1^2 / i^2 (Section 4.1; value not specified in the paper)
EXP10_LAM_POWER = 2.0  # decay exponent of lam_i (trace class for > 1; not specified in the paper)
EXP10_R_LOW = 0.01  # smallest coordinate rate r_i (bounded diagonal generator A = diag(r), non-constant; not specified in the paper)
EXP10_R_HIGH = 0.08  # largest coordinate rate r_i (not specified in the paper)
EXP10_X_POWER = 1.0  # x_i = i^-1 so that x lies in l^2 = H (Section 4.1 needs x in H; the decay is not specified in the paper)
EXP10_MONEYNESS = 1.0  # strikes K_i = moneyness * x_i of the payoff (4.84), at the money (not specified in the paper)
EXP10_N_MAX_RUN = 10_000  # coordinates standing in for N = infinity in the truncation / summability studies (executed)
EXP10_N_MAX_PAPER = 100_000  # paper-scale number of coordinates (--full; array operations only, run time ~ 1 min)
EXP10_N_MAX_QUICK = 1_000  # coordinates in the quick (test) configuration
EXP10_N_TRUNC_LIST = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1_000, 2_000, 5_000]  # truncation levels N of the tail table (4.90)
EXP10_T_EVAL = 0.25  # evaluation time t < T of the main checks, tau = 0.75 years (not specified in the paper)
EXP10_T_GRID = [0.0, 0.25, 0.5, 0.75, 0.9, 0.99, 0.999]  # grid of t < T for the estimates (4.92)-(4.94), including near maturity
EXP10_TAU_LIST = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6]  # tau = T - t of the terminal-limit table (years)
EXP10_N_MC_COORD = 16  # coordinates compared with Monte Carlo risk-neutral valuation (4.85)/(2.13)
EXP10_MC_PATHS_RUN = 2_000_000  # Monte Carlo samples (antithetic, counting both members of a pair), executed
EXP10_MC_PATHS_PAPER = 20_000_000  # paper-scale sample size (measured --full run time of the whole experiment: about 20 s)
EXP10_MC_PATHS_QUICK = 100_000  # quick (test) configuration
EXP10_MC_CHUNK = 100_000  # samples per chunk (memory control)
EXP10_MC_PATHS_LIST = [1_000, 4_000, 16_000, 64_000, 256_000, 1_024_000]  # sample sizes of the Monte Carlo convergence table
EXP10_MC_SLOPE_TOL = 0.15  # tolerance of the observed Monte Carlo log-log slope around -1/2 (numerical)
EXP10_BOUND_X_LOG10 = [-6.0, -3.0, 0.0, 3.0, 6.0]  # log10 of x_i / K_i on the grid of the bound check (4.90), includes extreme values
EXP10_BOUND_TAU = [1e-6, 1e-3, 0.1, 1.0, 10.0]  # tau values (years) of the bound grid, includes extremes (numerical)
EXP10_BOUND_LAM = [1e-4, 4e-2, 1.0, 4.0]  # lambda_i values of the bound grid (numerical)
EXP10_BOUND_R = [0.0, 0.01, 0.08, 0.5]  # rates of the bound grid (numerical)
EXP10_FD_REL_STEP = 1e-3  # relative central-difference step in x_i for the Greeks / H-valued residual (numerical)
EXP10_FD_STEP_T = 1e-4  # central-difference step in t (years) of the finite-difference PDE residuals (numerical)
EXP10_FD_STEPS_LIST = [4e-2, 2e-2, 1e-2, 5e-3, 2.5e-3, 1.25e-3]  # steps of the finite-difference convergence table (relative in x, absolute in t)
EXP10_N_RESID_LIST = [4, 8, 16, 32, 64, 128]  # truncations N of the directional finite-difference residual of (2.141)
EXP10_N_RESID_LIST_QUICK = [4, 8, 16]  # quick (test) configuration
EXP10_N_PDE_COORD = 8  # coordinates of the per-coordinate finite-difference residual (4.95)
EXP10_QL_TAU_DAYS = [1, 30, 91, 182, 365]  # maturities in days (Actual365Fixed) of the QuantLib check, tau = days / 365
EXP10_N_QL_COORD = 20  # coordinates priced with ql.AnalyticEuropeanEngine
EXP10_N_GREEK_COORD = 200  # coordinates of the Greeks check (4.91); beyond this vol_i sqrt(tau) is so small that a coordinate is a numerical kink
EXP10_GREEK_STEP_SD = 0.001  # central-difference step of the Greeks in units of x_i sqrt(lam_i tau), the width of the smooth region of V_i (numerical)

# ---------------- exp8: geometric Brownian motion in Hilbert space, series convergence, Girsanov and uniqueness of Q (Section 4.1, (4.1)-(4.24))
EXP8_VOL1 = 0.2  # volatility of the first coordinate, lam_i = vol1^2 / i^2 (not specified in the paper)
EXP8_N_SERIES = 100_000  # number of coordinates of the closed-form series checks standing in for N = infinity (not specified in the paper)
EXP8_N_COORD = 100  # coordinates simulated in the Monte Carlo checks (not specified in the paper)
EXP8_N_COORD_QUICK = 30  # tiny configuration used by the tests
EXP8_N_PATHS_PAPER = 100_000  # Monte Carlo paths, paper-scale (measured: default run ~8 s, --full ~55 s, peak RSS < 0.4 GiB)
EXP8_N_PATHS_RUN = 10_000  # executed by default
EXP8_N_PATHS_QUICK = 3_000  # tiny configuration used by the tests
EXP8_N_STEPS = 20  # time steps of the exact-sampling grid on [0, T] (not specified in the paper)
EXP8_CHUNK = 2_000  # paths per simulation chunk (memory control)
EXP8_X_POWER = 1.0  # x_i = i^-1 so that x is in l^2 = H (the second-moment series needs x in H; not specified in the paper)
EXP8_MU_GAP_POWER = 1.0  # mu_i - r_i = lam_i (Eq. 4.20-4.21 with lam_i = 1/i^2 up to the scale vol1^2)
EXP8_MU_GAP_POWER_GIRSANOV = 0.8  # mu_i - r_i = lam_i^0.8 so that ||theta||^2 = sum lam_i^0.6 ~ 0.8 is moderate (Eq. 4.11 holds for lam_power*(2*0.8-1) = 1.2 > 1)
EXP8_RATES_B = [0.0, 0.05, 0.5, 1.0, 2.0]  # constant rates r of the counterexample (4.23)-(4.24)
EXP8_N_LIST = [10, 100, 1_000, 10_000, 100_000]  # truncation levels of the partial-sum tables
EXP8_FLEX_GEO = 0.5  # a_i = 0.5^i of the flexibility construction r_i = mu_i + sqrt(lam_i) a_i (4.11) (not specified in the paper)
EXP8_N_UNIQ_STATES = 20  # sampled states X_t entering the stacked shift equations of the uniqueness check (4.18)
EXP8_N_ZERO_COORD = 3  # coordinates with x^i = 0 in the non-uniqueness contrast
EXP8_TAIL_N_LIST = [5, 10, 20, 40, 80]  # truncation levels of the pathwise tail study of the series (4.7)

# ---------------- exp11: Example 2 / Theorem 4.4, real-valued diagonal call options under a common rate and the real-valued Black-Scholes equation (Section 4.2, (4.97)-(4.103), (2.142)-(2.143), Prop. 2.9)
EXP11_RATE = 0.05  # common interest rate r of the market (4.97) (per year; value 0.05 from the experiment design, not given in the paper)
EXP11_LAM_C = 0.04  # lambda_i = c / i^2, i.e. first-coordinate volatility 0.2 (Section 4.2; c not specified in the paper)
EXP11_C_PAPER = 1.0  # c = 1 reproduces sum_i 1/(c i^2) = pi^2/6 of the condition (4.20) in the paper's remark
EXP11_N_PARTIAL_RUN = 1_000_000  # terms of the partial sums of (4.20) (executed)
EXP11_N_PARTIAL_PAPER = 10_000_000  # paper-scale number of terms of the partial sums (array operations only)
EXP11_N_PARTIAL_QUICK = 10_000  # quick (test) configuration
EXP11_N_PARTIAL_LIST = [10, 100, 1_000, 10_000, 100_000, 1_000_000]  # partial-sum lengths reported in the table of (4.20)
EXP11_MONEYNESS = 1.0  # K_i = moneyness * x_i with x_i = 1 for the call legs of (4.101) (at the money; not specified in the paper)
EXP11_GEO_RATE = 0.5  # geometric coefficients a_i = 0.5^i (in l^2, Section 4.2 design)
EXP11_POLY_RATE = 1.5  # polynomial coefficients a_i = i^-1.5 (in l^2 and l^1; Section 4.2 design)
EXP11_T_EVAL = 0.25  # evaluation time t < T of the pricing checks, tau = 0.75 years (not specified in the paper)
EXP11_N_MAX_RUN = 100_000  # coordinates standing in for N = infinity in the truncation study (executed)
EXP11_N_MAX_PAPER = 1_000_000  # paper-scale number of coordinates (array operations only)
EXP11_N_MAX_QUICK = 2_000  # quick (test) configuration
EXP11_N_TRUNC_LIST = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1_000, 5_000, 20_000]  # truncation levels N of the series study (4.103)
EXP11_N_MC_COORD = 100  # coordinates of the brute-force Monte Carlo valuation (design: N up to 50-200)
EXP11_MC_PATHS_RUN = 400_000  # Monte Carlo samples (antithetic pairs counted twice), executed
EXP11_MC_PATHS_PAPER = 4_000_000  # paper-scale sample size (--full: about 10 times the default MC time)
EXP11_MC_PATHS_QUICK = 40_000  # quick (test) configuration
EXP11_MC_CHUNK = 20_000  # samples per chunk (memory control)
EXP11_MC_PATHS_LIST = [1_000, 4_000, 16_000, 64_000, 256_000]  # sample sizes of the Monte Carlo convergence table
EXP11_MC_SLOPE_TOL = 0.15  # tolerance of the log-log slope of the standard error around -1/2 (numerical)
EXP11_N_PDE = 30  # coordinates N of the finite-N value V^N entering the PDE residuals (2.142) (numerical)
EXP11_T_PDE = [0.1, 0.25, 0.5, 0.75, 0.9]  # times t < T of the PDE residual checks (not specified in the paper)
EXP11_FD_STEP_SD = 0.01  # central-difference step of the PDE residual in units of x_i sqrt(lam_i tau), the width of the smooth region of a leg (numerical)
EXP11_FD_STEP_T_RATIO = 0.1  # finite-difference step in t (years) = ratio * step in sd units (numerical)
EXP11_FD_STEPS_LIST = [0.08, 0.04, 0.02, 0.01, 0.005]  # steps (sd units) of the finite-difference convergence table
EXP11_QL_TAU_DAYS = [1, 30, 91, 182, 365]  # maturities in days (Actual365Fixed) of the QuantLib check, tau = days / 365
EXP11_N_QL_COORD = 20  # legs priced with ql.AnalyticEuropeanEngine
EXP11_N_HEDGE_COORD = 20  # coordinates of the simulated market of the hedging experiment (design: about 20)
EXP11_HEDGE_STEPS = [25, 50, 100, 200, 400, 800]  # rebalancing dates n of the hedging study (T = 1)
EXP11_HEDGE_STEPS_QUICK = [25, 50, 100, 200]  # quick (test) configuration
EXP11_HEDGE_PATHS_RUN = 20_000  # hedged paths (executed)
EXP11_HEDGE_PATHS_PAPER = 200_000  # paper-scale number of hedged paths (measured --full run time of the whole experiment: about 17 min)
EXP11_HEDGE_PATHS_QUICK = 4_000  # quick (test) configuration
EXP11_HEDGE_CHUNK = 5_000  # paths per chunk (memory control)
EXP11_HEDGE_SLOPE_TOL = 0.1  # tolerance of the log-log slope of the terminal P&L standard deviation around -1/2 (design: slope in [-0.6, -0.4])
EXP11_MART_FRACTIONS = [0.25, 0.5, 0.75, 1.0]  # fractions of T at which the martingale property of e^{-rt} V(t, X_t) is tested
EXP11_N_TRUNC_HEDGE = [1, 2, 3, 5, 8, 12, 20]  # numbers of hedged coordinates N of the truncation / decay table
EXP11_STEPS_TRUNC = 200  # rebalancing dates of the truncation / decay table

# ---------------- exp6: no-arbitrage in the Hilbert-lattice order (Section 3.1, Proposition 3.1, Corollary 3.2, (3.1), (3.6), (4.83))
EXP6_N_ASSETS = 5  # dimension N of H = R^N of the portfolio family (not specified in the paper)
EXP6_VOL1 = 0.3  # volatility of the first coordinate, lam_i = vol1^2 / i^2 (not specified in the paper)
EXP6_RATE = 0.03  # constant rate r of the market with dense (all of L(H)) positions (A = rI commutes with every operator; not specified in the paper)
EXP6_N_PORTFOLIOS_PAPER = 500  # admissible portfolios, paper-scale (spec 200-500; measured: default run ~80 s, --full ~6.5 min, peak RSS 0.33 GiB)
EXP6_N_PORTFOLIOS_RUN = 240  # executed by default (half dense with constant r, half diagonal with non-constant r)
EXP6_N_PORTFOLIOS_QUICK = 24  # tiny configuration used by the tests
EXP6_N_ZERO_PORTFOLIOS = 4  # trivial portfolios phi = 0 appended to each family
EXP6_N_PATHS_PAPER = 100_000  # Monte Carlo paths per family, paper-scale
EXP6_N_PATHS_RUN = 40_000  # executed by default
EXP6_N_PATHS_QUICK = 4_000  # tiny configuration used by the tests
EXP6_N_STEPS = 50  # rebalancing dates of the discrete martingale transform on [0, T]
EXP6_N_STEPS_QUICK = 20  # tiny configuration used by the tests
EXP6_CHUNK = 10_000  # paths per chunk (memory control)
EXP6_N_STRATA = 12  # portfolios entering the conditional martingale test across the time strata
EXP6_N_ORDER_SAMPLES = 300  # random integer vectors of the order-axiom check
EXP6_MECH_ASSETS = 6  # assets N of the market with fewer noise sources than assets (not specified in the paper)
EXP6_MECH_NOISE = 3  # noise sources M < N, so that range B(x) is a proper subspace of H (not specified in the paper)
EXP6_MECH_EPS = 0.3  # size eps of the drift perturbation F(x) = eps diag(w) x (not specified in the paper)
EXP6_MECH_PATHS_PAPER = 20_000  # paths of the mechanism study, paper-scale
EXP6_MECH_PATHS_RUN = 5_000  # executed by default
EXP6_MECH_PATHS_QUICK = 1_000  # tiny configuration used by the tests
EXP6_MECH_STEPS = 100  # Euler steps of the mechanism study
EXP6_MECH_STEPS_QUICK = 40  # tiny configuration used by the tests
EXP6_MECH_STEPS_LIST = [25, 50, 100, 200]  # Euler step counts of the drift convergence table
EXP6_RANGE_N_MAX = 100_000  # truncation level standing in for infinitely many coordinates in the range study (not specified in the paper)
EXP6_RANGE_EXPONENT = 1.0  # c_i = i^-1 (in l^2, F in H) and s_i = 1/i (compact volatility), so sum (c_i/s_i)^2 diverges (Section 3.1 discussion)
EXP6_RANGE_N_LIST = [1, 10, 100, 1_000, 10_000, 100_000]  # truncation levels n of the range study
EXP6_RANGE_BOUNDS = [2.0, 5.0, 10.0, 20.0, 50.0, 100.0]  # norm bounds C of the bounded-shift residual study
