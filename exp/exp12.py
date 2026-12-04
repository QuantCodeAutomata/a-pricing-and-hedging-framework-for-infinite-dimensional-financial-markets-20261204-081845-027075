"""Experiment 12 (Example 3, Section 4.2): arithmetic basket call, conditional Black-Scholes representation
(4.105)-(4.111), L1 convergence of A_N (4.110) and the Black-Scholes PDE (2.143)/(4.100)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm
import matplotlib.pyplot as plt

from src import config as cfg
from src.basket_option import (basket_discounted_conditional, basket_discounted_payoff, conditional_gamma,
                               conditional_gamma_s1_greeks, conditional_gamma_second, conditional_gamma_slope,
                               discounted_value_path, kde_price, l1_convergence, monte_carlo, partial_sums,
                               pde_residual_samples, quantlib_forward_call, sobol_qmc, tensor_gauss_hermite)
from src.common import make_rng, mean_se, metric_row, run_cli, save_figure, save_metrics, save_table

EXP = "exp12"
OFFSET = 12


def _market(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """a_i = 2^-i, x_i = 1, lam_i = c / i^2 for i = 1..n (Example 3)."""
    i = np.arange(1, n + 1, dtype=float)
    return 2.0**-i, np.ones(n), cfg.EXP12_LAM_C / i**2


def _estimators(n: int, rng: np.random.Generator, n_paths: int, log2_pts: int, nodes: list[int]) -> tuple[list[dict], list[dict]]:
    """Check (1)/(2): direct N-dim and conditional (N-1)-dim integrals by MC, Sobol QMC and tensor Gauss-Hermite."""
    r, tau, k = cfg.EXP12_RATE, cfg.EXP12_TAU, cfg.EXP12_STRIKE
    a, x, lam = _market(n)
    f_dir = lambda z: basket_discounted_payoff(z, a, x, lam, r, tau, k)
    f_con = lambda z: basket_discounted_conditional(z, a, x, lam, r, tau, k)
    rows, quad = [], []
    for m in nodes:
        quad.append({"nodes_per_dim": m, "direct_N_dim": tensor_gauss_hermite(f_dir, n, m),
                     "conditional_Nminus1_dim": tensor_gauss_hermite(f_con, n - 1, m)})
    est = {"mc_direct": monte_carlo(f_dir, n, n_paths, rng, cfg.EXP12_CHUNK),
           "mc_conditional": monte_carlo(f_con, n - 1, n_paths, rng, cfg.EXP12_CHUNK)}
    seed = cfg.SEED + OFFSET
    qd = sobol_qmc(f_dir, n, log2_pts, cfg.EXP12_QMC_REPS, seed)
    qc = sobol_qmc(f_con, n - 1, log2_pts, cfg.EXP12_QMC_REPS, seed)
    ref = quad[-1]["conditional_Nminus1_dim"]
    last_gap_dir = abs(quad[-1]["direct_N_dim"] - quad[-2]["direct_N_dim"])
    rows.append(metric_row(EXP, f"gauss_hermite_conditional_converged_N{n}", quad[-2]["conditional_Nminus1_dim"], 1e-8, ref,
                           "smooth (N-1)-dim integrand: last two node counts agree (4.107)"))
    rows.append(metric_row(EXP, f"gauss_hermite_direct_vs_conditional_N{n}", quad[-1]["direct_N_dim"], max(last_gap_dir, 1e-9), ref,
                           "direct N-dim integrand has a kink; tolerance = last successive Gauss-Hermite difference"))
    qmc_dims = {"qmc_direct": n, "qmc_conditional": n - 1}
    for name, (m, se) in {"mc_direct": est["mc_direct"][:2], "mc_conditional": est["mc_conditional"][:2],
                          "qmc_direct": qd, "qmc_conditional": qc}.items():
        # A scrambled Sobol sequence of 2**log2_pts points keeps u >= 2**-(log2_pts+1), so the normal transform cuts the
        # Gaussian tails beyond z_max; the induced bias (at most dim * 2 * Phi(-z_max) * |ref|) is added to the band.
        bias = 0.0
        if name in qmc_dims:
            bias = qmc_dims[name] * 2.0 * norm.sf(norm.ppf(1.0 - 2.0 ** -(log2_pts + 1))) * abs(ref)
        rows.append(metric_row(EXP, f"{name}_vs_gauss_hermite_N{n}", m, cfg.MC_Z * se + bias + 1e-12, ref,
                               f"tolerance MC_Z*se + tail-truncation bias = {cfg.MC_Z * se:.2e} + {bias:.2e}"))
    var_d, var_c = est["mc_direct"][2], est["mc_conditional"][2]
    rows.append(metric_row(EXP, f"conditioning_variance_ratio_N{n}", var_c / var_d, 0.5, 0.5,
                           f"Var(conditional)/Var(direct) = {var_c / var_d:.4f} must lie in [0,1] (Rao-Blackwell); "
                           f"variance reduction factor {var_d / var_c:.1f}"))
    rows[-1]["note"] += f"; QMC se direct {qd[1]:.1e}, conditional {qc[1]:.1e}"
    return rows, quad


def _gamma_checks() -> tuple[list[dict], pd.DataFrame]:
    """Check (3): continuity at a = K, 0 <= Gamma' <= 1, Lipschitz constant 1, derivative formulas."""
    r, tau, k, lam1 = cfg.EXP12_RATE, cfg.EXP12_TAU, cfg.EXP12_STRIKE, cfg.EXP12_LAM_C
    s1 = 0.5
    grid = np.linspace(0.0, 2.0 * k, 4001)
    grid = grid[np.abs(grid - k) > 1e-12]
    slope = conditional_gamma_slope(grid, s1, k, r, lam1, tau)
    h = 1e-6
    fd = (conditional_gamma(grid + h, s1, k, r, lam1, tau) - conditional_gamma(grid - h, s1, k, r, lam1, tau)) / (2 * h)
    fd2 = (conditional_gamma(grid + 1e-4, s1, k, r, lam1, tau) - 2 * conditional_gamma(grid, s1, k, r, lam1, tau)
           + conditional_gamma(grid - 1e-4, s1, k, r, lam1, tau)) / 1e-8
    away = np.abs(grid - k) > 1e-3
    rng = make_rng(offset=OFFSET)
    p, q = rng.uniform(0.0, 2.0 * k, 20000), rng.uniform(0.0, 2.0 * k, 20000)
    lip = np.abs(conditional_gamma(p, s1, k, r, lam1, tau) - conditional_gamma(q, s1, k, r, lam1, tau)) / np.abs(p - q)
    eps = 1e-12
    jump = max(abs(float(conditional_gamma(np.array(k - eps), s1, k, r, lam1, tau) - conditional_gamma(np.array(k), s1, k, r, lam1, tau))),
               abs(float(conditional_gamma(np.array(k + eps), s1, k, r, lam1, tau) - conditional_gamma(np.array(k), s1, k, r, lam1, tau))))
    rows = [
        metric_row(EXP, "gamma_continuity_at_K", jump, 1e-9, 0.0, "|Gamma(K -/+ eps) - Gamma(K)| for eps = 1e-12 (4.108); the jump equals eps Gamma'(K) -> 0"),
        metric_row(EXP, "gamma_slope_in_unit_interval", float(max(0.0, -slope.min(), slope.max() - 1.0)), 0.0, 0.0,
                   f"Gamma' = Phi(d2) in [{slope.min():.4f}, {slope.max():.4f}] on a grid in [0, 2K]; value = excess outside [0, 1], 0 = satisfied"),
        metric_row(EXP, "gamma_lipschitz_constant", float(lip.max()), 1e-9, 1.0, "sup |Gamma(p)-Gamma(q)|/|p-q| over random pairs is <= 1, attained for a >= K"),
        metric_row(EXP, "gamma_slope_formula_vs_finite_difference", float(np.max(np.abs(slope - fd))), 1e-6, 0.0, "Phi(d2) against central differences of Gamma"),
        metric_row(EXP, "gamma_second_derivative_formula_vs_finite_difference",
                   float(np.max(np.abs(conditional_gamma_second(grid, s1, k, r, lam1, tau)[away] - fd2[away]))), 2e-5, 0.0,
                   "phi(d2)/((K-a) sqrt(lam1 tau)) against second differences (|a-K| > 1e-3)"),
    ]
    table = pd.DataFrame({"a": grid[::100], "gamma": conditional_gamma(grid, s1, k, r, lam1, tau)[::100],
                          "gamma_slope": slope[::100]})
    return rows, table


def _l1_checks(rng: np.random.Generator, n_paths: int) -> tuple[list[dict], pd.DataFrame, pd.DataFrame]:
    """Check (4): L1 convergence of A_N and Gamma(A_N) for a_i = 2^-i and for the slower sequence a_i = i^-2."""
    r, tau, k = cfg.EXP12_RATE, cfg.EXP12_TAU, cfg.EXP12_STRIKE
    a, x, lam = _market(cfg.EXP12_N_MAX)
    n_list = [n for n in cfg.EXP12_N_LIST if n <= cfg.EXP12_N_MAX]
    geo = pd.DataFrame(l1_convergence(a, x, lam, r, tau, k, n_list, n_paths, rng, cfg.EXP12_CHUNK))
    geo["bound_V"] = [np.sum(a[n:] * x[n:]) - np.sum(a[cfg.EXP12_N_MAX:] * x[cfg.EXP12_N_MAX:]) for n in geo["N"]]
    slope_geo = np.polyfit(geo["N"][:-1], np.log(geo["exact_l1_A"][:-1]), 1)[0]
    mc_slope_geo = np.polyfit(geo["N"][:-1], np.log(geo["mc_l1_A"][:-1]), 1)[0]
    zscore = np.abs(geo["dv_mean"]) - geo["bound_V"] - cfg.MC_Z * geo["dv_se"]
    rel = np.abs(geo["mc_l1_A"] - geo["exact_l1_A"]) / geo["exact_l1_A"]
    rows = [
        metric_row(EXP, "l1_tail_A_matches_exact_tail", float(rel.max()), 5e-2 if n_paths < 500_000 else 5e-3, 0.0,
                   "max relative gap between sampled E|A_N - A_inf| and e^{r tau} sum_{i>N} a_i x_i (4.110); a_i = 2^-i"),
        metric_row(EXP, "l1_tail_A_rate_geometric", mc_slope_geo, 0.02, float(np.log(0.5)),
                   f"slope of log E|A_N-A_inf| in N, observed {mc_slope_geo:.4f}, exact {slope_geo:.4f}; tail halves per coordinate"),
        metric_row(EXP, "l1_gamma_bounded_by_A", float(max(0.0, (geo["mc_l1_gamma"] - geo["mc_l1_A"]).max())), 0.0, 0.0,
                   "E|Gamma(A_N)-Gamma(A_inf)| <= E|A_N-A_inf| since 0 <= Gamma' <= 1 (excess over the bound, 0 = satisfied)"),
        metric_row(EXP, "price_truncation_error_bounded_by_tail", float(max(0.0, zscore.max())), 0.0, 0.0,
                   "|V_N - V_inf| <= sum_{i>N} a_i x_i + MC_Z se (coupled samples; excess over the bound, 0 = satisfied)"),
    ]
    a2 = np.arange(1, cfg.EXP12_POLY_N_MAX + 1, dtype=float) ** -cfg.EXP12_POLY_EXPONENT
    x2, lam2 = np.ones_like(a2), cfg.EXP12_LAM_C / np.arange(1, cfg.EXP12_POLY_N_MAX + 1, dtype=float) ** 2
    n_poly = [n for n in cfg.EXP12_POLY_N_LIST if n < cfg.EXP12_POLY_N_MAX]
    poly = pd.DataFrame(l1_convergence(a2, x2, lam2, r, tau, k, n_poly, min(n_paths, cfg.EXP12_POLY_PATHS), rng, 1000))
    slope_poly = np.polyfit(np.log(poly["N"]), np.log(poly["exact_l1_A"]), 1)[0]
    mc_slope_poly = np.polyfit(np.log(poly["N"]), np.log(poly["mc_l1_A"]), 1)[0]
    rows.append(metric_row(EXP, "l1_tail_A_rate_polynomial", mc_slope_poly, 0.08, -1.0,
                           f"a_i = i^-2: slope of log E|A_N-A_inf| in log N, observed {mc_slope_poly:.3f}, exact {slope_poly:.3f}"))
    rows.append(metric_row(EXP, "l1_gamma_bounded_by_A_polynomial", float(max(0.0, (poly["mc_l1_gamma"] - poly["mc_l1_A"]).max())), 0.0, 0.0,
                           "same Lipschitz bound for a_i = i^-2 (excess over the bound, 0 = satisfied)"))
    return rows, geo, poly


def _semi_closed(rng: np.random.Generator, n_paths: int, n_kde: int, log2_pts: int) -> tuple[list[dict], pd.DataFrame]:
    """Check (5): V by (4.111) with Monte Carlo over A_inf and with a kernel density estimate, against brute force."""
    r, tau, k = cfg.EXP12_RATE, cfg.EXP12_TAU, cfg.EXP12_STRIKE
    n = cfg.EXP12_N_MAX
    a, x, lam = _market(n)
    disc, s1 = np.exp(-r * tau), a[0] * x[0]
    brute = monte_carlo(lambda z: basket_discounted_payoff(z, a, x, lam, r, tau, k), n, n_paths, rng, cfg.EXP12_CHUNK)
    qmc_cond = sobol_qmc(lambda z: basket_discounted_conditional(z, a, x, lam, r, tau, k), n - 1, log2_pts,
                         cfg.EXP12_QMC_REPS, cfg.SEED + OFFSET)
    samples = partial_sums(rng.standard_normal((n_kde, n - 1)), a, x, lam, r, tau)[:, -1]
    g = disc * conditional_gamma(samples, s1, k, r, lam[0], tau)
    g_mean, g_se = mean_se(g)
    kde = kde_price(samples, s1, k, r, lam[0], tau)
    tol_b = cfg.MC_Z * np.hypot(brute[1], g_se)
    rows = [
        metric_row(EXP, "semi_closed_mc_over_A_vs_brute_force", g_mean, cfg.MC_Z * np.hypot(brute[1], g_se), brute[0],
                   f"e^(-r tau) mean Gamma(A_inf) ({n_kde} samples) vs basket MC with N = {n}"),
        metric_row(EXP, "semi_closed_qmc_conditional_vs_brute_force", qmc_cond[0], cfg.MC_Z * np.hypot(brute[1], qmc_cond[1]), brute[0],
                   "conditional Sobol QMC (N = 40) vs brute-force basket MC"),
        metric_row(EXP, "semi_closed_kde_quadrature_vs_brute_force", kde["price"], tol_b + abs(kde["bias"]), brute[0],
                   f"quad of Gamma against Gaussian KDE (bandwidth {kde['bandwidth']:.2e}); tolerance = MC_Z*se + smoothing bias {kde['bias']:.2e}"),
        metric_row(EXP, "semi_closed_kde_bias_matches_h2_formula", kde["price"] - g_mean, 0.05 * abs(kde["bias"]), kde["bias"],
                   "KDE minus sample mean of Gamma equals exp(-r tau) h^2/2 mean Gamma'' up to O(h^4)"),
        metric_row(EXP, "semi_closed_kde_density_mass", kde["mass"], 1e-9, 1.0, "integral of the kernel density estimate over the quadrature range"),
    ]
    table = pd.DataFrame([{"method": "brute_force_basket_mc", "value": brute[0], "std_error": brute[1]},
                          {"method": "conditional_qmc", "value": qmc_cond[0], "std_error": qmc_cond[1]},
                          {"method": "mc_gamma_over_A_inf", "value": g_mean, "std_error": g_se},
                          {"method": "kde_quadrature", "value": kde["price"], "std_error": kde["quad_err"]},
                          {"method": "kde_smoothing_bias_estimate", "value": kde["bias"], "std_error": 0.0}])
    return rows, table


def _pde_checks(rng: np.random.Generator, n_paths: int) -> tuple[list[dict], pd.DataFrame]:
    """Check (6): residual of d_t V + r sum x_i d_i V + 1/2 sum lam_i x_i^2 d_ii V - r V at two points (t, x)."""
    r, k = cfg.EXP12_RATE, cfg.EXP12_STRIKE
    n = cfg.EXP12_PDE_N
    a, _, lam = _market(n)
    i = np.arange(1, n + 1, dtype=float)
    points = {"x=1,tau=1": (np.ones(n), 1.0), "x=1+0.5/i,tau=0.5": (1.0 + 0.5 / i, 0.5)}
    rows, table = [], []
    for label, (x, tau) in points.items():
        z = rng.standard_normal((n_paths, n - 1))
        d = pde_residual_samples(z, x, a, lam, r, tau, k, cfg.EXP12_PDE_REL_STEP)
        for key, v in d.items():
            m, se = mean_se(v)
            table.append({"point": label, "term": key, "mean": m, "std_error": se})
        m, se = mean_se(d["residual"])
        scale = float(np.abs(d["dt"]).mean())
        rows.append(metric_row(EXP, f"pde_residual_{label}", m, cfg.MC_Z * se, 0.0,
                               f"central differences with common z; mean |d_t V| = {scale:.3f}, MC_Z*se = {cfg.MC_Z * se:.1e}"))
        s1 = a[0] * x[0]
        h = cfg.EXP12_PDE_REL_STEP * x[0]
        xp, xm = x.copy(), x.copy()
        xp[0] += h
        xm[0] -= h
        base = discounted_value_path(z, x, a, lam, r, tau, k)
        fd1 = (discounted_value_path(z, xp, a, lam, r, tau, k) - discounted_value_path(z, xm, a, lam, r, tau, k)) / (2 * h)
        fd2 = (discounted_value_path(z, xp, a, lam, r, tau, k) - 2 * base + discounted_value_path(z, xm, a, lam, r, tau, k)) / h**2
        a_n = np.exp((r - 0.5 * lam[1:]) * tau + np.sqrt(lam[1:] * tau) * z) @ (a[1:] * x[1:])
        delta, gamma = conditional_gamma_s1_greeks(a_n, s1, k, r, lam[0], tau)
        err1 = np.abs(fd1 - np.exp(-r * tau) * a[0] * delta).max()
        err2 = np.abs(fd2 - np.exp(-r * tau) * a[0] ** 2 * gamma).max()
        rows.append(metric_row(EXP, f"x1_delta_analytic_vs_finite_difference_{label}", err1, 1e-5, 0.0,
                               "central-difference error O(h^2), h = 2e-3 x_1; max over samples |central difference - e^(-r tau) a_1 e^(r tau) Phi(d1)| of the x_1-derivative"))
        rows.append(metric_row(EXP, f"x1_gamma_analytic_vs_finite_difference_{label}", err2, 1e-4, 0.0,
                               "max over samples |second difference - e^(-r tau) a_1^2 e^(r tau) phi(d1)/(s1 sqrt(lam1 tau))|"))
    return rows, pd.DataFrame(table)


def _quantlib_checks() -> tuple[list[dict], pd.DataFrame]:
    """Check (7): Gamma(a) e^(-r tau) equals the QuantLib analytic European call price for a < K."""
    r, k, lam1 = cfg.EXP12_RATE, cfg.EXP12_STRIKE, cfg.EXP12_LAM_C
    s1 = 0.5
    table = []
    for days in cfg.EXP12_QL_TAU_DAYS:
        for a_val in cfg.EXP12_QL_A_VALUES:
            tau = days / 365.0
            ql_price = quantlib_forward_call(a_val, s1, k, r, lam1, days)
            ours = float(np.exp(-r * tau) * conditional_gamma(np.array(a_val), s1, k, r, lam1, tau))
            table.append({"days": days, "a": a_val, "quantlib": ql_price, "gamma_discounted": ours, "abs_diff": abs(ql_price - ours)})
    df = pd.DataFrame(table)
    return [metric_row(EXP, "quantlib_vs_gamma_conditional_call", float(df["abs_diff"].max()), 1e-10, 0.0,
                       f"max abs difference over {len(df)} (tau, a) pairs; QuantLib Actual365Fixed, tau = days/365")], df


def _figures(geo: pd.DataFrame, poly: pd.DataFrame, quad: pd.DataFrame, gamma_tab: pd.DataFrame) -> None:
    """Static figures of the convergence studies."""
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].semilogy(geo["N"], geo["exact_l1_A"], "o-", label=r"exact $e^{r\tau}\sum_{i>N}a_ix_i$")
    ax[0].semilogy(geo["N"], geo["mc_l1_A"], "x--", label=r"Monte Carlo $E|A_N-A_\infty|$")
    ax[0].semilogy(geo["N"], geo["mc_l1_gamma"], "s:", label=r"$E|\Gamma(A_N)-\Gamma(A_\infty)|$")
    ax[0].set_xlabel("truncation level N"); ax[0].set_ylabel("L1 error"); ax[0].set_title(r"$a_i=2^{-i}$"); ax[0].legend()
    ax[1].loglog(poly["N"], poly["exact_l1_A"], "o-", label="exact tail")
    ax[1].loglog(poly["N"], poly["mc_l1_A"], "x--", label=r"Monte Carlo $E|A_N-A_\infty|$")
    ax[1].loglog(poly["N"], poly["mc_l1_gamma"], "s:", label=r"$E|\Gamma(A_N)-\Gamma(A_\infty)|$")
    ax[1].set_xlabel("truncation level N"); ax[1].set_ylabel("L1 error"); ax[1].set_title(r"$a_i=i^{-2}$"); ax[1].legend()
    save_figure(fig, "exp12_l1_convergence")
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ref = quad["conditional_Nminus1_dim"].iloc[-1]
    ax.semilogy(quad["nodes_per_dim"][:-1], np.abs(quad["direct_N_dim"][:-1] - ref), "o-", label="direct N-dim (kink)")
    ax.semilogy(quad["nodes_per_dim"][:-1], np.abs(quad["conditional_Nminus1_dim"][:-1] - ref) + 1e-17, "s-", label="conditional (N-1)-dim")
    ax.set_xlabel("Gauss-Hermite nodes per dimension"); ax.set_ylabel("absolute error"); ax.set_title("Tensor quadrature of (4.105) vs (4.107)")
    ax.legend()
    save_figure(fig, "exp12_quadrature")
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot(gamma_tab["a"], gamma_tab["gamma"], "o-", label=r"$\Gamma(a)$")
    ax.plot(gamma_tab["a"], gamma_tab["gamma_slope"], "s-", label=r"$\Gamma'(a)=\Phi(d_2)$")
    ax.set_xlabel("a"); ax.set_ylabel("value"); ax.set_title(r"Conditional function $\Gamma$ (4.108)"); ax.legend()
    save_figure(fig, "exp12_gamma")


def run(full: bool = False, quick: bool = False) -> pd.DataFrame:
    """Run all checks of experiment 12 and return the metric table."""
    n_paths = cfg.EXP12_N_PATHS_QUICK if quick else (cfg.EXP12_N_PATHS_PAPER if full else cfg.EXP12_N_PATHS_RUN)
    log2_pts = cfg.EXP12_QMC_LOG2_QUICK if quick else (cfg.EXP12_QMC_LOG2_PAPER if full else cfg.EXP12_QMC_LOG2_RUN)
    nodes = cfg.EXP12_GH_NODES_QUICK if quick else (cfg.EXP12_GH_NODES_PAPER if full else cfg.EXP12_GH_NODES_RUN)
    n_kde = cfg.EXP12_KDE_SAMPLES_QUICK if quick else (cfg.EXP12_KDE_SAMPLES_PAPER if full else cfg.EXP12_KDE_SAMPLES_RUN)
    n_pde = cfg.EXP12_PDE_PATHS_QUICK if quick else (cfg.EXP12_PDE_PATHS_PAPER if full else cfg.EXP12_PDE_PATHS_RUN)
    rng = make_rng(offset=OFFSET)
    rows, quad = _estimators(cfg.EXP12_N_SMALL, rng, n_paths, log2_pts, nodes)
    rows_big, _ = _estimators(cfg.EXP12_N_SMALL + 1, rng, n_paths, log2_pts, nodes[:2])
    rows += [row for row in rows_big if row["check"].startswith(("mc_", "qmc_", "conditioning"))]
    rows_g, gamma_tab = _gamma_checks()
    rows_l1, geo, poly = _l1_checks(rng, n_paths)
    rows_sc, sc_tab = _semi_closed(rng, n_paths, n_kde, log2_pts)
    rows_pde, pde_tab = _pde_checks(rng, n_pde)
    rows_ql, ql_tab = _quantlib_checks()
    quad_df = pd.DataFrame(quad)
    for df, name in [(quad_df, "quadrature"), (geo, "l1_geometric"), (poly, "l1_polynomial"), (sc_tab, "semi_closed"),
                     (pde_tab, "pde_residual"), (ql_tab, "quantlib"), (gamma_tab, "gamma_grid")]:
        save_table(df, f"exp12_{name}")
    _figures(geo, poly, quad_df, gamma_tab)
    return save_metrics(rows + rows_g + rows_l1 + rows_sc + rows_pde + rows_ql, EXP)


if __name__ == "__main__":
    run_cli(lambda full: run(full), "Experiment 12: arithmetic basket options and semi-closed form (Example 3)")
