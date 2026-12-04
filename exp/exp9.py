"""Experiment 9 (Section 4.1, Proposition 4.2, Theorem 4.3): Kolmogorov equation for diagonal geometric Brownian
motion on l^2 under weakened payoff smoothness, via the finite-N Gaussian representation (4.51)-(4.76)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm

from data.generate_synthetic import diagonal_market, strikes
from src import config as cfg
from src.common import make_rng, metric_row, run_cli, save_figure, save_metrics, save_table
from src.kolmogorov_gauss import (call_closed_form, gh_expect, integrand_dt, integrand_dx_ax, integrand_dxx,
                                  integrand_dxx_ibp, integrand_ibp_lhs, integrand_ibp_rhs, integrand_u,
                                  kolmogorov_residual_integrand, kolmogorov_rhs, mc_expect, qmc_expect, reference_1d)

EXP = "exp9"
OFFSET = 9
KINDS = ("tanh", "call")


def _zscore(est: np.ndarray, se: np.ndarray, ref: np.ndarray) -> float:
    """Largest standardised deviation max |est - ref| / se of an estimator from a reference."""
    return float(np.max(np.abs(est - ref) / np.maximum(se, 1e-300)))


def _tensor_market(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """x, r, lam, K of the N-coordinate market used by the N-dimensional quadrature checks."""
    m = diagonal_market(n, x_power=cfg.EXP9_X_POWER)
    return m["x0"], m["r"], m["lam"], strikes(m["x0"], cfg.EXP9_MONEYNESS)


def _gh_bundle(kind: str, t: float, x, r, lam, k, n_nodes: int) -> dict[str, np.ndarray]:
    """Tensor Gauss-Hermite values of all integrals of the proof of Theorem 4.3 at ``n_nodes`` nodes per dimension."""
    n = len(x)
    args = (kind, t, x, r, lam, k)
    return {"u": gh_expect(lambda z: integrand_u(*args, z), n, n_nodes),
            "dt": gh_expect(lambda z: integrand_dt(*args, z), n, n_nodes),
            "dx": gh_expect(lambda z: integrand_dx_ax(*args, z), n, n_nodes),
            "dxx": gh_expect(lambda z: integrand_dxx(*args, z), n, n_nodes),
            "dxx_ibp": gh_expect(lambda z: integrand_dxx_ibp(*args, z), n, n_nodes),
            "ibp_lhs": gh_expect(lambda z: integrand_ibp_lhs(*args, z), n, n_nodes),
            "ibp_rhs": gh_expect(lambda z: integrand_ibp_rhs(*args, z), n, n_nodes),
            "res": gh_expect(lambda z: kolmogorov_residual_integrand(*args, z), n, n_nodes)}


def _fd_checks(kind: str, t: float, x, r, lam, k, n_nodes: int, gh: dict[str, np.ndarray]) -> dict[str, float]:
    """Central finite differences of u^N (same quadrature nodes) in t and along A_N x, and of the one-dimensional
    reference u_i in x_i, against the analytic integrands (4.63), (4.67), (4.68)."""
    n = len(x)
    h = cfg.EXP9_FD_STEP
    u_at = lambda tt, xx: gh_expect(lambda z: integrand_u(kind, tt, xx, r, lam, k, z), n, n_nodes)
    fd_t = (u_at(t + h, x) - u_at(t - h, x)) / (2.0 * h)
    ax = r * x
    hx = cfg.EXP9_FD_REL_STEP_X
    fd_x = (u_at(t, x + hx * ax) - u_at(t, x - hx * ax)) / (2.0 * hx)
    fd_xx = np.empty(n)
    for i in range(n):
        xp, xm = x.copy(), x.copy()
        xp[i] *= 1.0 + hx
        xm[i] *= 1.0 - hx
        up = reference_1d(kind, t, xp, r, lam, k)["u"][i]
        um = reference_1d(kind, t, xm, r, lam, k)["u"][i]
        u0 = reference_1d(kind, t, x, r, lam, k)["u"][i]
        fd_xx[i] = (up - 2.0 * u0 + um) / (hx * x[i]) ** 2
    return {"dt": float(np.max(np.abs(gh["dt"] - fd_t))), "dx": float(np.max(np.abs(gh["dx"] - fd_x))),
            "dxx_ref": float(np.max(np.abs(np.diag(gh["dxx"]) - fd_xx))) if kind == "tanh" else np.nan,
            "fd_xx": fd_xx}


def _tensor_checks(kind: str, n_nodes_list: list[int], n_mc: int, log2_pts: int,
                   rng: np.random.Generator) -> tuple[list[dict], pd.DataFrame]:
    """Checks (1)-(4) and (7) of the experiment for one payoff: N-dimensional quadratures, finite differences,
    integration by parts (4.65) and the finite-N Kolmogorov equation (4.61)/(4.69)."""
    n, t = cfg.EXP9_N_TENSOR, cfg.EXP9_T_EVAL
    x, r, lam, k = _tensor_market(n)
    args = (kind, t, x, r, lam, k)
    ref = reference_1d(kind, t, x, r, lam, k)
    cf = call_closed_form(t, x, r, lam, k) if kind == "call" else None
    bundles = {m: _gh_bundle(kind, t, x, r, lam, k, m) for m in n_nodes_list}
    last, prev = bundles[n_nodes_list[-1]], bundles[n_nodes_list[-2]]
    gap = {key: float(np.max(np.abs(last[key] - prev[key]))) for key in ("u", "dt")}
    smooth = kind == "tanh"
    tol_u = 1e-10 if smooth else 2.0 * gap["u"]
    tol_dt = 1e-10 if smooth else 2.0 * gap["dt"]
    table = pd.DataFrame([{"payoff": kind, "nodes_per_dim": m, "err_u_vs_reference": float(np.max(np.abs(b["u"] - ref["u"]))),
                           "err_dt_vs_reference": float(np.max(np.abs(b["dt"] - ref["dt"])))} for m, b in bundles.items()])
    note_q = "" if smooth else "; kink: tolerance = 2 x last successive Gauss-Hermite difference"
    rows = [
        metric_row(EXP, f"{kind}_u_gauss_hermite_vs_1d_reference", table["err_u_vs_reference"].iloc[-1], tol_u, 0.0,
                   f"u^N (4.59) by tensor GH on R^{n} vs one-dimensional quadrature{note_q}"),
        metric_row(EXP, f"{kind}_dt_gauss_hermite_vs_1d_reference", table["err_dt_vs_reference"].iloc[-1], tol_dt, 0.0,
                   f"d_t u^N by integrand (4.63) vs one-dimensional reference{note_q}"),
    ]
    qmc_u = qmc_expect(lambda z: integrand_u(*args, z), n, log2_pts, cfg.EXP9_QMC_REPS, cfg.SEED + OFFSET)
    mc_u = mc_expect(lambda z: integrand_u(*args, z), n, n_mc, rng)
    rows.append(metric_row(EXP, f"{kind}_u_sobol_qmc_vs_reference", _zscore(*qmc_u, ref["u"]), cfg.MC_Z, 0.0, "max z-score over components, MC_Z band"))
    rows.append(metric_row(EXP, f"{kind}_u_monte_carlo_vs_reference", _zscore(*mc_u, ref["u"]), cfg.MC_Z, 0.0, "max z-score over components (antithetic iid MC)"))
    fd = _fd_checks(kind, t, x, r, lam, k, n_nodes_list[-1], last)
    rows.append(metric_row(EXP, f"{kind}_dt_integrand_4_63_vs_finite_difference_in_t", fd["dt"], 1e-7, 0.0, "central difference in t of u^N with the same nodes"))
    rows.append(metric_row(EXP, f"{kind}_dx_ax_integrand_4_67_vs_finite_difference_in_x", fd["dx"], 1e-6, 0.0, "central difference of u^N along A_N x"))
    off = np.abs(last["dxx"] - np.diag(np.diag(last["dxx"]))).max()
    rows.append(metric_row(EXP, f"{kind}_dxx_off_diagonal_vanishes", float(off), 1e-12, 0.0, "((d_xx u^N e_i) e_i) has only the i-th coordinate (diagonal G)"))
    if smooth:
        rows.append(metric_row(EXP, "tanh_dxx_integrand_4_68_vs_finite_difference_in_x", fd["dxx_ref"], 1e-5, 0.0, "second difference of u_i in x_i"))
        rows.append(metric_row(EXP, "tanh_integration_by_parts_4_65", float(np.max(np.abs(last["ibp_lhs"] - last["ibp_rhs"]))), 1e-9, 0.0,
                               "max |LHS - RHS| of (4.65) over i, coordinates (tensor GH)"))
        rows.append(metric_row(EXP, "tanh_dxx_from_G2_equals_from_integration_by_parts",
                               float(np.max(np.abs(last["dxx"] - last["dxx_ibp"]))), 1e-8, 0.0, "(4.68) vs solving (4.65) for the G'' term"))
        res = last["res"]
        rows.append(metric_row(EXP, "tanh_kolmogorov_N_residual_4_61_gauss_hermite", float(np.max(np.abs(res))), 1e-9, 0.0,
                               "max_j |d_t u^N - d_x u^N(A_N x) - 1/2 sum lam_i x_i^2 (d_xx u^N e_i) e_i|_j"))
        qres = qmc_expect(lambda z: kolmogorov_residual_integrand(*args, z), n, log2_pts, cfg.EXP9_QMC_REPS, cfg.SEED + OFFSET + 1)
        rows.append(metric_row(EXP, "tanh_kolmogorov_N_residual_4_61_sobol_qmc", _zscore(qres[0], qres[1], np.zeros(n)), cfg.MC_Z, 0.0,
                               "residual integrand (4.63)-(4.67)-(4.68) averaged by QMC: max z-score"))
    else:
        diag = np.diag(last["ibp_lhs"])
        ibp_l = qmc_expect(lambda z: np.einsum("sii->si", integrand_ibp_lhs(*args, z)), n, log2_pts, cfg.EXP9_QMC_REPS, cfg.SEED + OFFSET + 2)
        rhs = lam * t * (cf["x2_dxx"] + cf["x_dx"])
        rows.append(metric_row(EXP, "call_integration_by_parts_4_65_with_bs_gamma", _zscore(*ibp_l, rhs), cfg.MC_Z, 0.0,
                               "LHS of (4.65) by QMC vs lam_i t (x_i^2 d_xx u_i + x_i d_x u_i) with the closed-form Black-Scholes gamma (Dirac mass of G'')"))
        dxx_q = qmc_expect(lambda z: np.einsum("sii->si", integrand_dxx_ibp(*args, z)) * x**2, n, log2_pts, cfg.EXP9_QMC_REPS, cfg.SEED + OFFSET + 3)
        rows.append(metric_row(EXP, "call_second_derivative_by_parts_vs_closed_form_gamma", _zscore(*dxx_q, cf["x2_dxx"]), cfg.MC_Z, 0.0,
                               "x_i^2 (d_xx u^N e_i)e_i from (4.65) by QMC vs e^{r t} x_i^2 phi(d1)/(x_i sqrt(lam_i t)) (4.91)"))
        rows.append(metric_row(EXP, "call_closed_form_gamma_vs_finite_difference_in_x", float(np.max(np.abs(cf["x2_dxx"] / x**2 - fd["fd_xx"]) / (cf["x2_dxx"] / x**2))), 1e-4, 0.0,
                               "relative gap of the closed-form second derivative to a second difference of the one-dimensional reference u_i (h/sigma_i)^2/12 truncation error"))
        rows.append(metric_row(EXP, "call_u_closed_form_vs_reference", float(np.max(np.abs(cf["u"] - ref["u"]))), 1e-12, 0.0, "e^{r_i t} V_i (4.89) vs one-dimensional quadrature"))
        pair = qmc_expect(lambda z: integrand_dt(*args, z) - integrand_dx_ax(*args, z), n, log2_pts, cfg.EXP9_QMC_REPS, cfg.SEED + OFFSET + 4)
        gamma_term = 0.5 * lam * cf["x2_dxx"]
        rows.append(metric_row(EXP, "call_kolmogorov_N_residual_with_dirac_second_derivative", _zscore(pair[0] - gamma_term, pair[1], np.zeros(n)), cfg.MC_Z, 0.0,
                               "d_t u^N (4.63) - d_x u^N(A_N x) (4.67) - 1/2 lam_i x_i^2 d_xx (closed-form gamma), QMC z-score"))
        naive = np.abs(pair[0]).max()
        table["naive_second_derivative_residual"] = float(naive)
    return rows, table


def _market_full(n_full: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """x, r, lam, K of the n_full-coordinate market standing in for H = l^2."""
    m = diagonal_market(n_full, x_power=cfg.EXP9_X_POWER)
    return m["x0"], m["r"], m["lam"], strikes(m["x0"], cfg.EXP9_MONEYNESS)


def _terms(kind: str, t: float, x, r, lam, k) -> dict[str, np.ndarray]:
    """Coordinates (all i) of u(t,x), d_t u (4.63), d_x u(A x) (4.67) and 1/2 lam_i x_i^2 (d_xx u e_i)e_i: G'' directly for
    the smooth payoff, the closed-form Black-Scholes gamma (4.91) for the call (Dirac mass)."""
    ref = reference_1d(kind, t, x, r, lam, k)
    second = ref["x2_dxx_direct"] if kind == "tanh" else call_closed_form(t, x, r, lam, k)["x2_dxx"]
    return {"u": ref["u"], "dt": ref["dt"], "dx": r * ref["x_dx"], "dxx": 0.5 * lam * second,
            "dxx_ibp": 0.5 * lam * ref["x2_dxx_ibp"]}


def _tail(v: np.ndarray, n: int) -> float:
    """l^2 norm of the coordinates i > n."""
    return float(np.sqrt(np.sum(v[n:] ** 2)))


def _convergence(kind: str, n_list: list[int]) -> tuple[list[dict], pd.DataFrame]:
    """Checks (5)/(6): convergence (4.70)-(4.74) in N uniformly on the t-grid and the limit equation (4.57)/(4.75)."""
    x, r, lam, k = _market_full(cfg.EXP9_N_FULL)
    records = []
    worst_full, worst_ibp, series_tail, excess_u, excess_dx = 0.0, 0.0, 0.0, -1.0, -1.0
    for t in cfg.EXP9_T_GRID:
        c = _terms(kind, t, x, r, lam, k)
        full = c["dt"] - c["dx"] - c["dxx"]
        worst_full = max(worst_full, float(np.linalg.norm(full)))
        worst_ibp = max(worst_ibp, float(np.linalg.norm(c["dxx"] - c["dxx_ibp"])))
        ab = np.abs(c["dxx"])
        series_tail = max(series_tail, float(ab[n_list[-1]:].sum() / ab.sum()))
        e_t = np.exp(r * t)
        excess_u = max(excess_u, max(_tail(c["u"], n) - _tail(x * e_t, n) for n in n_list))
        excess_dx = max(excess_dx, max(_tail(c["dx"], n) - _tail(r * x * e_t, n) for n in n_list))
        for n in n_list:
            head = c["dx"][:n] + c["dxx"][:n]
            resid_n = np.concatenate([c["dt"][:n] - head, c["dt"][n:]])
            records.append({"payoff": kind, "t": t, "N": n, "err_u": _tail(c["u"], n), "err_dx_ax": _tail(c["dx"], n),
                            "err_dt": _tail(c["dt"], n), "err_second_derivative_sum": _tail(c["dxx"], n),
                            "residual_truncated_equation": float(np.linalg.norm(resid_n))})
    table = pd.DataFrame(records)
    sup = table.groupby("N").max(numeric_only=True).reset_index()
    big = sup[sup["N"] >= 8]
    slope = lambda col: float(np.polyfit(np.log(big["N"]), np.log(big[col]), 1)[0])
    span = n_list[0] / n_list[-1]
    ratio = lambda col: float(sup[col].iloc[-1] / sup[col].iloc[0])
    rows = [
        metric_row(EXP, f"{kind}_u_N_to_u_error_below_lipschitz_tail_4_70", max(0.0, excess_u), 1e-14, 0.0,
                   "||u^N - u||^2 = sum_(i>N) u_i^2 <= sum_(i>N) (x_i e^(r_i t))^2 since |g'| <= 1 and E m_i = e^(r_i t) (excess over the bound, 0 = satisfied)"),
        metric_row(EXP, f"{kind}_u_N_to_u_error_decay_4_70", ratio("err_u"), 2.0 * span, 0.0,
                   f"sup_t ||u^N - u|| at N = {n_list[-1]} over N = {n_list[0]} (tolerance 2 N_first/N_last, a decay N^-1); fitted slope in log N on N >= 8: {slope('err_u'):.2f}"),
        metric_row(EXP, f"{kind}_dx_ax_error_below_lipschitz_tail_4_72", max(0.0, excess_dx), 1e-14, 0.0,
                   "||d_x u^N(A_N x) - d_x u(Ax)|| <= tail of r_i x_i e^(r_i t) (excess over the bound, 0 = satisfied)"),
        metric_row(EXP, f"{kind}_dx_ax_error_decay_4_72", ratio("err_dx_ax"), span**0.5, 0.0,
                   f"sup_t ||d_x u^N(A_N x) - d_x u(Ax)|| at N = {n_list[-1]} over N = {n_list[0]} (tolerance sqrt(N_first/N_last)); slope {slope('err_dx_ax'):.2f} (r_i grows along the grid)"),
        metric_row(EXP, f"{kind}_second_derivative_sum_decay_4_74", ratio("err_second_derivative_sum"), 1e-3, 0.0,
                   f"sup_t ||sum_(i<=N) - sum_(i<inf)|| at N = {n_list[-1]} over N = {n_list[0]}"),
        metric_row(EXP, f"{kind}_second_derivative_series_absolutely_convergent", series_tail, 1e-3, 0.0,
                   f"share of sum_i lam_i x_i^2 |((d_xx u e_i)e_i)| carried by i > {n_list[-1]} (max over the t-grid)"),
        metric_row(EXP, f"{kind}_limit_equation_4_75_residual", worst_full, 1e-9, 0.0,
                   f"max_t ||d_t u - d_x u(Ax) - 1/2 sum lam_i x_i^2 (d_xx u e_i)e_i|| over {cfg.EXP9_N_FULL} coordinates"),
        metric_row(EXP, f"{kind}_truncated_equation_residual_decay", ratio("residual_truncated_equation"), span**0.5, 0.0,
                   f"sup_t residual of the N-term equation (4.69) with u: N = {n_list[-1]} over N = {n_list[0]}"),
    ]
    if kind == "tanh":
        rows.append(metric_row(EXP, "tanh_second_derivative_G2_vs_integration_by_parts_full", worst_ibp, 1e-9, 0.0,
                               "max_t ||1/2 lam_i x_i^2 (4.68) - same term from (4.65)|| over all coordinates"))
    return rows, sup.assign(payoff=kind)


def _black_scholes_form(kind: str) -> tuple[list[dict], pd.DataFrame]:
    """Check (6): residual of (4.76) for V(t,x) = S(-(T-t)) u(T-t, x) = sum_i e^{-r_i (T-t)} u_i e_i, using
    central differences of V itself in t and x (independent of the integrands (4.63)-(4.68))."""
    x, r, lam, k = _market_full(cfg.EXP9_N_FULL)
    big_t, ht = 1.0, 1e-4
    v_of = lambda tt, xx: np.exp(-r * (big_t - tt)) * reference_1d(kind, big_t - tt, xx, r, lam, k)["u"]
    records, worst_rel, closed_gap = [], 0.0, 0.0
    for t in [s for s in cfg.EXP9_T_GRID if s < big_t]:
        hx = np.minimum(1e-3, 0.05 * np.sqrt(lam * (big_t - t)))
        v0 = v_of(t, x)
        dvt = (v_of(t + ht, x) - v_of(t - ht, x)) / (2.0 * ht)
        vp, vm = v_of(t, x * (1.0 + hx)), v_of(t, x * (1.0 - hx))
        x_dvx = (vp - vm) / (2.0 * hx)
        x2_dvxx = (vp - 2.0 * v0 + vm) / hx**2
        resid = dvt + r * x_dvx + 0.5 * lam * x2_dvxx - r * v0
        scale = float(np.linalg.norm(dvt))
        worst_rel = max(worst_rel, float(np.linalg.norm(resid)) / scale)
        records.append({"payoff": kind, "t": t, "residual_norm": float(np.linalg.norm(resid)), "dt_V_norm": scale,
                        "relative_residual": float(np.linalg.norm(resid)) / scale,
                        "sq_summable_r_x_dxV": float(np.linalg.norm(r * x_dvx)), "sq_summable_lam_x2_dxxV": float(np.linalg.norm(lam * x2_dvxx))})
        if kind == "call":
            tau = big_t - t
            d1 = (np.log(x / k) + (r + 0.5 * lam) * tau) / np.sqrt(lam * tau)
            v_closed = x * norm.cdf(d1) - k * np.exp(-r * tau) * norm.cdf(d1 - np.sqrt(lam * tau))
            closed_gap = max(closed_gap, float(np.max(np.abs(v_closed - v0))))
    rows = [metric_row(EXP, f"{kind}_black_scholes_equation_4_76_relative_residual", worst_rel, 1e-3, 0.0,
                       f"max_t ||d_t V + d_x V(Ax) + 1/2 sum lam_i x_i^2 d_xx V - A V|| / ||d_t V||, central differences of V "
                       f"(step 0.05 sigma_i in x_i); sums over {cfg.EXP9_N_FULL} coordinates")]
    if kind == "call":
        rows.append(metric_row(EXP, "call_V_equals_closed_form_4_89", closed_gap, 1e-13, 0.0, "e^{-r_i (T-t)} u_i vs x_i Phi(d1) - K_i e^{-r_i(T-t)} Phi(d2) (4.89)"))
    return rows, pd.DataFrame(records)


def _nested_independence(kind: str, n_nodes: int) -> list[dict]:
    """(4.73): ((d_xx u^N e_i)e_i) does not depend on N >= i; tensor Gauss-Hermite in R^N for N = 1..N_TENSOR."""
    x, r, lam, k = _tensor_market(cfg.EXP9_N_TENSOR)
    key = "dxx" if kind == "tanh" else "dxx_ibp"
    vals = []
    for n in range(1, cfg.EXP9_N_TENSOR + 1):
        b = _gh_bundle(kind, cfg.EXP9_T_EVAL, x[:n], r[:n], lam[:n], k[:n], n_nodes)
        vals.append(np.diag(b[key]))
    spread = max(float(np.max(np.abs(v - vals[-1][: len(v)]))) for v in vals)
    return [metric_row(EXP, f"{kind}_second_derivative_independent_of_N_4_73", spread, 1e-10, 0.0,
                       f"max over N <= {cfg.EXP9_N_TENSOR}, i <= N of |(d_xx u^N e_i)e_i - (d_xx u^{cfg.EXP9_N_TENSOR} e_i)e_i|")]


def _full_law_monte_carlo(kind: str, n_paths: int, rng: np.random.Generator) -> list[dict]:
    """Independent iid Monte Carlo of u(t, x) = E G(Phi(t, x, W(t))) over all stored coordinates against the
    one-dimensional reference: ||u_MC - u|| / ||se|| should be about 1."""
    x, r, lam, k = _market_full(cfg.EXP9_N_FULL)
    t = cfg.EXP9_T_EVAL
    s1 = np.zeros_like(x)
    s2 = np.zeros_like(x)
    chunk = 1000
    for start in range(0, n_paths, chunk):
        z = rng.standard_normal((min(chunk, n_paths - start), len(x)))
        v = integrand_u(kind, t, x, r, lam, k, z)
        s1 += v.sum(axis=0)
        s2 += (v**2).sum(axis=0)
    mean = s1 / n_paths
    se = np.sqrt(np.maximum(s2 / n_paths - mean**2, 0.0) / (n_paths - 1))
    ref = reference_1d(kind, t, x, r, lam, k)["u"]
    z_head = float(np.max(np.abs(mean - ref)[:32] / se[:32]))
    norm_ratio = float(np.linalg.norm(mean - ref) / np.linalg.norm(se))
    return [metric_row(EXP, f"{kind}_full_law_monte_carlo_vs_reference_first_32_coordinates", z_head, cfg.MC_Z, 0.0,
                       f"max z-score of u_i, i <= 32, with {n_paths} iid samples of the whole {cfg.EXP9_N_FULL}-coordinate law"),
            metric_row(EXP, f"{kind}_full_law_monte_carlo_vs_reference_l2_norm", norm_ratio, cfg.MC_Z, 0.0,
                       "||u_MC - u|| / ||se|| over all coordinates")]


def _figures(conv: pd.DataFrame, quad: pd.DataFrame) -> None:
    """Static figures: error decay in N (4.70)-(4.74) and quadrature error of the tensor rule."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, kind in zip(axes, KINDS):
        d = conv[conv["payoff"] == kind]
        for col, lab in [("err_u", r"$\|u^N-u\|$ (4.70)"), ("err_dx_ax", r"$\|\partial_xu^N(A_Nx)-\partial_xu(Ax)\|$ (4.72)"),
                         ("err_second_derivative_sum", "second-derivative series (4.74)"),
                         ("residual_truncated_equation", "residual of N-term equation")]:
            ax.loglog(d["N"], d[col], "o-", label=lab)
        ax.set_xlabel("truncation level N"); ax.set_ylabel(r"$\sup_t$ error in $\ell^2$"); ax.set_title(f"payoff: {kind}"); ax.legend(fontsize=7)
    save_figure(fig, "exp9_convergence_in_N")
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for kind in KINDS:
        d = quad[quad["payoff"] == kind]
        ax.semilogy(d["nodes_per_dim"], d["err_u_vs_reference"] + 1e-17, "o-", label=f"{kind}: u^N")
        ax.semilogy(d["nodes_per_dim"], d["err_dt_vs_reference"] + 1e-17, "s--", label=f"{kind}: d_t u^N")
    ax.set_xlabel("Gauss-Hermite nodes per dimension"); ax.set_ylabel("max abs error vs 1-D reference"); ax.set_title(f"Tensor rule on R^{cfg.EXP9_N_TENSOR}")
    ax.legend()
    save_figure(fig, "exp9_quadrature_error")


def run(full: bool = False, quick: bool = False) -> pd.DataFrame:
    """Run all checks of experiment 9 and return the metric table."""
    pick = lambda q, f, d: q if quick else (f if full else d)
    nodes = pick(cfg.EXP9_GH_NODES_QUICK, cfg.EXP9_GH_NODES_PAPER, cfg.EXP9_GH_NODES_RUN)
    log2_pts = pick(cfg.EXP9_QMC_LOG2_QUICK, cfg.EXP9_QMC_LOG2_PAPER, cfg.EXP9_QMC_LOG2_RUN)
    n_mc = pick(cfg.EXP9_MC_PATHS_QUICK, cfg.EXP9_MC_PATHS_PAPER, cfg.EXP9_MC_PATHS_RUN)
    n_list = cfg.EXP9_N_LIST_QUICK if quick else cfg.EXP9_N_LIST
    rng = make_rng(offset=OFFSET)
    rows, quad_tabs, conv_tabs, bs_tabs = [], [], [], []
    for kind in KINDS:
        r_t, tab = _tensor_checks(kind, nodes, n_mc, log2_pts, rng)
        r_c, conv = _convergence(kind, n_list)
        r_b, bs = _black_scholes_form(kind)
        rows += r_t + r_c + r_b + _nested_independence(kind, nodes[1]) + _full_law_monte_carlo(kind, max(n_mc // 8, 2000), rng)
        quad_tabs.append(tab)
        conv_tabs.append(conv)
        bs_tabs.append(bs)
    quad, conv = pd.concat(quad_tabs), pd.concat(conv_tabs)
    save_table(quad, "exp9_tensor_quadrature")
    save_table(conv, "exp9_convergence_in_N")
    save_table(pd.concat(bs_tabs), "exp9_black_scholes_form")
    _figures(conv, quad)
    return save_metrics(rows, EXP)


if __name__ == "__main__":
    run_cli(lambda full: run(full), "Experiment 9: Kolmogorov equation under weakened payoff smoothness (diagonal GBM)")
