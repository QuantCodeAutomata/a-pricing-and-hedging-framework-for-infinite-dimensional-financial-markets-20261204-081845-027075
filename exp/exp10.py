"""Experiment 10 (Example 1, Section 4.1 and Section 2.3): closed-form Hilbert-valued call options (4.84)-(4.95)
and the coordinatewise weak Black-Scholes equation (2.141)."""
from __future__ import annotations

import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.generate_synthetic import diagonal_market, strikes
from src import config as cfg
from src.common import make_rng, metric_row, run_cli, save_figure, save_metrics, save_table
from src.hilbert_calls import (call_delta, call_gamma, call_price, estimate_ratios, hvalued_residual_fd, mc_price,
                               pde_residual_closed_form, pde_residual_fd, pde_residual_helpers, quantlib_call,
                               tail_norms_sq, terminal_distance)

EXP = "exp10"
OFFSET = 10
T = cfg.T_MATURITY


def _market(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """x, K, r, lam of the diagonal market with n coordinates (x_i = 1/i, K_i = moneyness x_i)."""
    m = diagonal_market(n, cfg.EXP10_VOL1, cfg.EXP10_LAM_POWER, cfg.EXP10_R_LOW, cfg.EXP10_R_HIGH, cfg.EXP10_X_POWER)
    return m["x0"], strikes(m["x0"], cfg.EXP10_MONEYNESS), m["r"], m["lam"]


def _loglog_slope(x: np.ndarray, y: np.ndarray) -> float:
    """Least-squares slope of log y against log x."""
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def check_monte_carlo(rows: list[dict], rng: np.random.Generator, n_paths: int, paths_list: list[int]) -> pd.DataFrame:
    """Check 1: closed form vs risk-neutral valuation (2.13), coordinatewise z-test and sample-size study."""
    n = cfg.EXP10_N_MC_COORD
    x, k, r, lam = _market(n)
    for t in (cfg.EXP10_T_EVAL, 0.9):
        mean, se = mc_price(T - t, x, k, r, lam, n_paths, rng, cfg.EXP10_MC_CHUNK)
        v = call_price(t, x, k, r, lam, T)
        rows.append(metric_row(EXP, f"mc_vs_closed_form_max_z_t{t}", np.max(np.abs(mean - v) / se), cfg.MC_Z, 0.0,
                               f"max over {n} coordinates of |MC - V_i| / se, {n_paths} antithetic samples, (4.85)-(4.86)"))
    t = cfg.EXP10_T_EVAL
    v = call_price(t, x, k, r, lam, T)
    table = []
    for m in paths_list:
        mean, se = mc_price(T - t, x, k, r, lam, m, rng, cfg.EXP10_MC_CHUNK)
        table.append({"n_paths": m, "rms_error": float(np.sqrt(np.mean((mean - v) ** 2))),
                      "rms_se": float(np.sqrt(np.mean(se**2))), "max_abs_z": float(np.max(np.abs(mean - v) / se))})
    df = pd.DataFrame(table)
    slope = _loglog_slope(df["n_paths"].to_numpy(), df["rms_se"].to_numpy())
    rows.append(metric_row(EXP, "mc_standard_error_slope", slope, cfg.EXP10_MC_SLOPE_TOL, -0.5,
                           "log-log slope of the standard error versus sample size"))
    return df


def check_bounds(rows: list[dict], n_max: int) -> pd.DataFrame:
    """Check 2: 0 <= V_i <= x_i (4.90) on a grid with extreme values, and the tail bound with its truncation table."""
    k = 1.0
    grid = list(itertools.product(cfg.EXP10_BOUND_X_LOG10, cfg.EXP10_BOUND_TAU, cfg.EXP10_BOUND_LAM, cfg.EXP10_BOUND_R))
    xs, taus, lams, rs = (np.array(c, dtype=float) for c in zip(*grid))
    x = k * 10.0**xs
    v = call_price(0.0, x, k, rs, lams, taus)
    viol = np.max(np.maximum(np.maximum(-v, v - x) / x, 0.0))
    rows.append(metric_row(EXP, "bound_0_le_V_le_x_grid", viol, 1e-12, 0.0,
                           f"max relative violation of 0 <= V_i <= x_i over {len(grid)} grid points (x/K in 1e-6..1e6, tau 1e-6..10)"))
    x_all, k_all, r_all, lam_all = _market(n_max)
    v_all = call_price(0.0, x_all, k_all, r_all, lam_all, T)
    levels = [n for n in cfg.EXP10_N_TRUNC_LIST if n < n_max]
    tv, tx = tail_norms_sq(v_all, levels), tail_norms_sq(x_all, levels)
    df = pd.DataFrame({"N": levels, "tail_V_sq": tv, "tail_x_sq": tx, "ratio": tv / tx,
                       "tail_V_norm": np.sqrt(tv), "tail_x_norm": np.sqrt(tx)})
    rows.append(metric_row(EXP, "tail_bound_max_ratio", float(df["ratio"].max()), 1.0, 0.0,
                           "max over N of sum_{i>N} V_i^2 / sum_{i>N} x_i^2 (<= 1 by (4.90))"))
    rows.append(metric_row(EXP, "norm_bound_V_le_x", np.linalg.norm(v_all) / np.linalg.norm(x_all), 1.0, 0.0,
                           f"||V||_H / ||x||_H with {n_max} coordinates"))
    return df


def check_terminal(rows: list[dict], x: np.ndarray, k: np.ndarray, r: np.ndarray, lam: np.ndarray) -> pd.DataFrame:
    """Check 3: ||V(t, x) - (x - K)^+||_H -> 0 as t -> T, at the rate sqrt(tau) for at-the-money coordinates."""
    taus = np.array(cfg.EXP10_TAU_LIST)
    dist = np.array([terminal_distance(tau, x, k, r, lam) for tau in taus])
    slope = _loglog_slope(taus[-4:], dist[-4:])
    df = pd.DataFrame({"tau": taus, "distance_H": dist, "distance_over_sqrt_tau": dist / np.sqrt(taus)})
    rows.append(metric_row(EXP, "terminal_limit_distance", dist[-1], 1e-3, 0.0, f"||V - (x-K)^+||_H at tau = {taus[-1]:g}"))
    rows.append(metric_row(EXP, "terminal_limit_monotone", float(np.all(np.diff(dist) < 0)), 0.0, 1.0,
                           "distance strictly decreasing as tau decreases"))
    rows.append(metric_row(EXP, "terminal_limit_rate", slope, 0.05, 0.5, "observed log-log rate in tau for the four smallest tau; at the money expected 1/2"))
    return df


def check_greeks_and_estimates(rows: list[dict], x: np.ndarray, k: np.ndarray, r: np.ndarray, lam: np.ndarray) -> pd.DataFrame:
    """Check 4: Greeks (4.91) against central differences; estimates (4.92)-(4.94) including near maturity."""
    t = cfg.EXP10_T_EVAL
    xg, kg, rg, lg = (a[:cfg.EXP10_N_GREEK_COORD] for a in (x, k, r, lam))
    hx = cfg.EXP10_GREEK_STEP_SD * xg * np.sqrt(lg * (T - t))
    v = lambda xx: call_price(t, xx, kg, rg, lg, T)
    fd_delta = (v(xg + hx) - v(xg - hx)) / (2 * hx)
    fd_gamma = (v(xg + hx) - 2 * v(xg) + v(xg - hx)) / hx**2
    rows.append(metric_row(EXP, "delta_vs_finite_difference", np.max(np.abs(fd_delta - call_delta(t, xg, kg, rg, lg, T))), 1e-6, 0.0,
                           f"max |D_x V_i - Phi(d1_i)| over {xg.size} coordinates, central difference (4.91)"))
    g = call_gamma(t, xg, kg, rg, lg, T)
    rows.append(metric_row(EXP, "gamma_vs_finite_difference", np.max(np.abs(fd_gamma - g) * xg * np.sqrt(lg * (T - t))), 1e-5, 0.0,
                           "max |second difference - phi(d1)/(x sqrt(lam tau))| in units of the natural scale 1/(x sqrt(lam tau)) (4.91)"))
    times = sorted(set(cfg.EXP10_T_GRID + [1.0 - tau for tau in (1e-4, 1e-5)]))
    table = []
    for tt in times:
        a, b, c = estimate_ratios(tt, x, k, r, lam, T)
        table.append({"t": tt, "tau": T - tt, "ratio_4_92": a, "ratio_4_93": b, "ratio_4_94": c})
    df = pd.DataFrame(table)
    for col, name in (("ratio_4_92", "estimate_4_92"), ("ratio_4_93", "estimate_4_93"), ("ratio_4_94", "estimate_4_94")):
        rows.append(metric_row(EXP, f"{name}_max_ratio", df[col].max(), 1.0, 0.0, f"max LHS/RHS over t in the grid (<= 1), n = {x.size} coordinates"))
    lhs94 = df["ratio_4_94"] * (cfg.EXP10_VOL1**2 / (2 * np.pi * df["tau"])) * np.sum(x**2)
    slope = _loglog_slope(df["tau"].to_numpy()[-3:], lhs94.to_numpy()[-3:])
    rows.append(metric_row(EXP, "estimate_4_94_blowup_rate", slope, 0.1, -1.0, "LHS of (4.94) ~ 1/(T-t) for the three times closest to T"))
    return df


def check_pde(rows: list[dict], x: np.ndarray, k: np.ndarray, r: np.ndarray, lam: np.ndarray) -> pd.DataFrame:
    """Check 5: per-coordinate PDE (4.95) analytically (two theta formulas) and by finite differences with step study."""
    times = [t for t in cfg.EXP10_T_GRID if t < T]
    res_h = max(np.max(np.abs(pde_residual_helpers(t, x, k, r, lam, T))) for t in times)
    res_c = max(np.max(np.abs(pde_residual_closed_form(t, x, k, r, lam, T))) for t in times)
    rows.append(metric_row(EXP, "pde_4_95_residual_helpers", res_h, 1e-12, 0.0, "analytic residual with bs_call_theta/delta/gamma (theta defined via the PDE: algebraic identity)"))
    rows.append(metric_row(EXP, "pde_4_95_residual_closed_form", res_c, 1e-12, 0.0, "analytic residual with dV/dt differentiated directly from (4.86)"))
    nc = cfg.EXP10_N_PDE_COORD
    xs, ks, rs, ls = x[:nc], k[:nc], r[:nc], lam[:nc]
    table = []
    for s in cfg.EXP10_FD_STEPS_LIST:
        table.append({"step": s, "fd_residual_max": max(np.max(np.abs(pde_residual_fd(t, xs, ks, rs, ls, T, s, s))) for t in (0.25, 0.5))})
    df = pd.DataFrame(table)
    p = _loglog_slope(df["step"].to_numpy(), df["fd_residual_max"].to_numpy())
    res = np.max(np.abs(pde_residual_fd(cfg.EXP10_T_EVAL, xs, ks, rs, ls, T, cfg.EXP10_FD_STEP_T, cfg.EXP10_FD_REL_STEP)))
    rows.append(metric_row(EXP, "pde_4_95_residual_finite_difference", res, 1e-6, 0.0,
                           f"central differences of the price only, {nc} coordinates, step_t {cfg.EXP10_FD_STEP_T:g}, relative step_x {cfg.EXP10_FD_REL_STEP:g}"))
    rows.append(metric_row(EXP, "pde_4_95_fd_order", p, 0.3, 2.0, "observed order of the finite-difference residual in the step (central differences)"))
    return df


def check_hvalued(rows: list[dict], n_max: int, resid_list: list[int]) -> pd.DataFrame:
    """Check 6: l^2 residual of the weak equation (2.141), analytic for all N <= n_max and by directional differences."""
    x, k, r, lam = _market(n_max)
    times = [t for t in cfg.EXP10_T_GRID if t < T]
    table = []
    for n in [m for m in cfg.EXP10_N_TRUNC_LIST if m <= n_max] + [n_max]:
        analytic = max(np.linalg.norm(pde_residual_closed_form(t, x[:n], k[:n], r[:n], lam[:n], T)) for t in times)
        table.append({"N": n, "analytic_l2_residual": analytic, "fd_l2_residual": np.nan})
    df = pd.DataFrame(table)
    fd_rows = []
    for n in resid_list:
        xs, ks, rs, ls = x[:n], k[:n], r[:n], lam[:n]
        res = hvalued_residual_fd(cfg.EXP10_T_EVAL, xs, ks, rs, ls, T, cfg.EXP10_FD_STEP_T, cfg.EXP10_FD_REL_STEP)
        fd_rows.append({"N": n, "analytic_l2_residual": np.linalg.norm(pde_residual_closed_form(cfg.EXP10_T_EVAL, xs, ks, rs, ls, T)),
                        "fd_l2_residual": float(np.linalg.norm(res))})
    df = pd.concat([df, pd.DataFrame(fd_rows)], ignore_index=True).sort_values("N", kind="stable").reset_index(drop=True)
    rows.append(metric_row(EXP, "weak_equation_2_141_analytic_l2_residual", df["analytic_l2_residual"].max(), 1e-12, 0.0,
                           f"max over t < T grid and N <= {n_max} of ||residual||_{{l^2}} (diagonal B, directional second derivatives)"))
    rows.append(metric_row(EXP, "weak_equation_2_141_fd_l2_residual", df["fd_l2_residual"].max(), 1e-5, 0.0,
                           f"directional finite differences in H (cross terms computed), N in {resid_list}, t = {cfg.EXP10_T_EVAL}"))
    return df


def check_quantlib(rows: list[dict]) -> pd.DataFrame:
    """Check 7: V_i against ql.AnalyticEuropeanEngine with maturities tau = days / 365."""
    n = cfg.EXP10_N_QL_COORD
    x, k, r, lam = _market(n)
    table = []
    for days in cfg.EXP10_QL_TAU_DAYS:
        v = call_price(T - days / 365.0, x, k, r, lam, T)
        ql_v = np.array([quantlib_call(x[i], k[i], r[i], np.sqrt(lam[i]), days) for i in range(n)])
        table.append({"days": days, "max_abs_diff": float(np.max(np.abs(ql_v - v))), "max_rel_diff": float(np.max(np.abs(ql_v / v - 1)))})
    df = pd.DataFrame(table)
    rows.append(metric_row(EXP, "quantlib_per_coordinate_npv", df["max_abs_diff"].max(), 1e-10, 0.0,
                           f"max |NPV_QuantLib - V_i| over {n} coordinates and maturities {cfg.EXP10_QL_TAU_DAYS} days"))
    return df


def _figures(mc: pd.DataFrame, bounds: pd.DataFrame, term: pd.DataFrame, est: pd.DataFrame, pde: pd.DataFrame,
             hv: pd.DataFrame) -> None:
    """Static convergence and estimate figures."""
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    ax[0, 0].loglog(bounds["N"], bounds["tail_V_norm"], "o-", label=r"$(\sum_{i>N}V_i^2)^{1/2}$")
    ax[0, 0].loglog(bounds["N"], bounds["tail_x_norm"], "s--", label=r"$(\sum_{i>N}x_i^2)^{1/2}$ (bound (4.90))")
    ax[0, 0].set(xlabel="truncation level N", ylabel="tail norm in H", title="Truncation error of the H-valued price")
    ax[0, 1].loglog(term["tau"], term["distance_H"], "o-", label=r"$\|V(T-\tau,x)-(x-K)^+\|_H$")
    ax[0, 1].loglog(term["tau"], term["distance_H"].iloc[-1] * np.sqrt(term["tau"] / term["tau"].iloc[-1]), "k--", label=r"$\sqrt{\tau}$ reference")
    ax[0, 1].set(xlabel=r"$\tau = T-t$ (years)", ylabel="distance in H", title="Terminal limit")
    ax[1, 0].loglog(mc["n_paths"], mc["rms_error"], "o-", label="rms error vs closed form")
    ax[1, 0].loglog(mc["n_paths"], mc["rms_se"], "s--", label="rms standard error")
    ax[1, 0].set(xlabel="Monte Carlo samples (antithetic)", ylabel="coordinate error", title="Monte Carlo convergence")
    ax[1, 1].loglog(pde["step"], pde["fd_residual_max"], "o-", label="finite-difference residual of (4.95)")
    ax[1, 1].loglog(pde["step"], pde["fd_residual_max"].iloc[0] * (pde["step"] / pde["step"].iloc[0]) ** 2, "k--", label="order 2")
    ax[1, 1].set(xlabel="finite-difference step", ylabel="max |residual|", title="PDE residual versus step")
    for a in ax.ravel():
        a.legend()
        a.grid(True, which="both", alpha=0.3)
    save_figure(fig, "exp10_convergence")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for col, lab in (("ratio_4_92", "(4.92)"), ("ratio_4_93", "(4.93)"), ("ratio_4_94", "(4.94)")):
        ax[0].semilogy(est["tau"], est[col], "o-", label=lab)
    ax[0].set_xscale("log")
    ax[0].axhline(1.0, color="k", ls="--", label="bound = 1")
    ax[0].set(xlabel=r"$\tau = T-t$ (years)", ylabel="LHS / RHS", title="Summability estimates")
    hv_ok = hv.dropna(subset=["fd_l2_residual"])
    ax[1].loglog(hv["N"], hv["analytic_l2_residual"].clip(lower=1e-20), "o-", label="analytic")
    ax[1].loglog(hv_ok["N"], hv_ok["fd_l2_residual"], "s-", label="directional finite differences")
    ax[1].set(xlabel="truncation level N", ylabel=r"$\ell^2$ residual of (2.141)", title="Weak Black-Scholes equation")
    for a in ax:
        a.legend()
        a.grid(True, which="both", alpha=0.3)
    save_figure(fig, "exp10_estimates_residual")


def run(full: bool = False, quick: bool = False) -> pd.DataFrame:
    """Run all checks of experiment 10 and return the metric table."""
    n_max = cfg.EXP10_N_MAX_QUICK if quick else (cfg.EXP10_N_MAX_PAPER if full else cfg.EXP10_N_MAX_RUN)
    n_paths = cfg.EXP10_MC_PATHS_QUICK if quick else (cfg.EXP10_MC_PATHS_PAPER if full else cfg.EXP10_MC_PATHS_RUN)
    paths_list = [m for m in cfg.EXP10_MC_PATHS_LIST if m <= n_paths]
    resid_list = cfg.EXP10_N_RESID_LIST_QUICK if quick else cfg.EXP10_N_RESID_LIST
    rng = make_rng(offset=OFFSET)
    rows: list[dict] = []
    x, k, r, lam = _market(n_max)
    mc = check_monte_carlo(rows, rng, n_paths, paths_list)
    bounds = check_bounds(rows, n_max)
    term = check_terminal(rows, x, k, r, lam)
    est = check_greeks_and_estimates(rows, x, k, r, lam)
    pde = check_pde(rows, x, k, r, lam)
    hv = check_hvalued(rows, n_max, resid_list)
    ql_df = check_quantlib(rows)
    for df, name in ((mc, "mc_convergence"), (bounds, "truncation_tail"), (term, "terminal_limit"), (est, "estimates"),
                     (pde, "fd_step_study"), (hv, "weak_equation_residual"), (ql_df, "quantlib")):
        save_table(df, f"exp10_{name}")
    _figures(mc, bounds, term, est, pde, hv)
    return save_metrics(rows, EXP)


if __name__ == "__main__":
    run_cli(lambda full: run(full), "Experiment 10: Hilbert-valued call options and the weak Black-Scholes equation")
