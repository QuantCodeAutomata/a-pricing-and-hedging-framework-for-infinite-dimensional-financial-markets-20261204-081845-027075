"""Experiment 11 (Example 2, Section 4.2, Theorem 4.4): real-valued diagonal call options under a common interest rate,
the real-valued Black-Scholes equation (4.100)/(2.142)-(2.143) and the hedge of Proposition 2.9."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import zeta

from data.generate_synthetic import coefficient_sequence, common_rate_market, strikes
from src import config as cfg
from src.common import make_rng, mean_se, metric_row, run_cli, save_figure, save_metrics, save_table
from src.common_rate_options import (condition_partial_sums, legs, mc_value, pde_residual_analytic, pde_residual_fd,
                                     simulate_hedge, truncated_residuals, value)
from src.hilbert_calls import quantlib_call

EXP = "exp11"
OFFSET = 11
T = cfg.T_MATURITY
R = cfg.EXP11_RATE
KINDS = {"geometric": cfg.EXP11_GEO_RATE, "polynomial": cfg.EXP11_POLY_RATE}


def _setup(n: int, kind: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """x, K, a, lam of the common-rate market with n coordinates and coefficients of the given decay."""
    m = common_rate_market(n, R, cfg.EXP11_LAM_C)
    return m["x0"], strikes(m["x0"], cfg.EXP11_MONEYNESS), coefficient_sequence(n, kind, KINDS[kind]), m["lam"]


def _slope(x: np.ndarray, y: np.ndarray) -> float:
    """Least-squares slope of log y against log x."""
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def check_condition(rows: list[dict], n_terms: int) -> pd.DataFrame:
    """Check 1: partial sums of (4.20) against pi^2 / (6 c); the tail after N terms is below 1 / (c N)."""
    table = []
    for c in (cfg.EXP11_C_PAPER, cfg.EXP11_LAM_C):
        m = common_rate_market(n_terms, R, c)
        sums = condition_partial_sums(R, m["mu"], m["lam"])
        limit = np.pi**2 / (6.0 * c)
        for n in [n for n in cfg.EXP11_N_PARTIAL_LIST if n <= n_terms]:
            table.append({"c": c, "N": n, "partial_sum": sums[n - 1], "limit_pi2_over_6c": limit, "gap": limit - sums[n - 1],
                          "tail_bound_1_over_cN": 1.0 / (c * n)})
        rows.append(metric_row(EXP, f"condition_4_20_partial_sum_c{c:g}", sums[-1], 1.01 / (c * n_terms), limit,
                               f"sum_(i<=N) (r-mu_i)^2/lam_i = sum 1/(c i^2), N = {n_terms}; tolerance = 1.01 x the tail bound 1/(cN) (the sharper tail is 1/(cN) - 1/(2cN^2); 1% margin for rounding of r - mu_i)"))
    return pd.DataFrame(table)


def check_monte_carlo(rows: list[dict], rng: np.random.Generator, n_paths: int) -> pd.DataFrame:
    """Check 2: closed form (4.102)-(4.103) against brute-force e^{-r tau} E^Q[g(X_T)] (4.98); sample-size table."""
    n = cfg.EXP11_N_MC_COORD
    table = []
    for kind in KINDS:
        x, k, a, lam = _setup(n, kind)
        for t in (cfg.EXP11_T_EVAL, 0.9):
            mean, se = mc_value(T - t, x, a, k, R, lam, n_paths, rng, cfg.EXP11_MC_CHUNK)
            v = float(value(t, x, a, k, R, lam, T))
            rows.append(metric_row(EXP, f"mc_vs_closed_form_z_{kind}_t{t}", abs(mean - v) / se, cfg.MC_Z, 0.0,
                                   f"|MC - V| / se, N = {n} coordinates, {n_paths} antithetic samples, V = {v:.6f}"))
    x, k, a, lam = _setup(n, "geometric")
    t = cfg.EXP11_T_EVAL
    v = float(value(t, x, a, k, R, lam, T))
    for m in [m for m in cfg.EXP11_MC_PATHS_LIST if m <= n_paths]:
        mean, se = mc_value(T - t, x, a, k, R, lam, m, rng, cfg.EXP11_MC_CHUNK)
        table.append({"n_paths": m, "mc_value": mean, "closed_form": v, "abs_error": abs(mean - v), "standard_error": se})
    df = pd.DataFrame(table)
    rows.append(metric_row(EXP, "mc_standard_error_slope", _slope(df["n_paths"].to_numpy(), df["standard_error"].to_numpy()),
                           cfg.EXP11_MC_SLOPE_TOL, -0.5, "log-log slope of the standard error versus sample size"))
    return df


def check_truncation(rows: list[dict], n_max: int) -> pd.DataFrame:
    """Check 3: |V - V^N| against the bound sum_{N<i<=n_max} a_i x_i (each leg lies in [0, a_i x_i]) for both decays of a."""
    table = []
    for kind in KINDS:
        x, k, a, lam = _setup(n_max, kind)
        tail = lambda arr: np.concatenate([np.cumsum(arr[::-1])[::-1], [0.0]])
        err_tail, bound_tail = tail(a * legs(cfg.EXP11_T_EVAL, x, k, R, lam, T)), tail(a * x)
        beyond = kind == "polynomial"
        # coordinates beyond n_max: vol_i -> 0, so L_i -> x - K e^{-r tau}; sum_{i>n_max} i^-p by the Hurwitz zeta function
        err_beyond = (1.0 - cfg.EXP11_MONEYNESS * np.exp(-R * (T - cfg.EXP11_T_EVAL))) * zeta(KINDS[kind], n_max + 1) if beyond else 0.0
        bound_beyond = zeta(KINDS[kind], n_max + 1) if beyond else 0.0
        for n in [n for n in cfg.EXP11_N_TRUNC_LIST if n < n_max]:
            table.append({"decay": kind, "N": n, "truncation_error": err_tail[n] + err_beyond, "bound": bound_tail[n] + bound_beyond})
    df = pd.DataFrame(table)
    df["error_over_bound"] = df["truncation_error"] / df["bound"]
    for kind in KINDS:
        sub = df[df["decay"] == kind]
        rows.append(metric_row(EXP, f"truncation_error_over_bound_max_{kind}", sub["error_over_bound"].max(), 1.0, 0.0,
                               "max over N of |V - V^N| / sum_(i>N) a_i x_i (<= 1 since 0 <= leg_i <= a_i x_i); tail beyond the stored coordinates by the Hurwitz zeta function"))
    poly = df[(df["decay"] == "polynomial") & (df["N"] >= 100)]
    rows.append(metric_row(EXP, "truncation_error_rate_polynomial", _slope(poly["N"].to_numpy(), poly["truncation_error"].to_numpy()), 0.1, -0.5,
                           "log-log slope of the truncation error in N for a_i = i^-1.5 (tail of the series ~ N^-1/2), N >= 100"))
    geo = df[(df["decay"] == "geometric") & (df["N"] <= 20)]
    slope = np.polyfit(geo["N"].to_numpy(), np.log(geo["truncation_error"].to_numpy()), 1)[0]
    rows.append(metric_row(EXP, "truncation_error_rate_geometric", slope, 0.1, -np.log(2.0),
                           "slope of log error against N for a_i = 2^-i (geometric decay), N <= 20"))
    return df


def check_pde(rows: list[dict], n_max: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Check 4: real-valued Black-Scholes equation (4.100), truncated forms (2.142) and (2.143), finite-difference step study."""
    n = cfg.EXP11_N_PDE
    steps_table = []
    for kind in KINDS:
        x, k, a, lam = _setup(n, kind)
        res = max(np.abs(np.sum(pde_residual_analytic(t, x, a, k, R, lam, T))) for t in cfg.EXP11_T_PDE)
        leg_res = max(np.max(np.abs(pde_residual_analytic(t, x, a, k, R, lam, T) / a)) for t in cfg.EXP11_T_PDE)
        rows.append(metric_row(EXP, f"pde_4_100_analytic_residual_{kind}", res, 1e-12, 0.0,
                               f"|d_tV + r D_xV[x] + 1/2 sum lam_i x_i^2 d_ii V - rV| for V^N, N = {n}, t in {cfg.EXP11_T_PDE}; d_t from (4.103)"))
        rows.append(metric_row(EXP, f"pde_4_100_per_leg_residual_{kind}", leg_res, 1e-12, 0.0, "max over legs of the 1-D Black-Scholes residual (rate r, vol sqrt(lam_i))"))
        fd = {s: max(abs(pde_residual_fd(t, x, a, k, R, lam, T, s, cfg.EXP11_FD_STEP_T_RATIO * s)) for t in cfg.EXP11_T_PDE)
              for s in cfg.EXP11_FD_STEPS_LIST}
        for s, v in fd.items():
            steps_table.append({"decay": kind, "step_sd": s, "step_t": cfg.EXP11_FD_STEP_T_RATIO * s, "fd_residual_max": v})
        s0 = cfg.EXP11_FD_STEP_SD
        rows.append(metric_row(EXP, f"pde_4_100_fd_residual_{kind}", max(abs(pde_residual_fd(t, x, a, k, R, lam, T, s0, cfg.EXP11_FD_STEP_T_RATIO * s0))
                                                                         for t in cfg.EXP11_T_PDE), 1e-5, 0.0,
                               f"central differences of the assembled V only, step {s0:g} (sd units), t in {cfg.EXP11_T_PDE}"))
        sub = [fd[s] for s in cfg.EXP11_FD_STEPS_LIST][:3]
        rows.append(metric_row(EXP, f"pde_4_100_fd_order_{kind}", _slope(np.array(cfg.EXP11_FD_STEPS_LIST[:3]), np.array(sub)), 0.3, 2.0,
                               "observed order of the finite-difference residual in the step (three largest steps)"))
    trunc_table = []
    for kind in KINDS:
        x, k, a, lam = _setup(n_max, kind)
        levels = [m for m in cfg.EXP11_N_TRUNC_LIST if m <= n_max]
        t = cfg.EXP11_T_EVAL
        r2142, r2143, tail = truncated_residuals(t, x, a, k, R, lam, T, levels)
        weights = np.concatenate([np.cumsum((a * x)[::-1])[::-1], [0.0]])
        bound = (R + np.sqrt(np.max(lam)) / (2.0 * np.sqrt(2.0 * np.pi * (T - t)))) * weights[levels]
        for i, m in enumerate(levels):
            trunc_table.append({"decay": kind, "N": m, "residual_2142": r2142[i], "residual_2143": r2143[i], "tail_expression": tail[i],
                                "bound_on_2143": bound[i]})
        rows.append(metric_row(EXP, f"pde_2_142_residual_{kind}", np.max(np.abs(r2142)), 1e-12, 0.0, f"residual of the N-dimensional equation (2.142), N in {levels[0]}..{levels[-1]}"))
        rows.append(metric_row(EXP, f"pde_2_143_residual_equals_tail_{kind}", np.max(np.abs(r2143 - tail)), 1e-12, 0.0,
                               "residual of (2.143) with the series cut at N equals sum_(i>N) a_i (d_t L_i - r L_i)"))
        resolved = bound > 1e-10
        ratio = np.max(np.abs(r2143[resolved]) / bound[resolved])
        rows.append(metric_row(EXP, f"pde_2_143_residual_below_tail_bound_{kind}", ratio, 1.0, 0.0,
                               "max over N with bound > 1e-10 (below, rounding of 1e-17 dominates) of |residual of (2.143)| / ((r + sqrt(lam_1)/(2 sqrt(2 pi tau))) sum_(i>N) a_i x_i)"))
    return pd.DataFrame(steps_table), pd.DataFrame(trunc_table)


def check_quantlib(rows: list[dict]) -> pd.DataFrame:
    """Check 5: legs L_i and the assembled price against ql.AnalyticEuropeanEngine (flat rate r, vol sqrt(lam_i), tau = days / 365)."""
    n = cfg.EXP11_N_QL_COORD
    table = []
    for kind in KINDS:
        x, k, a, lam = _setup(n, kind)
        for days in cfg.EXP11_QL_TAU_DAYS:
            ql_legs = np.array([quantlib_call(x[i], k[i], R, np.sqrt(lam[i]), days) for i in range(n)])
            t = T - days / 365.0
            table.append({"decay": kind, "days": days, "max_abs_leg_diff": float(np.max(np.abs(ql_legs - legs(t, x, k, R, lam, T)))),
                          "abs_price_diff": float(abs(np.sum(a * ql_legs) - value(t, x, a, k, R, lam, T)))})
    df = pd.DataFrame(table)
    rows.append(metric_row(EXP, "quantlib_leg_npv", df["max_abs_leg_diff"].max(), 1e-10, 0.0,
                           f"max |NPV_QuantLib - L_i| over {n} legs, maturities {cfg.EXP11_QL_TAU_DAYS} days, both decays"))
    rows.append(metric_row(EXP, "quantlib_assembled_price", df["abs_price_diff"].max(), 1e-10, 0.0, "|sum_i a_i NPV_i - V(t, x)|"))
    return df


def check_hedging(rows: list[dict], rng: np.random.Generator, steps_list: list[int], n_paths: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Checks 6 and 7: discrete delta hedge of Proposition 2.9, martingale property, truncated hedges for both decays of a."""
    n_c = cfg.EXP11_N_HEDGE_COORD
    n_trunc = cfg.EXP11_N_TRUNC_HEDGE
    assert n_trunc[-1] == n_c and cfg.EXP11_STEPS_TRUNC in steps_list
    hedge, trunc = [], []
    for kind in KINDS:
        x, k, a, lam = _setup(n_c, kind)
        leg0 = np.cumsum(a * legs(0.0, x, k, R, lam, T))
        out = {}
        for n in steps_list:
            mart_steps = [max(1, int(round(f * n))) for f in cfg.EXP11_MART_FRACTIONS]
            out[n] = simulate_hedge(x, a, k, R, lam, T, n, n_paths, rng, cfg.EXP11_HEDGE_CHUNK, n_trunc, mart_steps)
            o, v0 = out[n], float(out[n]["v0"])
            z_mart = (o["mart_mean"] - v0) / o["mart_se"]
            hedge.append({"decay": kind, "n_steps": n, "dt": T / n, "pnl_mean": o["pnl_mean"][-1], "pnl_se": o["pnl_se"][-1],
                          "pnl_mean_z": o["pnl_mean"][-1] / o["pnl_se"][-1], "pnl_std": o["pnl_std"][-1], "pnl_std_over_price": o["pnl_std"][-1] / v0,
                          "defect_rms": o["defect_rms"], "martingale_max_abs_z": float(np.max(np.abs(z_mart))), "price_V0": v0})
        h = pd.DataFrame([r for r in hedge if r["decay"] == kind])
        rows.append(metric_row(EXP, f"hedge_terminal_pnl_mean_z_max_{kind}", h["pnl_mean_z"].abs().max(), cfg.MC_Z, 0.0,
                               f"max over n of |mean(Pi_T - g(X_T))| / se, N = {n_c}, {n_paths} paths; mean is exactly 0 for the exact-Q recursion of Prop. 2.9"))
        rows.append(metric_row(EXP, f"hedge_terminal_pnl_std_slope_{kind}", _slope(h["n_steps"].to_numpy(), h["pnl_std"].to_numpy()), cfg.EXP11_HEDGE_SLOPE_TOL, -0.5,
                               "log-log slope of std(Pi_T - g(X_T)) in the number of rebalancing dates n (expected -1/2)"))
        rows.append(metric_row(EXP, f"hedge_self_financing_defect_order_{kind}", _slope(h["dt"].to_numpy(), h["defect_rms"].to_numpy()), 0.15, 1.0,
                               "log-log slope of the RMS per-step defect <phi,dX> + theta dbeta - dV (2.139) in dt; expected order 1 (Ito remainder (1/2) V_xx ((dX)^2 - lam x^2 dt) = O(dt))"))
        rows.append(metric_row(EXP, f"hedge_martingale_max_abs_z_{kind}", h["martingale_max_abs_z"].max(), cfg.MC_Z, 0.0,
                               f"max over n and t in {cfg.EXP11_MART_FRACTIONS} T of |mean(e^(-rt) V(t,X_t)) - V(0,x)| / se"))
        o = out[cfg.EXP11_STEPS_TRUNC]
        tail_price = leg0[-1] - leg0[np.asarray(n_trunc) - 1]
        z_bias = (o["pnl_mean"] + np.exp(R * T) * tail_price) / o["pnl_se"]
        for i, nt in enumerate(n_trunc):
            trunc.append({"decay": kind, "N": nt, "n_steps": cfg.EXP11_STEPS_TRUNC, "tail_price_V_minus_VN": tail_price[i],
                          "tail_bound_sum_a_x": float(np.sum(a[nt:] * x[nt:])), "pnl_mean": o["pnl_mean"][i],
                          "pnl_mean_expected": -np.exp(R * T) * tail_price[i], "pnl_mean_z": z_bias[i], "pnl_std": o["pnl_std"][i]})
        rows.append(metric_row(EXP, f"truncated_hedge_bias_z_max_{kind}", np.max(np.abs(z_bias)), cfg.MC_Z, 0.0,
                               f"hedging only the first N coordinates: mean P&L = -e^(rT) sum_(i>N) a_i L_i(0,x) (z-test, N in {n_trunc}, n = {cfg.EXP11_STEPS_TRUNC})"))
        rows.append(metric_row(EXP, f"truncated_hedge_std_ratio_{kind}", o["pnl_std"][-1] / o["pnl_std"][0], 0.5, 0.0,
                               f"std of the P&L hedging all {n_c} coordinates over std hedging only the first one (hedging more coordinates reduces the error)"))
    return pd.DataFrame(hedge), pd.DataFrame(trunc)


def _figures(trunc_err: pd.DataFrame, mc: pd.DataFrame, fd: pd.DataFrame, hedge: pd.DataFrame, trunc_h: pd.DataFrame) -> None:
    """Static convergence figures."""
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    for kind, marker in zip(KINDS, "os"):
        sub = trunc_err[(trunc_err["decay"] == kind) & (trunc_err["bound"] > 0)]
        ax[0, 0].loglog(sub["N"], sub["truncation_error"], marker + "-", label=f"|V - V^N|, {kind} a")
        ax[0, 0].loglog(sub["N"], sub["bound"], marker + ":", label=f"bound sum_(i>N) a_i x_i, {kind} a")
        f = fd[fd["decay"] == kind]
        ax[1, 0].loglog(f["step_sd"], f["fd_residual_max"], marker + "-", label=f"{kind} a")
    ax[0, 0].set(xlabel="truncation level N", ylabel="price truncation error", title="Series truncation (4.103)", ylim=(1e-18, 10))
    ax[0, 1].loglog(mc["n_paths"], mc["standard_error"], "o-", label="standard error")
    ax[0, 1].loglog(mc["n_paths"], mc["abs_error"], "s--", label="|MC - closed form|")
    ax[0, 1].loglog(mc["n_paths"], mc["standard_error"].iloc[0] * (mc["n_paths"] / mc["n_paths"].iloc[0]) ** -0.5, "k:", label="order 1/2")
    ax[0, 1].set(xlabel="Monte Carlo samples (antithetic)", ylabel="error of the price", title="Monte Carlo valuation (4.98)")
    f0 = fd[fd["decay"] == "geometric"]
    ax[1, 0].loglog(f0["step_sd"], f0["fd_residual_max"].iloc[0] * (f0["step_sd"] / f0["step_sd"].iloc[0]) ** 2, "k:", label="order 2")
    ax[1, 0].set(xlabel="finite-difference step (units of x sqrt(lam tau))", ylabel="max |residual of (4.100)|", title="PDE residual by finite differences")
    for kind, marker in zip(KINDS, "os"):
        h = hedge[hedge["decay"] == kind]
        ax[1, 1].loglog(h["n_steps"], h["pnl_std"], marker + "-", label=f"std of P&L, {kind} a")
        ax[1, 1].loglog(h["n_steps"], h["defect_rms"], marker + "--", label=f"RMS step defect, {kind} a")
    h = hedge[hedge["decay"] == "geometric"]
    ax[1, 1].loglog(h["n_steps"], h["pnl_std"].iloc[0] * (h["n_steps"] / h["n_steps"].iloc[0]) ** -0.5, "k:", label="order 1/2")
    ax[1, 1].loglog(h["n_steps"], h["defect_rms"].iloc[0] * (h["n_steps"] / h["n_steps"].iloc[0]) ** -1.0, "k-.", label="order 1")
    ax[1, 1].set(xlabel="rebalancing dates n", ylabel="P&L std / RMS defect", title="Discrete hedge (Prop. 2.9)")
    for a_ in ax.ravel():
        a_.legend(fontsize=7)
        a_.grid(True, which="both", alpha=0.3)
    save_figure(fig, "exp11_convergence")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for kind, marker in zip(KINDS, "os"):
        s = trunc_h[trunc_h["decay"] == kind]
        ax[0].semilogy(s["N"], s["pnl_std"], marker + "-", label=f"std of P&L, {kind} a")
        ax[0].semilogy(s["N"], s["tail_price_V_minus_VN"], marker + "--", label=f"price tail V - V^N, {kind} a")
        h = hedge[hedge["decay"] == kind]
        ax[1].errorbar(h["n_steps"], h["pnl_mean"], yerr=cfg.MC_Z * h["pnl_se"], fmt=marker + "-", capsize=3, label=f"mean P&L +- {cfg.MC_Z:g} se, {kind} a")
    ax[0].set(xlabel="hedged coordinates N", ylabel="P&L std / price tail", title="Truncation and decay of a", yscale="log")
    ax[1].set(xlabel="rebalancing dates n", ylabel="mean terminal P&L", title="Terminal replication error", xscale="log")
    ax[1].axhline(0.0, color="k", lw=0.8)
    for a_ in ax:
        a_.legend(fontsize=7)
        a_.grid(True, which="both", alpha=0.3)
    save_figure(fig, "exp11_hedging")


def run(full: bool = False, quick: bool = False) -> pd.DataFrame:
    """Run all checks of experiment 11 and return the metric table."""
    pick = lambda name: getattr(cfg, f"EXP11_{name}_QUICK" if quick else (f"EXP11_{name}_PAPER" if full else f"EXP11_{name}_RUN"))
    n_terms, n_max, n_mc, n_hedge = pick("N_PARTIAL"), pick("N_MAX"), pick("MC_PATHS"), pick("HEDGE_PATHS")
    steps = cfg.EXP11_HEDGE_STEPS_QUICK if quick else cfg.EXP11_HEDGE_STEPS
    rng = make_rng(offset=OFFSET)
    rows: list[dict] = []
    cond = check_condition(rows, n_terms)
    mc = check_monte_carlo(rows, rng, n_mc)
    trunc_err = check_truncation(rows, n_max)
    fd, trunc_pde = check_pde(rows, n_max)
    ql_df = check_quantlib(rows)
    hedge, trunc_h = check_hedging(rows, rng, steps, n_hedge)
    for df, name in ((cond, "condition_4_20"), (mc, "mc_convergence"), (trunc_err, "truncation_error"), (fd, "fd_step_study"),
                     (trunc_pde, "truncated_equations"), (ql_df, "quantlib"), (hedge, "hedging_convergence"), (trunc_h, "truncation_decay_hedge")):
        save_table(df, f"exp11_{name}")
    _figures(trunc_err, mc, fd, hedge, trunc_h)
    return save_metrics(rows, EXP)


if __name__ == "__main__":
    run_cli(lambda full: run(full), "Experiment 11: common-rate diagonal call options and the real-valued Black-Scholes equation")
