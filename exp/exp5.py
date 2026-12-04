"""exp5: real-valued claims with A = rI (Section 2.2): flow identity (2.120), pricing PDE (2.122), self-financing delta
hedging (Proposition 2.9, (2.135)-(2.140))."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from data.generate_synthetic import claim_functionals, commutative_market, general_market, quadratic_claim
from src import config, hilbert_sde as hs
from src.common import make_rng, mean_se, metric_row, run_cli, save_figure, save_metrics, save_table

NAME = "exp5"


def _slope(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def _claim(n_assets: int) -> tuple:
    """(a, strike, weight, scale) of the smooth softplus claim."""
    return (claim_functionals(n_assets), np.array(config.EXP5_CLAIM_STRIKES), np.array(config.EXP5_CLAIM_WEIGHTS),
            config.EXP5_CLAIM_SCALE)


def _cmat(market: dict) -> np.ndarray:
    """Factor matrix C of the commutative market B(x)u = x * (C u)."""
    return np.einsum("iij->ij", market["Gamma"])


def _points(x0: np.ndarray, rng: np.random.Generator, dt: float) -> list[tuple[int, np.ndarray]]:
    """(tau-step, x) test points: every tau with x0 and perturbed states."""
    pts = []
    for tau in config.EXP5_TAUS:
        for k in range(config.EXP5_N_STATES):
            x = x0 if k == 0 else x0 * np.exp(0.2 * rng.standard_normal(x0.size))
            pts.append((int(round(tau / dt)), x))
    return pts


def flow_rows(rng: np.random.Generator) -> list[dict]:
    """Flow identity X^{B(x)e_k}_t = B(X^x_t) e_k (2.120) and linearity of the solution in the initial condition."""
    n, m_dim, steps, rate = config.EXP5_N_ASSETS, config.EXP5_N_NOISE, 64, config.EXP5_RATE
    rvec = np.full(n, rate)
    rows = []
    for label, mk in (("commutative", commutative_market(n, m_dim)), ("general", general_market(n, m_dim))):
        x = mk["x0"] * np.exp(0.2 * rng.standard_normal(n))
        dw = hs.noise_increments(rng, 200, steps, mk["lam"], 1.0 / steps)
        y = hs.flow_matrix(dw, rvec, mk["b"], mk["Gamma"], 1.0)
        direct = hs.integrate(dw, x, rvec, mk["b"], mk["Gamma"], 1.0)["x"]
        xt = y @ x
        lhs = np.einsum("pai,ik->pak", y, hs.b_matrices(x, mk["b"], mk["Gamma"]))
        rhs = hs.b_matrices(xt, mk["b"], mk["Gamma"])
        viol = float(np.abs(lhs - rhs).max() / np.abs(rhs).max())
        rows.append(metric_row(NAME, f"linearity_X^x=Y_x_{label}", np.abs(xt - direct).max() / np.abs(direct).max(), 1e-12, 0.0,
                               "solution of the linear SDE is linear in the initial condition (same noise and scheme)"))
        if label == "commutative":
            rows.append(metric_row(NAME, "flow_identity_2.120_commutative", viol, 1e-12, 0.0,
                                   "max |X^{B(x)e_k}_T - B(X^x_T)e_k| / max |B(X^x_T)e_k|, 64 Euler steps, 200 paths"))
            continue
        dw1 = hs.noise_increments(rng, 50, 1, mk["lam"], 0.05)
        y1 = hs.flow_matrix(dw1, rvec, mk["b"], mk["Gamma"], 0.05)
        diff = np.einsum("pai,ik->pak", y1, hs.b_matrices(x, mk["b"], mk["Gamma"])) - hs.b_matrices(y1 @ x, mk["b"], mk["Gamma"])
        # B(B(x)dW)e_k - B(B(x)e_k)dW: first-order commutator, zero iff B(B(x)u)v is symmetric in (u, v)
        bx = hs.b_matrices(x, mk["b"], mk["Gamma"])
        pred = np.stack([hs.apply_b(hs.apply_b(x, dw1[:, 0, :], mk["b"], mk["Gamma"]), np.eye(m_dim)[k], mk["b"], mk["Gamma"])
                         - hs.apply_b(bx[:, k], dw1[:, 0, :], mk["b"], mk["Gamma"]) for k in range(m_dim)], axis=-1)
        rows.append(metric_row(NAME, "flow_identity_2.120_general_one_step_equals_commutator", np.abs(diff + pred).max(), 1e-13, 0.0,
                               "violation of (2.120) after one step equals -(B(B(x)dW)e_k - B(B(x)e_k)dW)"))
        rows.append(metric_row(NAME, "flow_identity_2.120_general_violated", float(viol > 1e-3), 0.0, 1.0,
                               f"(2.120) fails for non-commuting B: relative violation after T=1 is {viol:.3f}; it needs B(B(x)u)v = B(B(x)v)u"))
    return rows


def _mc_points(mk: dict, pts: list, n_paths: int, rng: np.random.Generator) -> list[dict]:
    """PDE terms and D_xV by tangent flows and common random numbers for the smooth claim."""
    return hs.pde_residual_mc(rng, n_paths, config.EXP5_CHUNK, config.EXP5_N_STEPS_MC, 0.95, config.EXP5_RATE, mk["b"],
                              mk["Gamma"], mk["lam"], _claim(mk["x0"].size), pts, config.EXP5_FD_STEPS)


def pde_mc_rows(mk: dict, pts: list, res: list[dict], label: str) -> tuple[list[dict], pd.DataFrame]:
    """Residual of (2.122) with MC standard errors; table with every term."""
    table = []
    for (step, x), o in zip(pts, res):
        table.append({"market": label, "tau": step * 0.95 / config.EXP5_N_STEPS_MC} |
                     {f"{k}": v for k, v in o["mean"].items()} | {f"se_{k}": v for k, v in o["se"].items()})
    df = pd.DataFrame(table)
    size = df[["dt_V", "r_Dx_x", "half_trace", "minus_rV"]].abs().sum(axis=1)
    z = (df["residual"].abs() / df["se_residual"])
    rel = (df["residual"].abs() / size)
    rows = [metric_row(NAME, f"pde_2.122_residual_max_z_{label}", z.max(), config.MC_Z, 0.0,
                       f"residual over MC standard error at {len(df)} (t,x) points; max |residual|/sum|terms| = {rel.max():.3f}, "
                       f"largest term ratio se/sum|terms| = {(df['se_residual'] / size).max():.3f}")]
    return rows, df


def value_rows(mk: dict, pts: list, res: list[dict], label: str, rng: np.random.Generator, n_paths: int) -> list[dict]:
    """V and D_xV by MC vs independent computations: Gauss-Hermite (commutative) or antithetic MC / exact quadratic (general)."""
    rate, n = config.EXP5_RATE, mk["x0"].size
    rows = []
    claim = _claim(n)
    if label == "commutative":
        nodes, wts = hs.gauss_hermite_nodes(mk["lam"].size, config.EXP5_N_NODES)
        zv, zg = [], []
        for (step, x), o in zip(pts, res):
            v, g = hs.gauss_hermite_value(step * 0.95 / config.EXP5_N_STEPS_MC, x[None], rate, _cmat(mk), mk["lam"], nodes, wts, *claim)
            zv.append(abs(o["mean"]["V"] - v[0]) / o["se"]["V"])
            zg.append(np.max(np.abs(o["grad"] - g[0]) / o["grad_se"]))
        rows += [metric_row(NAME, "V_mc_vs_gauss_hermite_max_z", max(zv), config.MC_Z, 0.0, "Euler MC vs Gauss-Hermite price (2.118), 6 points"),
                 metric_row(NAME, "DxV_tangent_flow_vs_gauss_hermite_max_z", max(zg), config.MC_Z, 0.0, "pathwise D_xV = e^{-r tau} E[G'(X) Y] vs quadrature, all components")]
        return rows
    step, x = pts[2]
    tau, n_steps = step * 0.95 / config.EXP5_N_STEPS_MC, step
    dw = hs.noise_increments(rng, n_paths // 2, n_steps, mk["lam"], tau / n_steps)
    rv = np.full(n, rate)
    anti = 0.5 * sum(softplus_value(hs.integrate(s * dw, x, rv, mk["b"], mk["Gamma"], tau)["x"], claim) for s in (1.0, -1.0))
    est, se = mean_se(np.exp(-rate * tau) * anti)
    ref = res[2]
    rows.append(metric_row(NAME, "V_antithetic_vs_plain_mc_z", abs(est - ref["mean"]["V"]) / np.hypot(se, ref["se"]["V"]), config.MC_Z, 0.0,
                           f"antithetic estimator {est:.5f}+-{se:.5f} vs plain {ref['mean']['V']:.5f}+-{ref['se']['V']:.5f} (independent noise)"))
    return rows


def softplus_value(x: np.ndarray, claim: tuple) -> np.ndarray:
    """Claim value G(x) for batched x."""
    return hs.softplus_claim(x, *claim)[0]


def exact_pde_rows(pts: list, mk_general: dict, mk_comm: dict) -> list[dict]:
    """Deterministic residuals of (2.122): exact quadratic price (general market) and Gauss-Hermite price (commutative market)."""
    rate, dt = config.EXP5_RATE, 0.95 / config.EXP5_N_STEPS_MC
    rows = []
    p, q, c = quadratic_claim(mk_general["x0"].size)
    gen = hs.second_moment_generator(mk_general["b"], mk_general["Gamma"], mk_general["lam"])
    h = 1e-3
    res, size = [], []
    for step, x in pts:
        tau = step * dt
        v, g, hess = hs.quadratic_value(tau, x, p, q, c, rate, gen)
        v_p, v_m = hs.quadratic_value(tau + h, x, p, q, c, rate, gen)[0], hs.quadratic_value(tau - h, x, p, q, c, rate, gen)[0]
        terms = np.array([-(v_p - v_m) / (2 * h), rate * g @ x, 0.5 * hs.trace_term(hess, x, mk_general["b"], mk_general["Gamma"], mk_general["lam"]), -rate * v])
        res.append(terms.sum())
        size.append(np.abs(terms).sum())
    rows.append(metric_row(NAME, "pde_2.122_residual_exact_quadratic_general", np.max(np.abs(res)), 1e-6, 0.0,
                           f"exact V by second-moment propagation, general non-commuting B; max residual / sum|terms| = {np.max(np.abs(res) / np.array(size)):.1e}"))
    nodes, wts = hs.gauss_hermite_nodes(mk_comm["lam"].size, 9)
    claim, cm = _claim(mk_comm["x0"].size), _cmat(mk_comm)
    h = 0.01
    res, size, herr = [], [], []
    for step, x in pts:
        tau = step * dt
        v, g, hess = hs.gauss_hermite_value(tau, x[None], rate, cm, mk_comm["lam"], nodes, wts, *claim, hessian=True)
        v_p = hs.gauss_hermite_value(tau + h, x[None], rate, cm, mk_comm["lam"], nodes, wts, *claim)[0]
        v_m = hs.gauss_hermite_value(tau - h, x[None], rate, cm, mk_comm["lam"], nodes, wts, *claim)[0]
        terms = np.array([-(v_p[0] - v_m[0]) / (2 * h), rate * g[0] @ x, 0.5 * hs.trace_term(hess[0], x, mk_comm["b"], mk_comm["Gamma"], mk_comm["lam"]), -rate * v[0]])
        res.append(terms.sum())
        size.append(np.abs(terms).sum())
        eps = 1e-3
        fd = np.stack([(hs.gauss_hermite_value(tau, (x + eps * e)[None], rate, cm, mk_comm["lam"], nodes, wts, *claim)[1][0]
                        - hs.gauss_hermite_value(tau, (x - eps * e)[None], rate, cm, mk_comm["lam"], nodes, wts, *claim)[1][0]) / (2 * eps)
                       for e in np.eye(x.size)], axis=1)
        herr.append(np.abs(fd - hess[0]).max())
    rows.append(metric_row(NAME, "pde_2.122_residual_gauss_hermite_softplus_commutative", np.max(np.abs(res)), 1e-4, 0.0,
                           f"max residual / sum|terms| = {np.max(np.abs(res) / np.array(size)):.1e}; central-difference step h=0.01 in t limits accuracy"))
    rows.append(metric_row(NAME, "hessian_gauss_hermite_vs_finite_difference_of_DxV", np.max(herr), 1e-5, 0.0,
                           "D^2_xV from the quadrature formula vs central difference of D_xV in x"))
    return rows


def quadratic_tangent_rows(mk: dict, rng: np.random.Generator, n_paths: int) -> list[dict]:
    """V and D_xV by tangent flows (general non-commuting market) vs the exact quadratic-claim values."""
    rate, n = config.EXP5_RATE, mk["x0"].size
    p, q, c = quadratic_claim(n)
    gen = hs.second_moment_generator(mk["b"], mk["Gamma"], mk["lam"])
    tau, steps, x = 0.5, 100, mk["x0"]
    v_ex, g_ex, _ = hs.quadratic_value(tau, x, p, q, c, rate, gen)
    vs, gs, done = [], [], 0
    while done < n_paths:
        m = min(config.EXP5_CHUNK, n_paths - done)
        y = hs.flow_matrix(hs.noise_increments(rng, m, steps, mk["lam"], tau / steps), np.full(n, rate), mk["b"], mk["Gamma"], tau)
        xt = y @ x
        vs.append(np.exp(-rate * tau) * (0.5 * np.einsum("pi,ij,pj->p", xt, p, xt) + xt @ q + c))
        gs.append(np.exp(-rate * tau) * np.einsum("pai,pa->pi", y, xt @ p + q))
        done += m
    vs, gs = np.concatenate(vs), np.concatenate(gs)
    v_mu, v_se = mean_se(vs)
    g_mu, g_se = mean_se(gs)
    return [metric_row(NAME, "V_mc_vs_exact_quadratic_general_z", abs(v_mu - v_ex) / v_se, config.MC_Z, 0.0, "(2.118), non-commuting B"),
            metric_row(NAME, "DxV_tangent_flow_vs_exact_quadratic_general_max_z", np.max(np.abs(g_mu - g_ex) / g_se), config.MC_Z, 0.0,
                       "D_xV[h] = e^{-r tau} E[G'(X) D_xX h] with tangent flows, all components")]


def hedge_study(label: str, paths: np.ndarray, v: np.ndarray, delta: np.ndarray, payoff: np.ndarray, rebalance: tuple[int, ...],
                n_fine: int) -> tuple[list[dict], pd.DataFrame]:
    """Terminal replication error, self-financing defect (2.139) and martingale property (2.135) of the delta hedge."""
    rate = config.EXP5_RATE
    rows, table = [], []
    for n_reb in rebalance:
        out = hs.hedge_portfolio(paths, v, delta, payoff, rate, n_fine // n_reb, config.T_MATURITY)
        mu, se = mean_se(out["pnl"])
        table.append({"claim": label, "n_rebalance": n_reb, "dt": 1.0 / n_reb, "pnl_mean": mu, "pnl_se": se,
                      "pnl_std": float(out["pnl"].std(ddof=1)), "defect_rms_per_interval": float(np.sqrt(np.mean(out["defect"]**2)))})
    df = pd.DataFrame(table)
    z = (df["pnl_mean"].abs() / df["pnl_se"]).max()
    rows.append(metric_row(NAME, f"hedge_{label}_pnl_mean_max_z", z, config.MC_Z, 0.0, f"E[Pi_T - G(X_T)] = 0 for every rebalancing frequency; V_0 = {v[0, 0]:.4f}"))
    rows.append(metric_row(NAME, f"hedge_{label}_pnl_std_decreasing", float(np.sum(np.diff(df["pnl_std"].to_numpy()) > 0)), 0.0, 0.0,
                           "std of the terminal replication error decreases as the number of rebalancing dates doubles"))
    rows.append(metric_row(NAME, f"hedge_{label}_pnl_std_rate", _slope(df["dt"].to_numpy(), df["pnl_std"].to_numpy()), 0.15, 0.5,
                           f"log-log slope of std(P&L) vs rebalancing step; std at {df['n_rebalance'].iloc[0]} dates = {df['pnl_std'].iloc[0]:.4f}, "
                           f"at {df['n_rebalance'].iloc[-1]} dates = {df['pnl_std'].iloc[-1]:.5f}"))
    rows.append(metric_row(NAME, f"hedge_{label}_self_financing_defect_rate", _slope(df["dt"].to_numpy(), df["defect_rms_per_interval"].to_numpy()), 0.15, 1.0,
                           "RMS over paths and dates of <phi,dX> + theta d beta - dV (2.139) vs rebalancing step"))
    disc = np.exp(-rate * np.linspace(0.0, 1.0, n_fine + 1))
    dv = v * disc
    cols = [n_fine // 4, n_fine // 2, 3 * n_fine // 4, n_fine]
    zt = max(abs(dv[:, i].mean() - v[0, 0]) / (dv[:, i].std(ddof=1) / np.sqrt(len(dv))) for i in cols)
    rows.append(metric_row(NAME, f"martingale_2.135_{label}_E[e^-rt V_t]_max_z", zt, config.MC_Z, 0.0, "E^Q[e^{-rt}V(t,X_t)] = V(0,x) at t = 1/4, 1/2, 3/4, 1"))
    zs, zi = hs.regression_z_scores(dv[:, n_fine // 4], dv[:, 3 * n_fine // 4])
    rows.append(metric_row(NAME, f"martingale_2.135_{label}_conditional_slope_z", abs(zs), config.MC_Z, 0.0, "regression of e^{-rt}V_t at t=3/4 on its value at t=1/4: slope 1"))
    rows.append(metric_row(NAME, f"martingale_2.135_{label}_conditional_intercept_z", abs(zi), config.MC_Z, 0.0, "same regression: intercept 0"))
    rows.append(metric_row(NAME, f"martingale_2.135_{label}_conditional_bins_z", hs.binned_martingale_z(dv[:, n_fine // 4], dv[:, 3 * n_fine // 4]), config.MC_Z, 0.0,
                           "mean of the increment over 5 quantile bins of e^{-rt}V_t at t=1/4"))
    return rows, df


def _path_values(value_fn, paths: np.ndarray, n_fine: int) -> tuple[np.ndarray, np.ndarray]:
    """V(t_i, X_i) and D_xV(t_i, X_i) along the paths (P, n+1, N); value_fn(tau, x) -> (V, D_xV)."""
    v = np.empty(paths.shape[:2])
    delta = np.empty(paths.shape)
    for i in range(n_fine + 1):
        v[:, i], delta[:, i, :] = value_fn(config.T_MATURITY * (1.0 - i / n_fine), paths[:, i, :])
    return v, delta


def hedging_rows(rng: np.random.Generator, n_quad: int, n_gh: int, n_fine: int, rebalance: tuple[int, ...]) -> tuple[list[dict], pd.DataFrame]:
    """Delta hedging in the commutative market (exact paths): exactly priced quadratic claim and smooth bounded claim."""
    n, rate = config.EXP5_N_ASSETS, config.EXP5_RATE
    mk = commutative_market(n, config.EXP5_N_NOISE)
    cm = _cmat(mk)
    p, q, c = quadratic_claim(n)
    gen = hs.second_moment_generator(mk["b"], mk["Gamma"], mk["lam"])
    paths = hs.commutative_paths(rng, n_quad, n_fine, mk["x0"], rate, cm, mk["lam"], config.T_MATURITY)
    v, delta = _path_values(lambda tau, x: hs.quadratic_value(tau, x, p, q, c, rate, gen)[:2], paths, n_fine)
    payoff = 0.5 * np.einsum("pi,ij,pj->p", paths[:, -1], p, paths[:, -1]) + paths[:, -1] @ q + c
    rows, df_q = hedge_study("quadratic", paths, v, delta, payoff, rebalance, n_fine)
    nodes, wts = hs.gauss_hermite_nodes(mk["lam"].size, config.EXP5_N_NODES)
    claim = _claim(n)
    paths = hs.commutative_paths(rng, n_gh, n_fine, mk["x0"], rate, cm, mk["lam"], config.T_MATURITY)
    v, delta = _path_values(lambda tau, x: hs.gauss_hermite_value(tau, x, rate, cm, mk["lam"], nodes, wts, *claim)[:2], paths, n_fine)
    payoff = hs.softplus_claim(paths[:, -1], *claim)[0]
    rows_g, df_g = hedge_study("softplus", paths, v, delta, payoff, rebalance, n_fine)
    return rows + rows_g, pd.concat([df_q, df_g], ignore_index=True)


def _figures(pde: pd.DataFrame, hedge: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for label, sub in pde.groupby("market"):
        idx = np.arange(len(sub))
        axes[0].errorbar(idx, sub["residual"], yerr=config.MC_Z * sub["se_residual"], fmt="o", capsize=3, label=f"{label} market")
    axes[0].axhline(0.0, color="k", lw=0.8)
    axes[0].set_xlabel("test point (t, x)"); axes[0].set_ylabel("PDE (2.122) residual"); axes[0].set_title("residual +- 4 s.e.")
    axes[0].legend(fontsize=8)
    sub = pde[pde["market"] == "general"]
    width = 0.2
    for j, col in enumerate(["dt_V", "r_Dx_x", "half_trace", "minus_rV"]):
        axes[1].bar(np.arange(len(sub)) + j * width, sub[col], width, label=col)
    axes[1].set_xlabel("test point (t, x)"); axes[1].set_ylabel("value of the PDE term"); axes[1].set_title("terms of (2.122), general market")
    axes[1].legend(fontsize=7)
    save_figure(fig, "exp5_pde_residual")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for label, sub in hedge.groupby("claim"):
        axes[0].loglog(sub["dt"], sub["pnl_std"], "o-", label=f"{label} claim")
        axes[1].loglog(sub["dt"], sub["defect_rms_per_interval"], "o-", label=f"{label} claim")
    first = hedge.iloc[0]
    axes[0].loglog(hedge["dt"].unique(), first["pnl_std"] * (hedge["dt"].unique() / first["dt"])**0.5, "k--", label="slope 1/2")
    axes[1].loglog(hedge["dt"].unique(), first["defect_rms_per_interval"] * (hedge["dt"].unique() / first["dt"]), "k--", label="slope 1")
    axes[0].set_xlabel("rebalancing step dt"); axes[0].set_ylabel("std of terminal replication error"); axes[0].set_title("delta hedge: terminal error")
    axes[1].set_xlabel("rebalancing step dt"); axes[1].set_ylabel("RMS of <phi,dX>+theta d beta - dV"); axes[1].set_title("self-financing defect (2.139)")
    axes[0].legend(fontsize=8); axes[1].legend(fontsize=8)
    save_figure(fig, "exp5_hedging")


def run(full: bool = False, quick: bool = False) -> pd.DataFrame:
    """Run all exp5 checks; returns the metric table."""
    rng = make_rng(offset=5)
    n, m_dim = config.EXP5_N_ASSETS, config.EXP5_N_NOISE
    if quick:
        n_mc, n_quad, n_gh = config.EXP5_N_PATHS_QUICK, config.EXP5_N_PATHS_HEDGE_QUAD_QUICK, config.EXP5_N_PATHS_HEDGE_GH_QUICK
        n_fine, rebalance = config.EXP5_N_FINE_QUICK, config.EXP5_REBALANCE_STEPS_QUICK
    else:
        n_mc = config.EXP5_N_PATHS_PAPER if full else config.EXP5_N_PATHS_RUN
        n_quad = config.EXP5_N_PATHS_HEDGE_QUAD_PAPER if full else config.EXP5_N_PATHS_HEDGE_QUAD_RUN
        n_gh = config.EXP5_N_PATHS_HEDGE_GH_PAPER if full else config.EXP5_N_PATHS_HEDGE_GH_RUN
        n_fine, rebalance = config.EXP5_N_FINE, config.EXP5_REBALANCE_STEPS
    mk_g, mk_c = general_market(n, m_dim), commutative_market(n, m_dim)
    dt = 0.95 / config.EXP5_N_STEPS_MC
    pts = _points(mk_g["x0"], rng, dt)
    rows = flow_rows(rng)
    tables = []
    for label, mk in (("general", mk_g), ("commutative", mk_c)):
        res = _mc_points(mk, pts, n_mc, rng)
        r_rows, df = pde_mc_rows(mk, pts, res, label)
        rows += r_rows + value_rows(mk, pts, res, label, rng, n_mc)
        tables.append(df)
    rows += exact_pde_rows(pts, mk_g, mk_c) + quadratic_tangent_rows(mk_g, rng, n_mc // 2)
    h_rows, hedge = hedging_rows(rng, n_quad, n_gh, n_fine, rebalance)
    rows += h_rows
    pde = pd.concat(tables, ignore_index=True)
    save_table(pde, "exp5_pde_terms")
    save_table(hedge, "exp5_hedging_convergence")
    _figures(pde, hedge)
    return save_metrics(rows, NAME)


if __name__ == "__main__":
    run_cli(lambda full: run(full), "exp5: A = rI, pricing PDE and self-financing delta hedging")
