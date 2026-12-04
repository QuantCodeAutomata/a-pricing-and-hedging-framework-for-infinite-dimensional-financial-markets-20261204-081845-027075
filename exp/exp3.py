"""Experiment 3: exact replication with operator-valued strategies for strong solutions (Theorem 2.6)."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.generate_synthetic import cross_payoff_parameters, diagonal_market
from src import config, replication as rep
from src.common import make_rng, mean_se, metric_row, run_cli, save_figure, save_metrics, save_table

EXP = "exp3"


def _states(x0: np.ndarray, vol: float, n_times: int, per_time: int,
            rng: np.random.Generator) -> list[tuple[float, np.ndarray]]:
    """Sampled (time to maturity, states) pairs with log-normal scatter around x0."""
    taus = np.linspace(0.05, config.T_MATURITY, n_times)
    return [(float(tau), x0 * np.exp(vol * rng.standard_normal((per_time, x0.size)))) for tau in taus]


def _slope(xs: np.ndarray, ys: np.ndarray) -> float:
    """Log-log slope of ys against xs."""
    return float(np.polyfit(np.log(xs), np.log(ys), 1)[0])


def _identity_study(n: int, nodes: int, n_states: int, rng: np.random.Generator) -> dict[str, float]:
    """Machine-precision identities (2.86), (2.87), (2.79), the PDE (2.21) and projection vs min-Frobenius theta."""
    mkt, pay = diagonal_market(n, vol1=config.EXP3_VOL1), cross_payoff_parameters(n)
    grid = rep.gauss_hermite_grid(n, nodes)
    n_times = 10
    out: dict[str, float] = {"pde": 0.0, "offdiag": 1e9, "theta_gap": 0.0}
    for tau, x in _states(mkt["x0"], 0.2, n_times, max(n_states // n_times, 2), rng):
        g = rep.price_and_greeks(x, tau, mkt, pay, grid)
        h = rep.hedge_ratios(g, x, config.T_MATURITY - tau, mkt)
        for key, val in rep.identity_residuals(g, h, x, mkt).items():
            out[key] = max(out.get(key, 0.0), val)
        out["pde"] = max(out["pde"], float(np.abs(rep.pde_residual(x, tau, mkt, g)).max()))
        off = h["phi"] * (1.0 - np.eye(n))
        out["offdiag"] = min(out["offdiag"], float(np.linalg.norm(off) / np.linalg.norm(h["phi"])))
        for b in range(min(4, x.shape[0])):
            th = rep.theta_min_frobenius(h["B"], h["AB"], h["R"][b], h["Q"][b])
            out["theta_gap"] = max(out["theta_gap"], float(np.abs(th - h["theta"][b]).max()))
    return out


def _fd_study(n: int, nodes: int, rng: np.random.Generator) -> dict[str, float]:
    """Analytic D_xV, D^2_xV, d_tV (and the trace) against central finite differences of V."""
    mkt, pay = diagonal_market(n, vol1=config.EXP3_VOL1), cross_payoff_parameters(n)
    grid = rep.gauss_hermite_grid(n, nodes)
    x = mkt["x0"] * np.exp(0.2 * rng.standard_normal((10, n)))
    tau = 0.6
    g = rep.price_and_greeks(x, tau, mkt, pay, grid, full_hessian=True)
    f = rep.fd_greeks(x, tau, mkt, pay, grid, config.EXP3_FD_REL_STEP)
    return {"DV": float(np.abs(g["DV"] - f["DV"]).max()), "D2V": float(np.abs(g["D2V"] - f["D2V"]).max()),
            "dtV": float(np.abs(g["dtV"] - f["dtV"]).max()),
            "trace": float(np.abs(g["trace"] - rep.trace_from_hessian(x, f["D2V"], mkt["lam"])).max())}


def _node_table(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Quadrature convergence of the PDE residual (2.21) with the number of Gauss-Hermite nodes."""
    mkt, pay = diagonal_market(n, vol1=config.EXP3_VOL1), cross_payoff_parameters(n)
    x = mkt["x0"] * np.exp(0.2 * rng.standard_normal((12, n)))
    rows = []
    for nodes in (4, 6, 8, 10, 12, 14):
        g = rep.price_and_greeks(x, 0.8, mkt, pay, rep.gauss_hermite_grid(n, nodes))
        rows.append({"n_dims": n, "nodes": nodes,
                     "max_pde_residual": float(np.abs(rep.pde_residual(x, 0.8, mkt, g)).max())})
    return pd.DataFrame(rows)


def _dt_study(n: int, steps_list: list[int], paths: int, rng: np.random.Generator) -> tuple[pd.DataFrame, dict]:
    """Discrete self-financing error versus the number of rebalancing dates (Eq. (2.90)); returns the table and the
    simulation of the last step count (martingale samples)."""
    mkt, pay = diagonal_market(n, vol1=config.EXP3_VOL1), cross_payoff_parameters(n)
    grid = rep.gauss_hermite_grid(n, config.EXP3_GH_NODES)
    rows, last = [], {}
    for steps in steps_list:
        rec = tuple(int(round(steps * t)) for t in config.EXP3_MARTINGALE_TIMES)
        sim = rep.simulate_hedge(mkt["x0"], mkt, pay, grid, steps, paths, rng, config.T_MATURITY,
                                 config.EXP3_MC_BATCH, rec)
        err = sim["terminal_error"]
        nrm = np.linalg.norm(err, axis=1)
        q = np.quantile(nrm, [0.5, 0.9, 0.99])
        res = sim["residuals"]
        rows.append({"steps": steps, "dt": config.T_MATURITY / steps,
                     "rms_terminal_error": float(np.sqrt(np.mean(nrm**2))),
                     "sup_date_rms_error": float(sim["rms_by_step"].max()), "mean_error": float(err.mean()),
                     "std_error": float(err.std()), "q50_norm": q[0], "q90_norm": q[1], "q99_norm": q[2],
                     "max_identity_residual_2_86_2_87": max(res["theta_B_minus_R"], res["theta_AB_minus_Q"],
                                                            res["portfolio_2_87"])})
        last = sim
    return pd.DataFrame(rows), last


def _martingale(sim: dict) -> tuple[float, float]:
    """Largest z-statistics of E[S(-t)V(t,X_t)] = V_0 and of the conditional mean E[M_t - M_s | M_s] = 0."""
    keys = sorted(sim["martingale"])
    z_mean = 0.0
    for k in keys:
        m, se = mean_se(sim["martingale"][k])
        z_mean = max(z_mean, float(np.max(np.abs(m - sim["v0"]) / se)))
    z_cond = 0.0
    for s, t in zip(keys[:-1], keys[1:]):
        ms, mt = sim["martingale"][s], sim["martingale"][t]
        m, se = mean_se((mt - ms) * (ms - ms.mean(axis=0)))
        z_cond = max(z_cond, float(np.max(np.abs(m) / se)))
    return z_mean, z_cond


def _dimension_study(n_list: list[int], nodes_id: list[int], steps: int, paths: int, n_states: int,
                     rng: np.random.Generator) -> pd.DataFrame:
    """Hedging error and identity residuals versus the dimension N of H = R^N."""
    rows = []
    for n, nodes in zip(n_list, nodes_id):
        mkt, pay = diagonal_market(n, vol1=config.EXP3_VOL1), cross_payoff_parameters(n)
        sim = rep.simulate_hedge(mkt["x0"], mkt, pay, rep.gauss_hermite_grid(n, config.EXP3_GH_NODES), steps,
                                 paths, rng, config.T_MATURITY, config.EXP3_MC_BATCH)
        ident = _identity_study(n, nodes, n_states, rng)
        rows.append({"n_dims": n, "steps": steps,
                     "rms_terminal_error": float(np.sqrt(np.mean(np.sum(sim["terminal_error"] ** 2, axis=1)))),
                     "max_theta_B_minus_R": ident["theta_B_minus_R"], "max_portfolio_2_87": ident["portfolio_2_87"],
                     "max_admissibility_2_79": ident["admissibility_2_79"], "max_pde_residual": ident["pde"]})
    return pd.DataFrame(rows)


def _path_study(n: int, paths_list: list[int], rng: np.random.Generator) -> pd.DataFrame:
    """Monte Carlo error of E[S(-T)G(X_T)] = V_0 (Eq. (2.92) at t = T) versus the number of paths."""
    mkt, pay = diagonal_market(n, vol1=config.EXP3_VOL1), cross_payoff_parameters(n)
    v0 = rep.price_and_greeks(mkt["x0"][None], config.T_MATURITY, mkt, pay, rep.gauss_hermite_grid(n, 12))["V"][0]
    rows = []
    for p in paths_list:
        x = mkt["x0"] * np.exp((mkt["r"] - 0.5 * mkt["lam"]) * config.T_MATURITY
                               + np.sqrt(mkt["lam"] * config.T_MATURITY) * rng.standard_normal((p, n)))
        m, se = mean_se(np.exp(-mkt["r"] * config.T_MATURITY) * rep.payoff_value(x, pay))
        rows.append({"paths": p, "max_abs_error": float(np.abs(m - v0).max()), "max_standard_error": float(se.max()),
                     "max_z": float(np.max(np.abs(m - v0) / se))})
    return pd.DataFrame(rows)


def _plots(dt_tab: pd.DataFrame, dim_tab: pd.DataFrame, path_tab: pd.DataFrame, sim: dict, last_steps: int) -> None:
    """Convergence figure (dt, N, paths) and the terminal error distribution."""
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].loglog(dt_tab["dt"], dt_tab["rms_terminal_error"], "o-", label="terminal rms error")
    ax[0].loglog(dt_tab["dt"], dt_tab["sup_date_rms_error"], "s--", label="sup over dates")
    ax[0].loglog(dt_tab["dt"], dt_tab["rms_terminal_error"].iloc[-1] * np.sqrt(dt_tab["dt"] / dt_tab["dt"].iloc[-1]),
                 "k:", label="slope 1/2")
    ax[0].set(xlabel="rebalancing interval dt", ylabel="L2(Omega;H) error", title="Self-financing error (2.90)")
    ax[0].legend()
    ax[1].semilogy(dim_tab["n_dims"], dim_tab["rms_terminal_error"], "o-", label="hedging error (20 dates)")
    ax[1].semilogy(dim_tab["n_dims"], dim_tab["max_pde_residual"], "s-", label="PDE residual")
    ax[1].set(xlabel="dimension N", ylabel="error", title="Dimension study")
    ax[1].legend()
    ax[2].loglog(path_tab["paths"], path_tab["max_standard_error"], "o-", label="standard error")
    ax[2].loglog(path_tab["paths"], path_tab["max_abs_error"], "s", label="|mean - V_0|")
    ax[2].set(xlabel="paths", ylabel="Monte Carlo error", title="Martingale mean, S(-T)G(X_T)")
    ax[2].legend()
    save_figure(fig, "exp3_convergence")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(sim["terminal_error"].ravel(), bins=60, density=True)
    ax.set(xlabel="terminal replication error component", ylabel="density", title=f"Error distribution, {last_steps} dates")
    save_figure(fig, "exp3_error_distribution")


def run(full: bool = False, quick: bool = False) -> pd.DataFrame:
    """Run all verifications of Theorem 2.6 and write results/exp3_*.{csv,png}."""
    rng = make_rng(offset=3)
    n = config.EXP3_N_MAIN
    nodes_id = config.EXP3_GH_NODES_ID_LIST
    nodes_main = nodes_id[config.EXP3_N_LIST.index(n)]
    n_list = config.EXP3_N_LIST[:2] if quick else config.EXP3_N_LIST
    n_states = 40 if quick else config.EXP3_N_STATES
    steps_list = (config.EXP3_STEPS_LIST_QUICK if quick else
                  config.EXP3_STEPS_LIST_PAPER if full else config.EXP3_STEPS_LIST_RUN)
    paths = config.EXP3_PATHS_QUICK if quick else config.EXP3_PATHS_PAPER if full else config.EXP3_PATHS_RUN
    paths_list = config.EXP3_PATHS_LIST_RUN[:3] if quick else config.EXP3_PATHS_LIST_RUN
    rows: list[dict] = []

    mkt = diagonal_market(n, vol1=config.EXP3_VOL1)
    pay = cross_payoff_parameters(n)
    times = np.linspace(0.0, config.T_MATURITY, 11)
    ranks = [np.linalg.matrix_rank(np.stack(rep.bank_account(t, mkt["r"]), axis=1)) for t in times]
    grams = [float(rep.gram_determinant(*rep.bank_account(t, mkt["r"]))) for t in times]
    rows.append(metric_row(EXP, "rank [B_t, A B_t] (Assumption 2.2, non-constant r)", min(ranks), 0.0, 2.0,
                           f"min Gram determinant {min(grams):.3e} > 0"))
    rank_flat = np.linalg.matrix_rank(np.stack(rep.bank_account(0.5, np.full(n, 0.05)), axis=1))
    rows.append(metric_row(EXP, "negative control: rank [B_t, A B_t] for constant r", rank_flat, 0.0, 1.0,
                           "A e in span{e}: M_t is one-dimensional"))

    save_table(_node_table(n, rng), "exp3_quadrature_convergence")
    fd = _fd_study(n, nodes_main, rng)
    for key in ("DV", "D2V", "dtV", "trace"):
        rows.append(metric_row(EXP, f"analytic vs finite-difference {key}", fd[key], 1e-5, 0.0,
                               "central differences, relative step %.0e" % config.EXP3_FD_REL_STEP))

    ident = _identity_study(n, nodes_main, n_states, rng)
    rows.append(metric_row(EXP, "theta B_t - R_t (Eq. 2.86)", ident["theta_B_minus_R"], 1e-11, 0.0, "sampled (t, X_t)"))
    rows.append(metric_row(EXP, "theta A B_t - Q_t (Eq. 2.86)", ident["theta_AB_minus_Q"], 1e-11, 0.0,
                           "sampled (t, X_t)"))
    rows.append(metric_row(EXP, "V - phi X - theta B (Eq. 2.87)", ident["portfolio_2_87"], 1e-11, 0.0,
                           "sampled (t, X_t)"))
    rows.append(metric_row(EXP, "projection theta vs min-Frobenius lstsq theta", ident["theta_gap"], 1e-10, 0.0,
                           "theta~ P_M equals the minimum-norm solution"))
    rows.append(metric_row(EXP, "admissibility phi A X + theta A B - A V (Eq. 2.79)", ident["admissibility_2_79"],
                           1e-5, 0.0, "limited by Gauss-Hermite accuracy, see exp3_quadrature_convergence"))
    rows.append(metric_row(EXP, "pricing PDE residual (Eq. 2.21)", ident["pde"], 1e-5, 0.0,
                           "analytic d_tV, D_xV, Tr D^2V"))
    rows.append(metric_row(EXP, "D_xV is a genuine full matrix (min off-diagonal share > 0.05)",
                           float(ident["offdiag"] > 0.05), 0.0, 1.0, f"min share {ident['offdiag']:.3f}"))
    x_t = mkt["x0"] * np.exp(0.2 * rng.standard_normal((50, n)))
    rows.append(metric_row(EXP, "terminal replication phi_T X_T + theta_T B_T - G(X_T) (Eq. 2.91)",
                           rep.terminal_replication_error(x_t, mkt, pay, config.T_MATURITY), 1e-12, 0.0,
                           "R_T = G - DG x, Q_T from (2.21)"))

    dt_tab, sim = _dt_study(n, steps_list, paths, rng)
    save_table(dt_tab, "exp3_dt_convergence")
    err = dt_tab["rms_terminal_error"].to_numpy()
    rows.append(metric_row(EXP, "self-financing (Eq. 2.90): L2(Omega;H) terminal error log-log slope in dt",
                           _slope(dt_tab["dt"].to_numpy(), err), 0.2, 0.5,
                           f"observed strong rate of the discrete Ito sum; finest rms error {err[-1]:.4f}"))
    rows.append(metric_row(EXP, "terminal error decreases with dt (coarsest/finest ratio >= 1.5)",
                           float(err[0] / err[-1] >= 1.5), 0.0, 1.0, "ratio %.2f" % (err[0] / err[-1])))
    z_mean, z_cond = _martingale(sim)
    rows.append(metric_row(EXP, "martingale (2.92): max z of E[S(-t)V(t,X_t)] - V_0", z_mean, config.MC_Z, 0.0,
                           "all components and dates %s" % config.EXP3_MARTINGALE_TIMES))
    rows.append(metric_row(EXP, "martingale (2.92): max z of conditional mean E[(M_t - M_s)(M_s - E M_s)]", z_cond,
                           config.MC_Z, 0.0, "consecutive recorded dates"))

    dim_tab = _dimension_study(n_list, nodes_id[:len(n_list)], 20, max(paths // 4, 100), min(n_states, 60), rng)
    save_table(dim_tab, "exp3_dimension_study")
    rows.append(metric_row(EXP, "dimension study: max identity residual (2.87) over N", float(dim_tab["max_portfolio_2_87"].max()),
                           1e-11, 0.0, f"N in {n_list}"))
    path_tab = _path_study(n, paths_list, rng)
    save_table(path_tab, "exp3_path_study")
    rows.append(metric_row(EXP, "path study: MC standard error log-log slope in paths",
                           _slope(path_tab["paths"].to_numpy(), path_tab["max_standard_error"].to_numpy()), 0.1, -0.5,
                           "S(-T)G(X_T) mean vs V_0"))
    rows.append(metric_row(EXP, "path study: max z of E[S(-T)G(X_T)] - V_0", float(path_tab["max_z"].max()),
                           config.MC_Z, 0.0, ""))

    _plots(dt_tab, dim_tab, path_tab, sim, steps_list[-1])
    return save_metrics(rows, EXP)


if __name__ == "__main__":
    run_cli(lambda full: run(full), "Experiment 3: exact replication with operator-valued strategies (Theorem 2.6)")
