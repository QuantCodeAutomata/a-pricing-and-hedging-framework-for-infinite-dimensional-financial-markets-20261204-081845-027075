"""Experiment 4: exact replication for mild solutions via the Hilbert-valued Clark-Ocone formula (Theorem 2.7)."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.generate_synthetic import diagonal_market, diagonal_payoff_parameters
from src import config, malliavin_diag as md
from src.common import make_rng, mean_se, metric_row, run_cli, save_figure, save_metrics, save_table

EXP = "exp4"


def _market(n: int) -> tuple[dict, dict]:
    """Diagonal market and coordinatewise payoff parameters with N = n coordinates."""
    mkt = diagonal_market(n, vol1=config.EXP4_VOL1)
    return mkt, diagonal_payoff_parameters(n, config.EXP4_MONEYNESS, config.EXP4_GAIN)


def _slope(xs, ys) -> float:
    """Log-log slope of ys against xs."""
    return float(np.polyfit(np.log(np.asarray(xs, dtype=float)), np.log(np.asarray(ys, dtype=float)), 1)[0])


def _flow_study(mkt: dict, n_paths: int, rng: np.random.Generator, steps_list: list[int]) -> pd.DataFrame:
    """Restart of the mild equation (2.102) from B(X_s) f_j versus the closed form D_s X_T(f_j), per scheme."""
    s, rows = config.EXP4_FLOW_START, []
    x_s = mkt["x0"] * np.exp((mkt["r"] - 0.5 * mkt["lam"]) * s + np.sqrt(mkt["lam"] * s) * rng.standard_normal((n_paths, mkt["lam"].size)))
    for m in steps_list:
        dt = (config.T_MATURITY - s) / m
        db = np.sqrt(dt) * rng.standard_normal((n_paths, m, mkt["lam"].size))
        rows.append({"steps": m, "dt": dt, **{f"error_{sch}": md.flow_identity_error(x_s, db, mkt, dt, sch)
                                              for sch in ("exact", "euler", "milstein")}})
    return pd.DataFrame(rows)


def _cm_study(mkt: dict, n_paths: int, rng: np.random.Generator) -> pd.DataFrame:
    """Pathwise derivative along the Cameron-Martin shift eps u 1_[s, s+h] (eps = 1) as h -> 0."""
    steps = config.EXP4_CM_BASE_STEPS
    dt = (config.T_MATURITY - config.EXP4_FLOW_START) / steps
    db = np.sqrt(dt) * rng.standard_normal((n_paths, steps, mkt["lam"].size))
    x_s = np.tile(mkt["x0"], (n_paths, 1))
    return pd.DataFrame([{"window": w, "h": w * dt, "relative_error": md.cameron_martin_error(x_s, db, mkt, dt, w, 1.0)}
                         for w in config.EXP4_CM_WINDOWS])


def _regression_study(mkt: dict, pay: dict, n_paths: int, rng: np.random.Generator) -> tuple[pd.DataFrame, dict]:
    """Clark-Ocone integrand Z_s: regression of the pathwise Malliavin derivative versus the closed form."""
    n = mkt["lam"].size
    coords = sorted({0, 1, 2, n - 1})
    rows, curves = [], {}
    for s in config.EXP4_REGRESSION_TIMES + [config.EXP4_REGRESSION_TIME_LATE]:
        for j in coords:
            out = md.regress_z(s, j, mkt, pay, n_paths, config.EXP4_REGRESSION_STEPS, rng, config.T_MATURITY,
                               degree=config.EXP4_REGRESSION_DEGREE)
            rows.append({"s": s, "coordinate": j, "payoff": "call" if pay["is_call"][j] else "smooth",
                         "accepted": s in config.EXP4_REGRESSION_TIMES, "max_z": out["max_z"], "relative_l2": out["rel_l2"]})
            if s == config.EXP4_REGRESSION_TIMES[-1]:
                curves[j] = out
    return pd.DataFrame(rows), curves


def _key_identity(mkt: dict, pay: dict, n_states: int, rng: np.random.Generator) -> tuple[float, float]:
    """Largest violation of (2.98) over sampled (s, X_s), and |delta - pathwise delta| on the smooth coordinates."""
    n = mkt["lam"].size
    worst, worst_delta = 0.0, 0.0
    smooth = ~pay["is_call"]
    for tau in rng.uniform(0.05, config.T_MATURITY, 10):
        x = np.exp(0.25 * rng.standard_normal((max(n_states // 10, 2), n)))
        worst = max(worst, float(np.abs(md.key_identity_residual(x, float(tau), mkt, pay)).max()))
        d1, d2 = md.delta(x, float(tau), mkt, pay), md.delta_pathwise(x, float(tau), mkt, pay)
        worst_delta = max(worst_delta, float(np.abs(d1 - d2)[:, smooth].max()))
    return worst, worst_delta


def _dt_study(mkt: dict, pay: dict, steps_list: list[int], paths: int, rng: np.random.Generator) -> tuple[pd.DataFrame, dict]:
    """Discrete mild portfolio (2.105) versus V(t_k, X_k) and G(X_T) as the rebalancing interval shrinks."""
    rows, last = [], {}
    for steps in steps_list:
        rec = tuple(int(round(steps * t)) for t in config.EXP4_MARTINGALE_TIMES)
        sim = md.simulate_mild(mkt, pay, steps, paths, rng, config.T_MATURITY, config.EXP4_BATCH, rec)
        err = sim["terminal_error"]
        nrm = np.linalg.norm(err, axis=1)
        q = np.quantile(nrm, [0.5, 0.9, 0.99])
        rows.append({"steps": steps, "dt": config.T_MATURITY / steps, "rms_terminal_error": float(np.sqrt(np.mean(nrm**2))),
                     "sup_date_rms_error": float(sim["rms_by_step"].max()), "mean_error": float(err.mean()),
                     "std_error": float(err.std()), "q50_norm": q[0], "q90_norm": q[1], "q99_norm": q[2],
                     "max_theta_residual": sim["theta_residual"]})
        last = sim
    return pd.DataFrame(rows), last


def _martingale(sim: dict) -> tuple[float, float]:
    """Largest z-statistics of E[S(-t)V_t] = V_0 and of the conditional mean E[(M_t - M_s)(M_s - E M_s)] = 0."""
    keys = sorted(sim["martingale"])
    z_mean = max(float(np.max(np.abs(mean_se(sim["martingale"][k])[0] - sim["v0"]) / mean_se(sim["martingale"][k])[1])) for k in keys)
    z_cond = 0.0
    for s, t in zip(keys[:-1], keys[1:]):
        ms, mt = sim["martingale"][s], sim["martingale"][t]
        m, se = mean_se((mt - ms) * (ms - ms.mean(axis=0)))
        z_cond = max(z_cond, float(np.max(np.abs(m) / se)))
    return z_mean, z_cond


def _dimension_study(n_list: list[int], steps: int, paths: int, rng: np.random.Generator) -> pd.DataFrame:
    """Terminal L2 error and key identity versus the number of coordinates N."""
    rows = []
    for n in n_list:
        mkt, pay = _market(n)
        sim = md.simulate_mild(mkt, pay, steps, paths, rng, config.T_MATURITY, config.EXP4_BATCH)
        key, _ = _key_identity(mkt, pay, 200, rng)
        err = sim["terminal_error"]
        rows.append({"n_dims": n, "steps": steps, "rms_terminal_error": float(np.sqrt(np.mean(np.sum(err**2, axis=1)))),
                     "rms_error_per_coordinate": float(np.sqrt(np.mean(err**2))), "max_key_identity_residual": key})
    return pd.DataFrame(rows)


def _path_study(mkt: dict, pay: dict, paths_list: list[int], rng: np.random.Generator) -> pd.DataFrame:
    """Monte Carlo error of E[S(-T) G(X_T)] = V_0 versus the number of paths."""
    v0, n, rows = md.price(mkt["x0"], config.T_MATURITY, mkt, pay), mkt["lam"].size, []
    for p in paths_list:
        db = np.sqrt(config.T_MATURITY) * rng.standard_normal((p, 1, n))
        x_t = md.simulate_terminal(db, mkt["x0"], mkt, config.T_MATURITY, "exact")
        m, se = mean_se(np.exp(-mkt["r"] * config.T_MATURITY) * md.payoff(x_t, pay))
        rows.append({"paths": p, "max_abs_error": float(np.abs(m - v0).max()), "max_standard_error": float(se.max()),
                     "max_z": float(np.max(np.abs(m - v0) / se))})
    return pd.DataFrame(rows)


def _plots(flow: pd.DataFrame, cm: pd.DataFrame, dt_tab: pd.DataFrame, dim_tab: pd.DataFrame, curves: dict, sim: dict,
           pay: dict, last_steps: int) -> None:
    """Convergence figures (flow identity, Cameron-Martin, mild integration, dimension), Z_s fit and error distribution."""
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].loglog(flow["dt"], flow["error_euler"], "o-", label="exponential Euler")
    ax[0].loglog(flow["dt"], flow["error_milstein"], "s-", label="exponential Milstein")
    ax[0].loglog(cm["h"], cm["relative_error"], "^-", label="Cameron-Martin FD (vs window h)")
    ax[0].set(xlabel="dt (or window h)", ylabel="relative L2 error", title="Flow identity (2.102)")
    ax[0].legend()
    ax[1].loglog(dt_tab["dt"], dt_tab["rms_terminal_error"], "o-", label="terminal")
    ax[1].loglog(dt_tab["dt"], dt_tab["sup_date_rms_error"], "s--", label="sup over dates")
    ax[1].loglog(dt_tab["dt"], dt_tab["rms_terminal_error"].iloc[-1] * np.sqrt(dt_tab["dt"] / dt_tab["dt"].iloc[-1]), "k:",
                 label="slope 1/2")
    ax[1].set(xlabel="rebalancing interval dt", ylabel="L2(Omega;H) error", title="Mild portfolio (2.105), (2.107)")
    ax[1].legend()
    ax[2].plot(dim_tab["n_dims"], dim_tab["rms_error_per_coordinate"], "o-")
    ax[2].set(xlabel="number of coordinates N", ylabel="rms error per coordinate", title="Dimension study")
    save_figure(fig, "exp4_convergence")
    fig, ax = plt.subplots(1, len(curves), figsize=(4.5 * len(curves), 4))
    for a, (j, out) in zip(np.atleast_1d(ax), curves.items()):
        a.plot(out["grid"], out["closed"], "-", label="closed form")
        a.plot(out["grid"], out["fit"], "o", label="regression")
        a.set(xlabel=f"X^{j + 1}_s", ylabel="Z_s f_j component", title=f"coordinate {j + 1} ({'call' if pay['is_call'][j] else 'smooth'})")
        a.legend()
    save_figure(fig, "exp4_clark_ocone")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(sim["terminal_error"].ravel(), bins=60, density=True)
    ax.set(xlabel="terminal replication error component", ylabel="density", title=f"Error distribution, {last_steps} dates")
    save_figure(fig, "exp4_error_distribution")


def run(full: bool = False, quick: bool = False) -> pd.DataFrame:
    """Run all verifications of Theorem 2.7 and write results/exp4_*.{csv,png}."""
    rng = make_rng(offset=4)
    n = config.EXP4_N_MAIN
    mkt, pay = _market(n)
    steps_list = (config.EXP4_STEPS_LIST_QUICK if quick else
                  config.EXP4_STEPS_LIST_PAPER if full else config.EXP4_STEPS_LIST_RUN)
    paths = config.EXP4_PATHS_QUICK if quick else config.EXP4_PATHS_PAPER if full else config.EXP4_PATHS_RUN
    flow_paths = config.EXP4_FLOW_PATHS_QUICK if quick else config.EXP4_FLOW_PATHS_RUN
    reg_paths = (config.EXP4_REGRESSION_PATHS_QUICK if quick else
                 config.EXP4_REGRESSION_PATHS_PAPER if full else config.EXP4_REGRESSION_PATHS_RUN)
    paths_list = config.EXP4_PATHS_LIST_RUN[:3] if quick else config.EXP4_PATHS_LIST_RUN
    n_list = config.EXP4_N_LIST[:2] if quick else config.EXP4_N_LIST
    rows: list[dict] = []

    flow = _flow_study(mkt, flow_paths, rng, config.EXP4_FLOW_STEPS_LIST[:4] if quick else config.EXP4_FLOW_STEPS_LIST)
    save_table(flow, "exp4_flow_identity")
    rows.append(metric_row(EXP, "flow identity (2.102): exact exponential step vs closed form D_s X_T(f_j)",
                           flow["error_exact"].max(), 1e-12, 0.0, "relative L2(Omega;H) error, same increments"))
    rows.append(metric_row(EXP, "flow identity (2.102): exponential Euler restart, log-log slope in dt",
                           _slope(flow["dt"], flow["error_euler"]), 0.2, 0.5, "restart from B(X_s) f_j, strong order of the scheme"))
    rows.append(metric_row(EXP, "flow identity (2.102): exponential Milstein restart, log-log slope in dt",
                           _slope(flow["dt"], flow["error_milstein"]), 0.2, 1.0,
                           f"finest-grid relative error {flow['error_milstein'].iloc[-1]:.2e}"))
    cm = _cm_study(mkt, flow_paths // 4, rng)
    save_table(cm, "exp4_cameron_martin")
    rows.append(metric_row(EXP, "Cameron-Martin pathwise derivative: log-log slope of the error in window h",
                           _slope(cm["h"], cm["relative_error"]), 0.2, 2.0, "symmetric difference, eps = 1, error O(h^2)"))
    rows.append(metric_row(EXP, "Cameron-Martin pathwise derivative: smallest window relative error",
                           cm["relative_error"].iloc[-1], 1e-4, 0.0, f"h = {cm['h'].iloc[-1]:.4f}"))

    reg_tab, curves = _regression_study(mkt, pay, reg_paths, rng)
    save_table(reg_tab, "exp4_clark_ocone_regression")
    acc = reg_tab[reg_tab["accepted"]]
    rows.append(metric_row(EXP, "Clark-Ocone Z_s: max z-score of regression vs closed form", acc["max_z"].max(), config.MC_Z, 0.0,
                           f"s in {config.EXP4_REGRESSION_TIMES}, coordinates {sorted(set(acc['coordinate']))}, {reg_paths} paths"))
    rows.append(metric_row(EXP, "Clark-Ocone Z_s: max relative L2 error of regression vs closed form",
                           acc["relative_l2"].max(), 0.02, 0.0, "polynomial regression in X_s"))

    key, key_delta = _key_identity(mkt, pay, config.EXP4_KEY_STATES, rng)
    rows.append(metric_row(EXP, "key identity (2.98): phi_s B(X_s) f_j - S(s-T) Z_s f_j", key, 1e-10, 0.0,
                           "calls: Phi(d1) vs lognormal partial moment; smooth: likelihood-ratio delta vs g' integral"))
    rows.append(metric_row(EXP, "delta from likelihood ratio vs differentiated payoff (smooth coordinates)", key_delta, 1e-10, 0.0, ""))

    dt_tab, sim = _dt_study(mkt, pay, steps_list, paths, rng)
    save_table(dt_tab, "exp4_dt_convergence")
    err = dt_tab["rms_terminal_error"].to_numpy()
    rows.append(metric_row(EXP, "mild portfolio (2.105)/(2.107): L2(Omega;H) terminal error log-log slope in dt",
                           _slope(dt_tab["dt"], err), 0.2, 0.5, f"finest rms error {err[-1]:.4f}, exponential scheme"))
    rows.append(metric_row(EXP, "terminal error decreases with dt (coarsest/finest ratio >= 1.5)", float(err[0] / err[-1] >= 1.5),
                           0.0, 1.0, "ratio %.2f" % (err[0] / err[-1])))
    rows.append(metric_row(EXP, "bank-account position (2.106): max |V - phi X - theta B|", dt_tab["max_theta_residual"].max(),
                           1e-12, 0.0, "all dates and paths of the dt study"))
    z_mean, z_cond = _martingale(sim)
    rows.append(metric_row(EXP, "martingale: max z of E[S(-t)V_t] - V_0", z_mean, config.MC_Z, 0.0,
                           f"dates {config.EXP4_MARTINGALE_TIMES}, all coordinates"))
    rows.append(metric_row(EXP, "martingale: max z of conditional mean E[(M_t - M_s)(M_s - E M_s)]", z_cond, config.MC_Z, 0.0,
                           "consecutive recorded dates"))

    dim_tab = _dimension_study(n_list, 20, max(paths // 4, 500), rng)
    save_table(dim_tab, "exp4_dimension_study")
    rows.append(metric_row(EXP, "dimension study: max key-identity residual over N", dim_tab["max_key_identity_residual"].max(),
                           1e-10, 0.0, f"N in {n_list}"))
    path_tab = _path_study(mkt, pay, paths_list, rng)
    save_table(path_tab, "exp4_path_study")
    rows.append(metric_row(EXP, "path study: MC standard error log-log slope in paths",
                           _slope(path_tab["paths"], path_tab["max_standard_error"]), 0.1, -0.5, "S(-T)G(X_T) mean vs V_0"))
    rows.append(metric_row(EXP, "path study: max z of E[S(-T)G(X_T)] - V_0", path_tab["max_z"].max(), config.MC_Z, 0.0, ""))

    _plots(flow, cm, dt_tab, dim_tab, curves, sim, pay, steps_list[-1])
    return save_metrics(rows, EXP)


if __name__ == "__main__":
    run_cli(lambda full: run(full), "Experiment 4: mild replication via the Clark-Ocone formula (Theorem 2.7)")
