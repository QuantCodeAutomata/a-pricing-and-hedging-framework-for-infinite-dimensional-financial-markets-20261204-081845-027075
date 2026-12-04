"""exp1: Hilbert-valued market dynamics (Section 2): mild vs strong solutions (2.2)-(2.4), Girsanov measure
(2.5)-(2.8), discounted-price martingale (2.10), weak form (2.3), pseudo-inverse shift (Remark 1) and
convergence in dt, N, M and the number of paths."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.linalg import null_space

from data.generate_synthetic import decaying_market, general_market
from src import config, hilbert_sde as hs
from src.common import make_rng, mean_se, metric_row, run_cli, save_figure, save_metrics, save_table

NAME = "exp1"


def _loglog_slope(x: np.ndarray, y: np.ndarray) -> float:
    """Least-squares slope of log y against log x."""
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def dt_study(m: dict, n_paths: int, steps_list: tuple[int, ...], steps_ref: int, n_weak: int,
             rng: np.random.Generator) -> pd.DataFrame:
    """Strong/mild/weak-form discrepancies versus dt on common Brownian paths under P (2.1)."""
    lam, r, b, gam, theta, x0 = m["lam"], m["r"], m["b"], m["Gamma"], m["theta"], m["x0"]
    h = np.eye(r.size)[:n_weak]
    keys = ["em_vs_ref", "exp_vs_ref", "em_vs_exp", "mild_vs_em", "weak_em", "weak_exp"]
    acc = {n: dict.fromkeys(keys, 0.0) for n in steps_list}
    done = 0
    while done < n_paths:
        p = min(config.EXP1_CHUNK, n_paths - done)
        dw_ref = hs.noise_increments(rng, p, steps_ref, lam, config.T_MATURITY / steps_ref)
        ref = hs.integrate(dw_ref, x0, r, b, gam, config.T_MATURITY, theta, "euler")["x"]
        for n in steps_list:
            dw = hs.coarsen(dw_ref, n)
            em = hs.integrate(dw, x0, r, b, gam, config.T_MATURITY, theta, "euler", h)
            ex = hs.integrate(dw, x0, r, b, gam, config.T_MATURITY, theta, "exp", h)
            sq = lambda d: float(np.sum(d**2))  # noqa: E731
            a = acc[n]
            a["em_vs_ref"] += sq(em["x"] - ref)
            a["exp_vs_ref"] += sq(ex["x"] - ref)
            a["em_vs_exp"] += sq(em["x"] - ex["x"])
            a["mild_vs_em"] += sq(em["mild"] - em["x"])
            a["weak_em"] += sq(em["x"] @ h.T - x0 @ h.T - em["drift_h"] - em["stoch_h"])
            a["weak_exp"] += sq(ex["x"] @ h.T - x0 @ h.T - ex["drift_h"] - ex["stoch_h"])
        done += p
    rows = [{"steps": n, "dt": config.T_MATURITY / n} | {k: np.sqrt(acc[n][k] / n_paths) for k in keys}
            for n in steps_list]
    return pd.DataFrame(rows)


def truncation_study(n_paths: int, n_list: tuple[int, ...], m_list: tuple[int, ...],
                     rng: np.random.Generator) -> pd.DataFrame:
    """L2(Omega;H) distance of the truncated solution X^{N,M}_T to the reference (N, M) = (max N, max M) (same noise)."""
    n_ref, m_ref, steps = max(n_list), max(m_list), 64
    full = decaying_market(n_ref, m_ref)
    dw = hs.noise_increments(rng, n_paths, steps, full["lam"], config.T_MATURITY / steps)
    solve = lambda mk, d: hs.integrate(d, mk["x0"], mk["r"], mk["b"], mk["Gamma"], config.T_MATURITY,  # noqa: E731
                                       mk["theta"], "euler")["x"]
    x_ref = solve(full, dw)
    rows = []
    for kind, values in (("N", n_list), ("M", m_list)):
        for v in values:
            n, mm = (v, m_ref) if kind == "N" else (n_ref, v)
            sub = hs.truncate_market(full, n, mm)
            xt = np.zeros_like(x_ref)
            xt[:, :n] = solve(sub, dw[:, :, :mm])
            rows.append({"kind": kind, "size": v, "l2_error": float(np.sqrt(np.mean(np.sum((xt - x_ref)**2, axis=1))))})
    return pd.DataFrame(rows)


def pinv_study(n_assets: int, n_noise: int, n_states: int, rng: np.random.Generator) -> dict[str, float]:
    """Pseudo-inverse shift (Remark 1) at sampled states: recovery of theta from F = B theta."""
    m = general_market(n_assets, n_noise)
    x = m["x0"] * np.exp(0.3 * rng.standard_normal((n_states, n_assets)))
    bmat = hs.b_matrices(x, m["b"], m["Gamma"])
    f = hs.apply_b(x, m["theta"], m["b"], m["Gamma"])
    theta, th = m["theta"], hs.pseudo_inverse_shift(bmat, f)
    eta, eh = m["eta"], hs.pseudo_inverse_shift(bmat, f, m["lam"])
    ranks = np.linalg.matrix_rank(bmat)
    kernels = [null_space(bm) for bm in bmat]
    ker_theta = np.array([k @ (k.T @ theta) if k.size else np.zeros(n_noise) for k in kernels])
    ker_th = np.array([k @ (k.T @ t) if k.size else np.zeros(n_noise) for k, t in zip(kernels, th)])
    nrm = np.linalg.norm
    return {
        "min_rank": float(ranks.min()), "full_rank": float(min(n_assets, n_noise)),
        "rel_error": float(np.max(nrm(th - theta, axis=1)) / nrm(theta)),
        "rel_error_u0": float(np.max(nrm(eh - eta, axis=1)) / nrm(eta)),
        "kernel_part_of_estimate": float(np.max(nrm(ker_th, axis=1)) / nrm(theta)),
        "unrecovered_vs_kernel_theta": float(np.max(np.abs(nrm(th - theta, axis=1) - nrm(ker_theta, axis=1))) / nrm(theta)),
        "unrecovered": float(np.min(nrm(th - theta, axis=1)) / nrm(theta)),
        "residual": float(np.max(nrm(np.einsum("pnm,pm->pn", bmat, th) - f, axis=1)) / np.max(nrm(f, axis=1))),
        "norm_excess": float(max(0.0, np.max(nrm(th, axis=1)) - nrm(theta))),
    }


def mc_study(m: dict, n_paths: int, steps: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Girsanov / martingale experiments: paths under P (with density dQ/dP) and, independently, paths under Q."""
    lam, r, b, gam, theta, eta, x0 = (m[k] for k in ("lam", "r", "b", "Gamma", "theta", "eta", "x0"))
    horizon, dt = config.T_MATURITY, config.T_MATURITY / steps
    record = (steps // 4, steps // 2, 3 * steps // 4, steps)
    times = np.array(record) * dt
    disc = np.exp(-np.outer(times, r))
    out = {k: [] for k in ("dens", "lx_p", "wq", "mid", "end")}
    sums = np.zeros((len(record), r.size))
    sumsq = np.zeros_like(sums)
    done = 0
    while done < n_paths:
        p = min(config.EXP1_CHUNK, n_paths - done)
        dw_p = hs.noise_increments(rng, p, steps, lam, dt)
        dens = np.exp(hs.girsanov_log_density(dw_p, lam, eta, horizon))
        xp = hs.integrate(dw_p, x0, r, b, gam, horizon, theta, "euler")["x"]
        out["dens"].append(dens)
        out["lx_p"].append(dens[:, None] * np.exp(-r * horizon) * xp)
        out["wq"].append(dw_p.sum(axis=1) + theta * horizon)
        dw_q = hs.noise_increments(rng, p, steps, lam, dt)
        states = hs.integrate(dw_q, x0, r, b, gam, horizon, None, "euler", record=record)["states"]
        for i, s in enumerate(record):
            d = disc[i] * states[s]
            sums[i] += d.sum(axis=0)
            sumsq[i] += (d**2).sum(axis=0)
        out["mid"].append(disc[1] * states[record[1]])
        out["end"].append(disc[3] * states[record[3]])
        done += p
    res = {k: np.concatenate(v) for k, v in out.items()}
    mean = sums / n_paths
    res["time_mean"], res["time_se"] = mean, np.sqrt((sumsq / n_paths - mean**2) / (n_paths - 1))
    res["times"] = times
    return res


def _girsanov_rows(m: dict, mc: dict, n_paths: int) -> list[dict]:
    lam, horizon = m["lam"], config.T_MATURITY
    dens, wq = mc["dens"], mc["wq"] / np.sqrt(lam * horizon)
    mean_l, se_l = dens.mean(), dens.std(ddof=1) / np.sqrt(n_paths)
    zmean = np.array([abs(mean_se(dens * wq[:, j])[0]) / mean_se(dens * wq[:, j])[1] for j in range(lam.size)])
    zcov = []
    for j in range(lam.size):
        for k in range(j, lam.size):
            y = dens * wq[:, j] * wq[:, k]
            mu, se = mean_se(y)
            zcov.append(abs(mu - float(j == k)) / se)
    direction = wq.sum(axis=1) / np.sqrt(lam.size)
    pvals = [hs.weighted_ks(s, dens)[1] for s in (wq[:, 0], wq[:, 1], direction)]
    return [
        metric_row(NAME, "girsanov_E_P[dQ/dP]=1", mean_l, config.MC_Z * se_l, 1.0, "tolerance MC_Z*se (2.6)"),
        metric_row(NAME, "girsanov_mean_WQ_max_z", max(zmean), config.MC_Z, 0.0, "E^P[L W^Q_T]=0 per coordinate (2.7)"),
        metric_row(NAME, "girsanov_cov_WQ_max_z", max(zcov), config.MC_Z, 0.0, "E^P[L W^Q_j W^Q_k]=lam_j delta_jk T (2.7)"),
        metric_row(NAME, "girsanov_KS_min_neglog10_p", -np.log10(min(pvals)), -np.log10(config.EXP1_KS_P_MIN), 0.0,
                   f"weighted KS of W^Q_T projections vs N(0,1): min p={min(pvals):.3g}, accept p > {config.EXP1_KS_P_MIN}"),
    ]


def _martingale_rows(m: dict, mc: dict, n_paths: int) -> list[dict]:
    x0 = m["x0"]
    z_time = np.abs(mc["time_mean"] - x0) / mc["time_se"]
    z_reg = [hs.regression_z_scores(mc["mid"][:, i], mc["end"][:, i]) for i in range(x0.size)]
    z_bin = [hs.binned_martingale_z(mc["mid"][:, i], mc["end"][:, i]) for i in range(x0.size)]
    lx_mu, lx_se = mean_se(mc["lx_p"])
    q_mu, q_se = mean_se(mc["end"])
    z_is = np.abs(lx_mu - x0) / lx_se
    z_diff = np.abs(lx_mu - q_mu) / np.sqrt(lx_se**2 + q_se**2)
    return [
        metric_row(NAME, "martingale_E_Q[S(-t)X_t]=x_max_z", z_time.max(), config.MC_Z, 0.0,
                   "direct Q simulation, all components and 4 times (2.10)"),
        metric_row(NAME, "martingale_conditional_slope_max_z", max(abs(z[0]) for z in z_reg), config.MC_Z, 0.0,
                   "regression of S(-T)X_T on S(-T/2)X_T/2: slope 1 (2.10)"),
        metric_row(NAME, "martingale_conditional_intercept_max_z", max(abs(z[1]) for z in z_reg), config.MC_Z, 0.0,
                   "same regression: intercept 0"),
        metric_row(NAME, "martingale_conditional_bins_max_z", max(z_bin), config.MC_Z, 0.0,
                   "E[S(-T)X_T - S(-s)X_s | quantile bin of S(-s)X_s]=0, 5 bins"),
        metric_row(NAME, "importance_sampling_E_P[L S(-T)X_T]=x_max_z", z_is.max(), config.MC_Z, 0.0, "(2.5)-(2.6)"),
        metric_row(NAME, "importance_sampling_vs_direct_Q_max_z", z_diff.max(), config.MC_Z, 0.0,
                   "difference of the P-weighted and the direct Q estimator over combined standard error"),
    ]


def _path_study(mc: dict, n_paths: int) -> tuple[pd.DataFrame, float]:
    sizes = [n_paths // 2**k for k in range(6)][::-1]
    se = [float(np.mean(mean_se(mc["end"][:s])[1])) for s in sizes]
    return pd.DataFrame({"n_paths": sizes, "mean_standard_error": se}), _loglog_slope(np.array(sizes), np.array(se))


def _increases(values: np.ndarray) -> float:
    """Number of increases along a sequence that should decrease."""
    return float(np.sum(np.diff(values) > 0.0))


def _structure_rows(m: dict, rng: np.random.Generator) -> list[dict]:
    """Uniform Hilbert-Schmidt bound of B (Section 2)."""
    b, gam, lam = m["b"], m["Gamma"], m["lam"]
    const = hs.hs_constant(b, gam, lam)
    x = rng.standard_normal((2000, b.shape[1])) * rng.uniform(0.1, 10.0, size=(2000, 1))
    ratio = hs.hs_norm_sq(x, b, gam, lam) / np.sum(x**2, axis=1)
    gram = np.einsum("knm,lnm->kl", gam * np.sqrt(lam), gam * np.sqrt(lam))
    crude = float(np.sum(np.linalg.norm(b, axis=1)**2) * np.max(np.diag(gram)) * b.shape[0])
    top = np.linalg.eigh(b.T @ gram @ b)[1][:, -1]
    return [
        metric_row(NAME, "hs_bound_violation", max(0.0, ratio.max() / const - 1.0), 1e-12, 0.0,
                   f"max ||B(x)||^2_HS/||x||^2 over random x <= C={const:.4g}"),
        metric_row(NAME, "hs_bound_attained", hs.hs_norm_sq(top, b, gam, lam) / const, 1e-9, 1.0,
                   "C attained at the top eigenvector of the quadratic form (bound is sharp)"),
        metric_row(NAME, "hs_constant_vs_crude_bound_violation", max(0.0, const / crude - 1.0), 1e-12, 0.0,
                   f"C <= sum_k ||b_k||^2 ||Gamma_k Q^(1/2)||^2_HS * K = {crude:.4g}"),
    ]


def _dt_rows(df: pd.DataFrame) -> list[dict]:
    dt = df["dt"].to_numpy()
    slope = lambda c: _loglog_slope(dt, df[c].to_numpy())  # noqa: E731
    rows = [
        metric_row(NAME, "strong_vs_ref_rate_euler", slope("em_vs_ref"), 0.25, 0.5, "L2 error of Euler vs fine Euler reference, rate in dt"),
        metric_row(NAME, "strong_vs_ref_rate_mild_scheme", slope("exp_vs_ref"), 0.25, 0.5, "L2 error of exponential Euler (mild) vs fine reference"),
        metric_row(NAME, "mild_vs_strong_rate", slope("em_vs_exp"), 0.15, 1.0, "L2 distance Euler vs exponential Euler on the same paths, rate"),
        metric_row(NAME, "mild_reconstruction_rate", slope("mild_vs_em"), 0.15, 1.0, "S(T)x+sum S(T-t_n)(F dt+B dW) along the Euler path vs Euler X_T, rate"),
        metric_row(NAME, "weak_form_rate_mild_path", slope("weak_exp"), 0.15, 1.0, "RMS residual of (2.3) on exponential-Euler paths, rate"),
        metric_row(NAME, "weak_form_telescoping_euler", df["weak_em"].max(), 1e-10, 0.0, "Euler path satisfies the discretised (2.3) up to rounding"),
    ]
    for c in ("em_vs_ref", "em_vs_exp", "mild_vs_em", "weak_exp"):
        rows.append(metric_row(NAME, f"monotone_decrease_in_dt_{c}", _increases(df[c].to_numpy()), 0.0, 0.0, "number of increases when dt is halved"))
    return rows


def _pinv_rows(n_states: int, rng: np.random.Generator) -> list[dict]:
    rows = []
    for n_assets, n_noise in config.EXP1_PINV_CONFIGS:
        res = pinv_study(n_assets, n_noise, n_states, rng)
        tag = f"N{n_assets}_M{n_noise}"
        rows += [
            metric_row(NAME, f"pinv_{tag}_min_rank", res["min_rank"], 0.0, res["full_rank"], "rank B(X_t) = min(N,M) at all sampled states"),
            metric_row(NAME, f"pinv_{tag}_Btheta_hat_eq_F", res["residual"], 1e-9, 0.0, "relative residual ||B theta_hat - F||/||F||"),
            metric_row(NAME, f"pinv_{tag}_norm_not_larger", res["norm_excess"], 1e-12, 0.0, "max ||theta_hat|| - ||theta|| (minimal-norm solution)"),
            metric_row(NAME, f"pinv_{tag}_estimate_in_range_Bt", res["kernel_part_of_estimate"], 1e-9, 0.0, "kernel component of theta_hat relative to ||theta||"),
        ]
        if n_assets >= n_noise:
            rows += [
                metric_row(NAME, f"pinv_{tag}_exact_recovery_U", res["rel_error"], 1e-8, 0.0, "B injective: ||theta_hat - theta||/||theta|| (U-coordinates)"),
                metric_row(NAME, f"pinv_{tag}_exact_recovery_U0", res["rel_error_u0"], 1e-6, 0.0, "B injective on U0 (columns scaled by sqrt(lam_j))"),
            ]
        else:
            rows += [
                metric_row(NAME, f"pinv_{tag}_unrecovered_equals_kernel_part", res["unrecovered_vs_kernel_theta"], 1e-9, 0.0,
                           "||theta - theta_hat|| = ||P_ker(B) theta|| (independent null-space projection)"),
                metric_row(NAME, f"pinv_{tag}_kernel_component_nonzero", float(res["unrecovered"] > 1e-3), 0.0, 1.0,
                           f"B not injective: theta not recovered, min relative error {res['unrecovered']:.3f}"),
            ]
    return rows


def _figures(dt_df: pd.DataFrame, trunc: pd.DataFrame, paths: pd.DataFrame, mc: dict, x0: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for c, lab in (("em_vs_ref", "Euler vs fine reference"), ("exp_vs_ref", "exp. Euler vs fine reference"),
                   ("em_vs_exp", "Euler vs exp. Euler"), ("mild_vs_em", "mild reconstruction vs Euler"),
                   ("weak_exp", "weak-form residual (2.3)")):
        ax.loglog(dt_df["dt"], dt_df[c], "o-", label=lab)
    ax.loglog(dt_df["dt"], dt_df["dt"] * dt_df["em_vs_exp"].iloc[0] / dt_df["dt"].iloc[0], "k--", lw=0.8, label="slope 1")
    ax.loglog(dt_df["dt"], np.sqrt(dt_df["dt"]) * dt_df["em_vs_ref"].iloc[0] / np.sqrt(dt_df["dt"].iloc[0]), "k:", lw=0.8, label="slope 1/2")
    ax.set_xlabel("time step dt"); ax.set_ylabel("RMS discrepancy in H"); ax.set_title("exp1: mild vs strong solution, convergence in dt")
    ax.legend(fontsize=7)
    save_figure(fig, "exp1_dt_convergence")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, kind in zip(axes, ("N", "M")):
        sub = trunc[trunc["kind"] == kind]
        sub = sub[sub["l2_error"] > 0]
        ax.semilogy(sub["size"], sub["l2_error"], "o-")
        ax.set_xlabel(f"truncation {kind}"); ax.set_ylabel("L2 error of X_T in H"); ax.set_title(f"{kind}-truncation of the market")
    save_figure(fig, "exp1_truncation_convergence")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].loglog(paths["n_paths"], paths["mean_standard_error"], "o-", label="mean MC standard error")
    axes[0].loglog(paths["n_paths"], paths["mean_standard_error"].iloc[0] * np.sqrt(paths["n_paths"].iloc[0] / paths["n_paths"]), "k--", label="slope -1/2")
    axes[0].set_xlabel("number of paths"); axes[0].set_ylabel("standard error of E^Q[S(-T)X_T]"); axes[0].legend(); axes[0].set_title("path convergence")
    z = (mc["time_mean"] - x0) / mc["time_se"]
    for i, t in enumerate(mc["times"]):
        axes[1].plot(np.arange(1, x0.size + 1), z[i], "o-", label=f"t={t:.2f}")
    axes[1].axhline(config.MC_Z, color="k", ls="--"); axes[1].axhline(-config.MC_Z, color="k", ls="--")
    axes[1].set_xlabel("coordinate i"); axes[1].set_ylabel("(mean - x_i) / s.e."); axes[1].set_title("martingale test (2.10)"); axes[1].legend(fontsize=7)
    save_figure(fig, "exp1_martingale_and_paths")


def run(full: bool = False, quick: bool = False) -> pd.DataFrame:
    """Run all exp1 checks; returns the metric table."""
    rng = make_rng(offset=1)
    if quick:
        n_paths, n_conv, steps_list, steps_ref = (config.EXP1_N_PATHS_QUICK, config.EXP1_N_PATHS_CONV_QUICK,
                                                  config.EXP1_STEPS_LIST_QUICK, config.EXP1_STEPS_REF_QUICK)
    else:
        n_paths = config.EXP1_N_PATHS_PAPER if full else config.EXP1_N_PATHS_RUN
        n_conv = config.EXP1_N_PATHS_CONV_PAPER if full else config.EXP1_N_PATHS_CONV_RUN
        steps_list, steps_ref = config.EXP1_STEPS_LIST, config.EXP1_STEPS_REF
    m = general_market(config.EXP1_N_ASSETS, config.EXP1_N_NOISE, config.EXP1_N_TERMS, eta_scale=config.EXP1_ETA_SCALE)
    rows = _structure_rows(m, rng)
    dt_df = dt_study(m, n_conv, steps_list, steps_ref, config.EXP1_N_WEAK_TEST, rng)
    rows += _dt_rows(dt_df)
    mc = mc_study(m, n_paths, config.EXP1_N_STEPS_MC, rng)
    rows += _girsanov_rows(m, mc, n_paths) + _martingale_rows(m, mc, n_paths)
    rows += _pinv_rows(config.EXP1_PINV_N_STATES, rng)
    trunc = truncation_study(n_conv, config.EXP1_N_TRUNC_LIST, config.EXP1_M_TRUNC_LIST, rng)
    for kind in ("N", "M"):
        err = trunc[trunc["kind"] == kind]["l2_error"].to_numpy()
        rows.append(metric_row(NAME, f"truncation_{kind}_monotone_decrease", _increases(err), 0.0, 0.0,
                               f"L2 error vs {kind}: {', '.join(f'{e:.2e}' for e in err)} (zero at the reference size)"))
    paths, slope = _path_study(mc, n_paths)
    rows.append(metric_row(NAME, "path_convergence_rate", slope, 0.1, -0.5, "log-log slope of the Monte Carlo standard error vs number of paths"))
    save_table(dt_df, "exp1_dt_convergence")
    save_table(trunc, "exp1_truncation_convergence")
    save_table(paths, "exp1_path_convergence")
    _figures(dt_df, trunc, paths, mc, m["x0"])
    return save_metrics(rows, NAME)


if __name__ == "__main__":
    run_cli(lambda full: run(full), "exp1: Hilbert-valued market dynamics, Girsanov and mild vs strong solutions")
