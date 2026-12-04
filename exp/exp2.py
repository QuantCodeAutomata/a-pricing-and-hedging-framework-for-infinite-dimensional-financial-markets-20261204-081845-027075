"""Experiment 2 (Section 2.1, Lemmas 2.1-2.3, Theorem 2.4, Corollary 2.5): Yosida approximations of the translation
group on L2(0, 2 pi) and numerical verification of the Kolmogorov and Black-Scholes equations."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from data.generate_synthetic import periodic_fields
from src import config as cfg
from src.common import make_rng, mean_se, metric_row, run_cli, save_figure, save_metrics, save_table
from src import yosida as ys

EXP = "exp2"
OFFSET = 2
MAX_MODES = 128


def _setup(n_modes: int) -> dict[str, np.ndarray]:
    """Synthetic fields truncated to ``n_modes`` Fourier modes plus the noise eigenvalues and the multiplier Gamma."""
    fields = {k: v[..., : n_modes + 1] for k, v in periodic_fields(MAX_MODES).items()}
    fields["lam"] = ys.noise_eigenvalues(n_modes, cfg.EXP2_NOISE_SCALE)
    fields["gamma"] = ys.smoothing_multiplier(n_modes, cfg.EXP2_GAMMA_POWER)
    return fields


def _slope(x: np.ndarray, y: np.ndarray) -> float:
    """Least-squares slope of log y against log x."""
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def _yosida_rows(f: dict[str, np.ndarray], n_modes: int) -> tuple[list[dict], pd.DataFrame]:
    """Check (a): sup_t ||(S_n(t) - S(t))x|| -> 0 on a compact set of states, rate and spectral bound (Lemma 2.1)."""
    t_grid = np.linspace(0.0, cfg.EXP2_T, 33)
    ns = cfg.EXP2_YOSIDA_N
    rows = []
    sets = {"smooth": f["x"], "rough": f["x_rough"][None, :]}
    for n in ns:
        sn = ys.yosida_group_multiplier(n, t_grid, n_modes)
        s = ys.group_multiplier(t_grid, n_modes)
        rec = {"n": n}
        for name, xs in sets.items():
            err = ys.norm((sn - s)[:, None, :] * xs[None]).max(axis=0)
            bound = max(ys.yosida_error_bound(n, cfg.EXP2_T, x) for x in xs)
            rec[f"sup_err_{name}"] = float(err.max())
            rec[f"bound_{name}"] = bound
        rec["gen_err_smooth"] = float(max(ys.norm((ys.yosida_multiplier(n, n_modes) - ys.generator_multiplier(n_modes)) * x)
                                          for x in f["x"]))
        rec["contraction_max"] = float((ys.norm(sn[:, None, :] * f["x_rough"][None]) / ys.norm(f["x_rough"])).max())
        rows.append(rec)
    table = pd.DataFrame(rows)
    big = table[table["n"] >= 4 * n_modes]
    excess = max(float((table[f"sup_err_{k}"] - table[f"bound_{k}"]).max()) for k in sets)
    unitary = float(np.max(np.abs(ys.norm(ys.group_multiplier(t_grid, n_modes)[:, None, :] * f["x"][None]) - ys.norm(f["x"])[None])))
    inverse = float(np.max(np.abs(ys.group_multiplier(0.3, n_modes) * ys.group_multiplier(-0.3, n_modes) - 1.0)))
    resolvent = max(float(np.max(np.abs(n**2 / (n - 1j * np.arange(n_modes + 1)) - n - ys.yosida_multiplier(n, n_modes)))) for n in ns)
    out = [
        metric_row(EXP, "a_strong_convergence_rate_smooth_states", _slope(big["n"], big["sup_err_smooth"]), 0.1, -1.0,
                   f"slope of sup_t sup_x ||(S_n(t)-S(t))x|| vs n for n >= 4K (states in D(A^2), error ~ 1/n); first/last = {table['sup_err_smooth'].iloc[0]:.2e}/{table['sup_err_smooth'].iloc[-1]:.2e}"),
        metric_row(EXP, "a_error_below_spectral_bound", max(0.0, excess), 1e-12, 0.0,
                   "max over n of (observed sup error - t (sum |x_k|^2 k^4/(n^2+k^2))^(1/2)), 0 means the bound holds"),
        metric_row(EXP, "a_rough_state_converges", float(table["sup_err_rough"].iloc[-1] / table["sup_err_rough"].iloc[0]), 0.3, 0.0,
                   "state in L2 but not D(A): error at the largest n relative to the smallest n (strong convergence without a rate)"),
        metric_row(EXP, "a_generator_convergence_rate", _slope(big["n"], big["gen_err_smooth"]), 0.1, -1.0,
                   "||A_n x - A x|| ~ 1/n for x in D(A^2) (n >= 4K)"),
        metric_row(EXP, "a_group_unitary_and_invertible", max(unitary, inverse), 1e-13, 0.0, "||S(t)x|| = ||x|| and S(t)S(-t) = I (S is a unitary group)"),
        metric_row(EXP, "a_yosida_contraction", max(0.0, float(table["contraction_max"].max()) - 1.0), 1e-13, 0.0,
                   "excess of max_t ||S_n(t)x|| / ||x|| over 1 (S_n is a contraction group because Re(n i k/(n - i k)) <= 0)"),
        metric_row(EXP, "a_resolvent_form_of_yosida_generator", resolvent, 1e-9, 0.0, "n^2 R(n,A) - n equals n A R(n,A) (Lemma 2.1)"),
    ]
    return out, table


def _sizes(full: bool, quick: bool) -> tuple[int, float, int]:
    """(Fourier modes, time step, paths) of the Monte Carlo configuration."""
    if quick:
        return cfg.EXP2_N_MODES_QUICK, cfg.EXP2_DT_QUICK, cfg.EXP2_PATHS_QUICK
    if full:
        return cfg.EXP2_N_MODES_PAPER, cfg.EXP2_DT_PAPER, cfg.EXP2_PATHS_PAPER
    return cfg.EXP2_N_MODES_RUN, cfg.EXP2_DT_RUN, cfg.EXP2_PATHS_RUN


def _eval_steps(n_steps: int) -> tuple[list[int], list[int]]:
    """Centres (T/4, T/2, 3T/4) of the central time differences and all saved steps (centres +- half window, final step)."""
    q = cfg.EXP2_CV_HALF_WINDOW
    centres = [max(q, round(n_steps * s)) for s in (0.25, 0.5, 0.75)]
    saved = sorted({j + i for j in centres for i in range(-q, q + 1)} | {0, n_steps})
    return centres, saved


def _window_stats(y: np.ndarray, rhs: np.ndarray, saved: list[int], centre: int, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Pathwise central difference of the control-variate samples ``y`` (saved, paths) over +-q steps and the
    trapezoid average of the integrand ``rhs`` over the same window (Eq. (2.50) in time-averaged form)."""
    q = cfg.EXP2_CV_HALF_WINDOW
    idx = [saved.index(centre + i) for i in range(-q, q + 1)]
    lhs = (y[idx[-1]] - y[idx[0]]) / (2.0 * q * dt)
    w = np.ones(len(idx))
    w[[0, -1]] = 0.5
    return lhs, np.tensordot(w, rhs[idx], axes=1) / (2.0 * q)


def _zscore_and_tol(diff: np.ndarray, extra: float = 0.0) -> tuple[float, float, float]:
    """Mean, standard error and acceptance band MC_Z * se + extra of a per-path residual sample."""
    mean, se = mean_se(diff)
    return float(mean), float(se), float(cfg.MC_Z * se + extra)


def _scheme_rows(f: dict[str, np.ndarray], n_modes: int, dt: float, n_paths: int, rng: np.random.Generator) -> tuple[list[dict], pd.DataFrame]:
    """Check (c): the exponential scheme for the mild equation with unbounded A (justification in ``scheme_paths``)."""
    t_end = cfg.EXP2_T
    n_steps = round(t_end / dt)
    x, b, c = f["x"][0], f["b"], f["c"]
    kb, kc, tr = ys.volatility_constants(b, c, f["gamma"], f["lam"])
    s1 = np.zeros(n_modes + 1, dtype=complex)
    s2 = np.zeros(n_modes + 1)
    n_used = 0
    for size in ys.chunk_sizes(n_paths, cfg.EXP2_PATH_CHUNK):
        for _, _, _, new in ys.scheme_paths(x[None, :], b, f["gamma"], f["lam"], dt, n_steps, size, rng):
            pass
        s1 += new[:, 0].sum(axis=0)
        s2 += (np.abs(new[:, 0]) ** 2).sum(axis=0)
        n_used += size
    mean = s1 / n_used
    target = ys.group_multiplier(t_end, n_modes) * x
    se = np.sqrt(np.maximum(s2 / n_used - np.abs(mean) ** 2, 1e-300) / (n_used - 1) / 2.0)
    z = max(np.max(np.abs((mean - target).real) / se), np.max(np.abs((mean - target).imag[1:]) / se[1:]))
    exact_d = ys.scheme_second_moments(x, b, kb, tr, dt, n_steps)
    exact_c = ys.continuous_second_moments(x, b, kb, tr, np.array([t_end]))
    save = [n_steps]
    run = ys.flow_projections(x[None, :], b, c, f["gamma"], f["lam"], dt, n_steps, n_paths, rng, save, cfg.EXP2_PATH_CHUNK)
    m_n, se_n = mean_se(run["nrm2"][0])
    records = []
    for dt_i in cfg.EXP2_DT_LIST:
        moments = ys.scheme_second_moments(x, b, kb, tr, dt_i, round(t_end / dt_i))
        records.append({"dt": dt_i, "weak_err_second_moment": float(moments[0][-1] - exact_c[0][0]),
                        "weak_err_projected_moment": float(moments[1][-1] - exact_c[1][0])})
    weak = pd.DataFrame(records)
    dt_fine = cfg.EXP2_DT_LIST[-1] / 32.0
    factors = [8, 16, 32, 64]
    strong = ys.scheme_strong_errors(x, b, f["gamma"], f["lam"], dt_fine, round(t_end / dt_fine), factors,
                                     max(n_paths // 5, 400), rng, cfg.EXP2_PATH_CHUNK)
    strong_tab = pd.DataFrame({"dt": dt_fine * np.array(factors), "strong_ms_err": strong})
    rows = [
        metric_row(EXP, "c_scheme_mean_equals_group_applied_to_x", float(z), cfg.MC_Z, 0.0,
                   "max z-score over Fourier components of E X_T versus S(T)x (martingale y_t, Eq. (2.25))"),
        metric_row(EXP, "c_scheme_second_moment_vs_exact_recursion", float(abs(m_n - exact_d[0][-1]) / se_n), cfg.MC_Z, 0.0,
                   "z-score of E||X_T||^2 (MC, antithetic) against the exact recursion for the scheme's second moment"),
        metric_row(EXP, "c_weak_rate_second_moment", _slope(weak["dt"], weak["weak_err_second_moment"].abs()), 0.15, 1.0,
                   "slope of |E||X_T^dt||^2 - E||X_T||^2| (exact recursion vs closed form of the continuous equation) in dt"),
        metric_row(EXP, "c_strong_rate_mean_square", _slope(strong_tab["dt"], strong_tab["strong_ms_err"]), 0.2, 1.0,
                   "slope of E||X_T^{dt} - X_T^{dt/32 * 2^-k}||^2 in dt against the finest scheme (strong order 1/2, mean-square error ~ dt)"),
    ]
    return rows, weak.merge(strong_tab, on="dt", how="outer")


def _yosida_mc(f: dict[str, np.ndarray], n_modes: int, dt: float, n_paths: int, rng: np.random.Generator,
               ns: list[float]) -> tuple[dict[str, np.ndarray], list[int], list[int]]:
    """Samples of u_n and of the integrand of (2.51) for all Yosida parameters at the evaluation windows."""
    n_steps = round(cfg.EXP2_T / dt)
    centres, saved = _eval_steps(n_steps)
    run = ys.yosida_functional_samples(f["x"][0], f["b"], f["c"], f["gamma"], f["lam"], dt, n_steps, n_paths, rng, ns,
                                       saved, cfg.EXP2_PATH_CHUNK)
    return run, centres, saved


def _lemma22_rows(f: dict[str, np.ndarray], n_modes: int, dt: float, run: dict[str, np.ndarray], centres: list[int],
                  saved: list[int], ns: list[float]) -> tuple[list[dict], pd.DataFrame]:
    """Check (b): E||(S_n(t) - S(t)) R_t||^2_{L2(U0,H)} -> 0 for R_t = S(-t) B(X_t^x) (Lemma 2.2, Eq. (2.60))."""
    kb, _, trace = ys.volatility_constants(f["b"], f["c"], f["gamma"], f["lam"])
    exact = ys.scheme_second_moments(f["x"][0], f["b"], kb, trace, dt, saved[-1])[1]
    m2_mean, m2_se = mean_se(run["m2"], axis=1)
    z_m2 = float(np.max(np.abs(m2_mean[1:] - exact[saved][1:]) / m2_se[1:]))
    finite = [i for i, n in enumerate(ns) if np.isfinite(n)]
    table = pd.DataFrame({"n": [ns[i] for i in finite],
                          **{f"E_hs_sq_t{saved[k] * dt:.3f}": [float(m2_mean[k] * run["hs_sq"][i, k]) for i in finite] for k in range(len(saved))
                             if saved[k] in centres or saved[k] == saved[-1]}})
    sup = table.drop(columns="n").max(axis=1)
    big = np.array([ns[i] for i in finite]) >= 4 * n_modes
    # explicit application of S_n(t) and S(t) to B(X_t) f_j on a few sampled states, independent of the closed form
    probe_n = 64.0
    for _, _, _, new in ys.scheme_paths(f["x"][0][None, :], f["b"], f["gamma"], f["lam"], dt, centres[1], 8, np.random.default_rng(1)):
        pass
    t_c = centres[1] * dt
    r_op = ys.group_multiplier(-t_c, n_modes) * ys.apply_volatility(new[:, 0][:, None, :], ys.u0_basis(n_modes, f["lam"])[None], f["b"], f["gamma"])
    diff = ys.yosida_group_multiplier(probe_n, t_c, n_modes) * r_op - ys.group_multiplier(t_c, n_modes) * r_op
    direct = np.sum(ys.inner(diff, diff), axis=-1)
    closed = ys.inner(new[:, 0], f["b"]) ** 2 * ys.hilbert_schmidt_norm_sq(
        ys.yosida_group_multiplier(probe_n, t_c, n_modes) * ys.group_multiplier(-t_c, n_modes) - 1.0, f["lam"], f["gamma"])
    rel = float(np.max(np.abs(direct - closed) / closed))
    rows = [
        metric_row(EXP, "b_hs_norm_explicit_operators_vs_closed_form", rel, 1e-9, 0.0,
                   f"sum_j ||(S_n(t)-S(t)) S(-t) B(X_t) f_j||^2 with S_n(t), S(t) applied as separate operators to the basis of U0 versus <X_t,b>^2 sum_j ||(S_n(t)S(-t)-I)Gamma f_j||^2 (n = {probe_n:.0f}, 8 simulated states)"),
        metric_row(EXP, "b_second_moment_of_functional_vs_exact_recursion", z_m2, cfg.MC_Z, 0.0,
                   "max z-score over the saved times of E<X_t,b>^2 (needed for E||.||^2_HS = E<X_t,b>^2 * deterministic factor)"),
        metric_row(EXP, "b_lemma_2_2_rate", _slope(np.array([ns[i] for i in finite])[big], sup.to_numpy()[big]), 0.15, -2.0,
                   f"slope of sup_t E||(S_n(t)-S(t))R_t||^2_(L2(U0,H)) in n (n >= 4K); values {sup.iloc[0]:.2e} (n={ns[finite[0]]:.0f}) -> {sup.iloc[-1]:.2e} (n={ns[finite[-1]]:.0f})"),
    ]
    return rows, table


def _identity_residuals(run: dict[str, np.ndarray], centres: list[int], saved: list[int], dt: float,
                        ns: list[float]) -> dict[tuple[float, int], np.ndarray]:
    """Pathwise residuals (central time difference of u_n) - (average of the integrand of (2.51)) per (n, centre step)."""
    out = {}
    for i, n in enumerate(ns):
        for c in centres:
            lhs, rhs = _window_stats(run["y_cv"][i], run["rhs"][i], saved, c, dt)
            out[(n, c)] = lhs - rhs
    return out


def _convergence_rows(runs: list[tuple[dict[str, np.ndarray], list[int], list[int], float]], ns: list[float],
                      n_modes: int) -> tuple[list[dict], pd.DataFrame]:
    """Check (f): identity (2.51), u_n -> u (Eq. (2.26)) and d_t u_n -> d_t u (Eqs. (2.59), (2.69))."""
    (run, centres, saved, dt), (run_h, centres_h, saved_h, dt_h) = runs
    res = _identity_residuals(run, centres, saved, dt, ns)
    res_h = _identity_residuals(run_h, centres_h, saved_h, dt_h, ns)
    records, rows = [], []
    mid, mid_h = centres[1], centres_h[1]
    for n in ns:
        r1, s1 = mean_se(res[(n, mid)])
        r2, s2 = mean_se(res_h[(n, mid_h)])
        rho, se_rho = 2.0 * r2 - r1, float(np.hypot(2.0 * s2, s1))
        records.append({"n": n, "t": mid * dt, "residual_dt": float(r1), "se_dt": float(s1), "residual_half_dt": float(r2),
                        "se_half_dt": float(s2), "extrapolated": float(rho), "se_extrapolated": se_rho})
        if n in (4.0, 64.0, 1024.0) or np.isinf(n):
            label = "inf" if np.isinf(n) else f"{n:.0f}"
            rows.append(metric_row(EXP, f"f_identity_2_51_n_{label}", float(abs(rho) / se_rho), cfg.MC_Z, 0.0,
                                   f"z-score of the first-order-extrapolated residual 2 r(dt/2) - r(dt) of d_t u_n = E[G'(S_n y)A_n S_n y] + 1/2 E Tr_(Gamma^n) G'' (t = {mid * dt:.3f}; r(dt) = {r1:.2e} +- {s1:.1e})"))
    finite = [n for n in ns if np.isfinite(n)]
    inf_idx = ns.index(np.inf)
    err_u, err_dt, err_rhs = [], [], []
    for n in finite:
        i = ns.index(n)
        du = [abs(float(np.mean(run["y_cv"][i][saved.index(c)] - run["y_cv"][inf_idx][saved.index(c)]))) for c in centres + [saved[-1]]]
        dd = []
        for c in centres:
            lhs_n, rhs_n = _window_stats(run["y_cv"][i], run["rhs"][i], saved, c, dt)
            lhs_i, rhs_i = _window_stats(run["y_cv"][inf_idx], run["rhs"][inf_idx], saved, c, dt)
            dd.append((abs(float(np.mean(lhs_n - lhs_i))), abs(float(np.mean(rhs_n - rhs_i)))))
        err_u.append(max(du))
        err_dt.append(max(d[0] for d in dd))
        err_rhs.append(max(d[1] for d in dd))
    table = pd.DataFrame({"n": finite, "sup_abs_u_n_minus_u": err_u, "sup_abs_dt_u_n_minus_dt_u": err_dt,
                          "sup_abs_integrand_n_minus_inf": err_rhs})
    big = table["n"] >= 4 * n_modes
    for col, label, nm in [("sup_abs_u_n_minus_u", "u_n_converges_to_u_2_26", "sup_t |u_n - u|"),
                           ("sup_abs_dt_u_n_minus_dt_u", "dt_u_n_converges_to_dt_u_2_59_2_69", "sup_t |d_t u_n - d_t u|"),
                           ("sup_abs_integrand_n_minus_inf", "rhs_2_51_converges_2_59_2_69", "sup_t |E[G'(S_n y)A_n S_n y + 1/2 Tr] - limit|")]:
        rows.append(metric_row(EXP, f"f_{label}_rate", _slope(table.loc[big, "n"], table.loc[big, col]), 0.2, -1.0,
                               f"slope of {nm} in n (n >= 4K, common random numbers); {table[col].iloc[0]:.2e} -> {table[col].iloc[-1]:.2e}"))
    return rows, pd.concat([pd.DataFrame(records), table], axis=1)


def _flow_inputs(f: dict[str, np.ndarray], n_modes: int) -> np.ndarray:
    """Initial states x, A x and the vectors B(x) f_j (first 2m+1 basis elements of U0) of the flows entering
    D_x u[A x] and the trace Tr_{B(x)} D^2 u."""
    x = f["x"][0]
    ax = ys.generator_multiplier(n_modes) * x
    basis = ys.u0_basis(n_modes, f["lam"])[: 2 * cfg.EXP2_TRACE_MODES + 1]
    bx = ys.inner(x, f["b"]) * f["gamma"] * basis
    return np.vstack([x, ax, bx])


def _kolmogorov_run(f: dict[str, np.ndarray], n_modes: int, dt: float, n_paths: int, rng: np.random.Generator
                    ) -> tuple[dict[str, np.ndarray], list[int], list[int], float]:
    """Simulate the flows of x, A x and B(x) f_j with common noise at the saved steps of ``_eval_steps``."""
    n_steps = round(cfg.EXP2_T / dt)
    centres, saved = _eval_steps(n_steps)
    run = ys.flow_projections(_flow_inputs(f, n_modes), f["b"], f["c"], f["gamma"], f["lam"], dt, n_steps, n_paths, rng,
                              saved, cfg.EXP2_PATH_CHUNK)
    return run, centres, saved, dt


def _kolmogorov_integrand(run: dict[str, np.ndarray]) -> np.ndarray:
    """Pathwise integrand cos<X^x,c><X^{Ax},c> - 1/2 sin<X^x,c> sum_j <X^{B(x)f_j},c>^2 of Eq. (2.47) (Lemma 2.3 with
    G = sin<., c>: D u[Ax] = E[G'(X^x) X^{Ax}], D^2 u[h]h = E[G''(X^x) X^h X^h])."""
    p = run["proj"]
    return np.cos(p[:, :, 0]) * p[:, :, 1] - 0.5 * np.sin(p[:, :, 0]) * np.sum(p[:, :, 2:] ** 2, axis=2)


def _richardson(residuals: list[np.ndarray]) -> tuple[float, float, float, float, float, float]:
    """(r(dt), se, r(dt/2), se, 2 r(dt/2) - r(dt), se) from the pathwise residuals of the runs with dt and dt/2."""
    m1, s1 = mean_se(residuals[0])
    m2, s2 = mean_se(residuals[1])
    return float(m1), float(s1), float(m2), float(s2), float(2.0 * m2 - m1), float(np.hypot(2.0 * s2, s1))


def _kolmogorov_rows(f: dict[str, np.ndarray], n_modes: int,
                     runs: list[tuple[dict[str, np.ndarray], list[int], list[int], float]]) -> tuple[list[dict], pd.DataFrame]:
    """Checks (e) and (g): the Kolmogorov equation (2.47) for u and the Black-Scholes equation (2.72) for
    V(t, x) = S(t-T) u(T-t, x) (payoff G = sin<., c> d), residuals extrapolated in dt."""
    d, rows, table = f["d"], [], []
    stats = []
    for run, centres, saved, dt in runs:
        rhs = _kolmogorov_integrand(run)
        stats.append([(c, *_window_stats(run["y_cv"], rhs, saved, c, dt)) for c in centres])
    dt0 = runs[0][3]
    for (c, lhs1, avg1), (_, lhs2, avg2) in zip(*stats):
        r1, s1, r2, s2, rho, se = _richardson([lhs1 - avg1, lhs2 - avg2])
        t_tau = c * dt0
        # V_t - A V = -u_tau S(-tau) d and D V[Ax], Tr D^2 V carry the factor S(-tau) d, so the residual of (2.72) is S(-tau) d times
        # the residual of (2.47); the t-derivative of V is differenced as a vector (u and S(-tau) d together) as a check.
        shift = ys.group_multiplier(-t_tau, n_modes) * d
        vec_res = ys.norm(rho * shift)
        table.append({"t": t_tau, "residual_dt": r1, "se_dt": s1, "residual_half_dt": r2, "se_half_dt": s2, "extrapolated": rho,
                      "se_extrapolated": se, "d_t_u_fd": float(lhs1.mean()), "abs_z_kolmogorov": abs(rho) / se,
                      "bs_residual_norm": float(vec_res), "bs_se_norm": float(se * ys.norm(shift))})
    tab = pd.DataFrame(table)
    rows.append(metric_row(EXP, "e_kolmogorov_2_47_residual_z", float(tab["abs_z_kolmogorov"].max()), cfg.MC_Z, 0.0,
                           f"max over t in (T/4, T/2, 3T/4) of |2 r(dt/2) - r(dt)| / se; r = central t-difference of u minus [D_x u[Ax] + 1/2 Tr_(B(x)) D^2 u] with {2 * cfg.EXP2_TRACE_MODES + 1} trace basis elements; x in D(A^2)"))
    no_trace = []
    for (run, centres, saved, dt) in runs[:1]:
        p = run["proj"]
        rhs_no_trace = np.cos(p[:, :, 0]) * p[:, :, 1]
        for c in centres:
            lhs, avg = _window_stats(run["y_cv"], rhs_no_trace, saved, c, dt)
            no_trace.append(abs(float(mean_se(lhs - avg)[0])) / float(mean_se(lhs - avg)[1]))
    rows.append(metric_row(EXP, "e_trace_term_is_resolved", max(0.0, cfg.MC_Z - min(no_trace)), 0.0, 0.0,
                           f"the residual without the trace term has |z| >= MC_Z at every t (min |z| = {min(no_trace):.1f}), i.e. the Monte Carlo resolution is sharp enough to detect the second-order term of (2.47)"))
    return rows, tab


def _bs_residual_vector(run: dict[str, np.ndarray], centre: int, saved: list[int], dt: float, f: dict[str, np.ndarray],
                        n_modes: int) -> tuple[np.ndarray, np.ndarray]:
    """Pathwise residual vectors of Eq. (2.72), V_t + D_x V[Ax] + 1/2 Tr_{B(x)} D^2 V - A V, for V(t, x) = S(t-T) u(T-t, x)
    with the payoff G = sin<., c> d, averaged over paths: (mean vector, per-component standard error), in Fourier coefficients.

    V is differenced as a vector, V_t = -(V(tau+) - V(tau-)) / (2 q dt) with tau = T - t, and A V is applied as the
    multiplier i k; the Kolmogorov terms enter through the same flows as in Eq. (2.47)."""
    q = cfg.EXP2_CV_HALF_WINDOW
    s0 = float(np.sin(ys.inner(f["x"][0], f["c"])))
    u = {j: s0 + run["y_cv"][saved.index(centre + j)] for j in (-q, 0, q)}
    shift = {j: ys.group_multiplier(-(centre + j) * dt, n_modes) * f["d"] for j in (-q, 0, q)}
    v_t = -(u[q][:, None] * shift[q] - u[-q][:, None] * shift[-q]) / (2.0 * q * dt)
    _, avg = _window_stats(run["y_cv"], _kolmogorov_integrand(run), saved, centre, dt)
    a_v = u[0][:, None] * ys.generator_multiplier(n_modes) * shift[0]
    res = v_t + avg[:, None] * shift[0] - a_v
    return res.mean(axis=0), np.sqrt(ys.weights(n_modes) * res.var(axis=0, ddof=1) / res.shape[0])


def _bs_rows(f: dict[str, np.ndarray], n_modes: int,
             runs: list[tuple[dict[str, np.ndarray], list[int], list[int], float]]) -> tuple[list[dict], pd.DataFrame]:
    """Check (g): residual of the Black-Scholes equation (2.72) and the terminal condition V(T, x) = G(x)."""
    table, rows = [], []
    for k, centre in enumerate(runs[0][1]):
        coarse = _bs_residual_vector(runs[0][0], runs[0][1][k], runs[0][2], runs[0][3], f, n_modes)
        fine = _bs_residual_vector(runs[1][0], runs[1][1][k], runs[1][2], runs[1][3], f, n_modes)
        mean = 2.0 * fine[0] - coarse[0]
        noise = float(np.sqrt(np.sum(ys.weights(n_modes) * (4.0 * fine[1] ** 2 + coarse[1] ** 2))))
        table.append({"t": runs[0][3] * centre, "bs_residual_norm_dt": float(ys.norm(coarse[0])), "bs_residual_norm_half_dt": float(ys.norm(fine[0])),
                      "bs_residual_norm_extrapolated": float(ys.norm(mean)), "bs_noise_norm": noise})
    tab = pd.DataFrame(table)
    rows.append(metric_row(EXP, "g_black_scholes_2_72_residual_norm", float(tab["bs_residual_norm_extrapolated"].max()),
                           float(cfg.MC_Z * tab["bs_noise_norm"].max()), 0.0,
                           "max over t of ||V_t + D_xV[Ax] + 1/2 Tr D^2V - AV||_H (V differenced as an H-valued function, A V by the multiplier i k), tolerance MC_Z times the Monte Carlo noise norm of the extrapolated residual vector"))
    run, _, saved, dt = runs[1]
    steps = [s for s in saved if 0 < s <= 4 * cfg.EXP2_CV_HALF_WINDOW + 4]
    s0 = np.sin(ys.inner(f["x"][0], f["c"]))
    gaps = np.array([ys.norm((s0 + run["y_cv"][saved.index(s)].mean()) * ys.group_multiplier(-s * dt, n_modes) * f["d"] - s0 * f["d"])
                     for s in steps])
    rows.append(metric_row(EXP, "g_terminal_condition_V_T_equals_G", _slope(np.array(steps) * dt, gaps), 0.25, 1.0,
                           f"||V(T - tau, x) - G(x)||_H -> 0 linearly as tau -> 0 (slope of log gap in log tau; gap {gaps[0]:.2e} at tau = {steps[0] * dt:.4f}); V(T, x) = G(x) holds by construction of the first grid point"))
    return rows, tab


def _scheme_kolmogorov_residual(f: dict[str, np.ndarray], n_modes: int, dt: float) -> float:
    """Residual of Eq. (2.47) for the quadratic payoff G(x) = <x, c>^2 at t = T/2 with u replaced by the exact scheme
    solution u^dt_j = E<X_j^x, c>^2: (u_{j+1} - u_{j-1}) / (2 dt) - 2 Q_j(x, A x) - sum_j Q_j(B(x) f_j, B(x) f_j)."""
    kb, kc, _ = ys.volatility_constants(f["b"], f["c"], f["gamma"], f["lam"])
    x, b, c = f["x"][0], f["b"], f["c"]
    n_steps = round(cfg.EXP2_T / dt)
    j = n_steps // 2
    q = lambda h, k: ys.scheme_quadratic_form(h, k, b, c, kb, kc, dt, n_steps)
    ax = ys.generator_multiplier(n_modes) * x
    bx = ys.inner(x, b) * f["gamma"] * ys.u0_basis(n_modes, f["lam"])
    trace = sum(q(h, h)[j] for h in bx)
    return float((q(x, x)[j + 1] - q(x, x)[j - 1]) / (2.0 * dt) - 2.0 * q(x, ax)[j] - trace)


def _deterministic_rows(f: dict[str, np.ndarray]) -> tuple[list[dict], pd.DataFrame, pd.DataFrame]:
    """Closed-form (Gaussian-moment) reference for Eq. (2.47): quadratic payoff <x, c>^2 has u(t, x) = Q_t(x, x) exactly.
    Returns metric rows, the residual-versus-K table and the residual-versus-dt / trace-truncation table."""
    full = periodic_fields(MAX_MODES)
    k_rows = []
    for k_modes in cfg.EXP2_K_LIST:
        sl = {name: full[name][..., : k_modes + 1] for name in ("b", "c")} | {"x": full["x"][0][: k_modes + 1]}
        lam, gamma = ys.noise_eigenvalues(k_modes, cfg.EXP2_NOISE_SCALE), ys.smoothing_multiplier(k_modes, cfg.EXP2_GAMMA_POWER)
        res = [ys.kolmogorov_residual_quadratic(t, sl["x"], sl["b"], sl["c"], gamma, lam) for t in (0.125, 0.25, 0.375)]
        k_rows.append({"K": k_modes, "max_abs_residual": float(np.max(np.abs(res)))})
    k_table = pd.DataFrame(k_rows)
    dt_rows = []
    for dt in cfg.EXP2_DT_LIST:
        dt_rows.append({"dt": dt, "scheme_residual_quadratic_payoff": abs(_scheme_kolmogorov_residual(f, f["x"].shape[-1] - 1, dt))})
    kb, kc, _ = ys.volatility_constants(f["b"], f["c"], f["gamma"], f["lam"])
    n_modes = f["x"].shape[-1] - 1
    basis = ys.u0_basis(n_modes, f["lam"])
    bx = ys.inner(f["x"][0], f["b"]) * f["gamma"] * basis
    parts = np.array([ys.quadratic_form(0.25, h, h, f["b"], f["c"], kb, kc) for h in bx])
    cum = np.cumsum(parts)
    modes_of = np.concatenate([[0], np.repeat(np.arange(1, n_modes + 1), 2)])
    tail = pd.DataFrame({"trace_modes_m": np.arange(1, n_modes + 1),
                         "trace_truncation_error": [abs(cum[-1] - cum[np.nonzero(modes_of == m)[0].max()]) for m in range(1, n_modes + 1)]})
    dt_table = pd.DataFrame(dt_rows)
    m_use = cfg.EXP2_TRACE_MODES
    tail_m = float(tail.loc[tail["trace_modes_m"] == m_use, "trace_truncation_error"].iloc[0])
    full_trace = float(cum[-1])
    rows = [
        metric_row(EXP, "e_kolmogorov_2_47_closed_form_quadratic_payoff", float(k_table["max_abs_residual"].max()), 1e-7, 0.0,
                   "G(x) = <x, c>^2: u = Q_t(x, x) known in closed form (Gaussian second moments of the mild solution); residual of (2.47) over K in EXP2_K_LIST and t in (T/4, T/2, 3T/4); the identity is exact for every K, the residual is the roundoff / central-difference level"),
        metric_row(EXP, "e_scheme_residual_rate_in_dt", _slope(dt_table["dt"], dt_table["scheme_residual_quadratic_payoff"]), 0.2, 1.0,
                   "residual of (2.47) for the exact second moment of the exponential scheme (quadratic payoff) is O(dt): slope in dt"),
        metric_row(EXP, "e_trace_truncation_error_at_used_modes", tail_m / full_trace, 1e-4, 0.0,
                   f"relative error of the trace sum with m = {m_use} noise modes (2m+1 basis elements of U0) used in the Monte Carlo residual (table exp2_trace_truncation)"),
    ]
    return rows, k_table, dt_table.merge(tail, how="outer", left_index=True, right_index=True)


def _lemma23_rows(f: dict[str, np.ndarray], n_modes: int, dt: float, n_paths: int,
                  rng: np.random.Generator) -> tuple[list[dict], pd.DataFrame]:
    """Check (d): Lemma 2.3, D_x u[h] = E[G'(X^x_t) X^h_t] and D^2_x u[h]k = E[G''(X^x_t) X^h_t X^k_t], against central
    finite differences of u in x with the same noise for all flows (the flows of x +- eps h, x +- eps k, x +- eps h +- eps k are
    simulated separately).  G(x) = sin<x, c> d is scalar in the coordinate d; the quadratic payoff <x, c>^2 is compared with
    the closed form u = Q_t(x, x) as an independent reference."""
    x, h, k, eps = f["x"][0], f["h"], f["k"], cfg.EXP2_FD_STEP
    signs = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
    inits = np.vstack([x, h, k] + [x + eps * (a * h + b * k) for a, b in signs])
    n_steps = round(cfg.EXP2_T / dt)
    saved = [n_steps // 2, n_steps]
    run = ys.flow_projections(inits, f["b"], f["c"], f["gamma"], f["lam"], dt, n_steps, n_paths, rng, saved, cfg.EXP2_PATH_CHUNK)
    kb, kc, _ = ys.volatility_constants(f["b"], f["c"], f["gamma"], f["lam"])
    records, rows = [], []
    for i, s in enumerate(saved):
        p = run["proj"][i]
        sin = np.sin(p)
        fd1 = (sin[:, 3] - sin[:, 4]) / (2.0 * eps)
        rep1 = np.cos(p[:, 0]) * p[:, 1]
        fd2 = (sin[:, 7] - sin[:, 8] - sin[:, 9] + sin[:, 10]) / (4.0 * eps**2)
        rep2 = -np.sin(p[:, 0]) * p[:, 1] * p[:, 2]
        t = s * dt
        for name, fd, rep in (("first", fd1, rep1), ("second", fd2, rep2)):
            m, se = mean_se(fd - rep)
            records.append({"t": t, "derivative": name, "fd_minus_representation": float(m), "se": float(se),
                            "representation": float(rep.mean())})
        q1 = 2.0 * p[:, 0] * p[:, 1]
        q2 = 2.0 * p[:, 1] * p[:, 2]
        ref1 = 2.0 * float(ys.quadratic_form(t, x, h, f["b"], f["c"], kb, kc))
        ref2 = 2.0 * float(ys.quadratic_form(t, h, k, f["b"], f["c"], kb, kc))
        for name, rep, ref in (("first_quadratic", q1, ref1), ("second_quadratic", q2, ref2)):
            m, se = mean_se(rep)
            records.append({"t": t, "derivative": name, "fd_minus_representation": float(m - ref), "se": float(se), "representation": float(m)})
    table = pd.DataFrame(records)
    for name, note in (("first", "D_x u[h] = E[G'(X^x) X^h] versus central difference of u in direction h"),
                       ("second", "D^2_x u[h]k = E[G''(X^x) X^h X^k] versus mixed central difference of u in directions h, k"),
                       ("first_quadratic", "G = <x,c>^2: E[G'(X^x)X^h] versus the closed form 2 Q_t(x, h)"),
                       ("second_quadratic", "G = <x,c>^2: E[G''(X^x) X^h X^k] versus the closed form 2 Q_t(h, k)")):
        sub = table[table["derivative"] == name]
        gap = float(sub["fd_minus_representation"].abs().max())
        tol = float(cfg.MC_Z * sub["se"].max() + (eps**2 if name in ("first", "second") else 0.0))
        rows.append(metric_row(EXP, f"d_lemma_2_3_{name}_derivative", gap, tol, 0.0,
                               f"{note}; max over t in (T/2, T), tolerance MC_Z * se (common random numbers) + eps^2 (eps = {eps:g}, truncation error of the differences)"))
    return rows, table


def _sample_size_table(run: dict[str, np.ndarray], centres: list[int], saved: list[int], dt: float) -> pd.DataFrame:
    """Standard error of the Kolmogorov residual at the middle centre as a function of the number of paths (rate ~ N^-1/2)."""
    lhs, avg = _window_stats(run["y_cv"], _kolmogorov_integrand(run), saved, centres[1], dt)
    n_total = lhs.shape[0]
    sizes = [n_total // 8, n_total // 4, n_total // 2, n_total]
    return pd.DataFrame({"paths": sizes, "se_residual": [float(mean_se((lhs - avg)[:m])[1]) for m in sizes]})


def _plot(tables: dict[str, pd.DataFrame]) -> None:
    """Static convergence figures of exp2."""
    y = tables["yosida"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].loglog(y["n"], y["sup_err_smooth"], "o-", label="sup error, smooth states")
    ax[0].loglog(y["n"], y["bound_smooth"], "k--", label="spectral bound")
    ax[0].loglog(y["n"], y["sup_err_rough"], "s-", label="sup error, rough state")
    ax[0].set(xlabel="Yosida parameter n", ylabel="sup_t ||(S_n(t) - S(t))x||", title="Lemma 2.1: strong convergence")
    ax[0].legend()
    c = tables["convergence"].dropna(subset=["sup_abs_u_n_minus_u"])
    ax[1].loglog(c["n"], c["sup_abs_u_n_minus_u"], "o-", label="sup_t |u_n - u|")
    ax[1].loglog(c["n"], c["sup_abs_dt_u_n_minus_dt_u"], "s-", label="sup_t |d_t u_n - d_t u|")
    ax[1].loglog(c["n"], c["sup_abs_integrand_n_minus_inf"], "^-", label="integrand of (2.51)")
    ax[1].set(xlabel="Yosida parameter n", ylabel="absolute error", title="Eqs. (2.26), (2.59), (2.69)")
    ax[1].legend()
    fig.tight_layout()
    save_figure(fig, "exp2_yosida_convergence")
    plt.close(fig)
    k, d, s = tables["kolmogorov"], tables["dt"], tables["samples"]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    ax[0].errorbar(k["t"], k["extrapolated"], yerr=cfg.MC_Z * k["se_extrapolated"], fmt="o", label="residual of (2.47), extrapolated")
    ax[0].plot(k["t"], k["d_t_u_fd"], "s--", label="d_t u")
    ax[0].axhline(0.0, color="k", lw=0.5)
    ax[0].set(xlabel="t (years)", ylabel="value", title="Kolmogorov equation (2.47)")
    ax[0].legend()
    dd = d.dropna(subset=["dt"])
    ax[1].loglog(dd["dt"], dd["scheme_residual_quadratic_payoff"], "o-", label="residual, quadratic payoff")
    ax[1].set(xlabel="time step dt (years)", ylabel="|residual|", title="Scheme residual of (2.47) vs dt")
    ax[1].legend()
    ax[2].loglog(s["paths"], s["se_residual"], "o-", label="se of residual")
    ax[2].loglog(s["paths"], s["se_residual"].iloc[-1] * np.sqrt(s["paths"].iloc[-1] / s["paths"]), "k--", label="N^-1/2")
    ax[2].set(xlabel="number of paths", ylabel="standard error", title="Monte Carlo resolution")
    ax[2].legend()
    fig.tight_layout()
    save_figure(fig, "exp2_kolmogorov_residuals")
    plt.close(fig)


def run(full: bool = False, quick: bool = False) -> pd.DataFrame:
    """Run all checks of exp2 and write metrics, convergence tables and figures."""
    n_modes, dt, n_paths = _sizes(full, quick)
    f = _setup(n_modes)
    rng = make_rng(offset=OFFSET)
    ns = [float(n) for n in cfg.EXP2_YOSIDA_N] + [np.inf]
    rows, tables = [], {}
    r, tables["yosida"] = _yosida_rows(f, n_modes)
    rows += r
    r, tables["scheme"] = _scheme_rows(f, n_modes, dt, n_paths, rng)
    rows += r
    ymc = [_yosida_mc(f, n_modes, d, n_paths, rng, ns) for d in (dt, dt / 2.0)]
    runs_y = [(run_, centres, saved, d) for (run_, centres, saved), d in zip(ymc, (dt, dt / 2.0))]
    r, tables["hs"] = _lemma22_rows(f, n_modes, dt, ymc[0][0], ymc[0][1], ymc[0][2], ns)
    rows += r
    r, tables["convergence"] = _convergence_rows(runs_y, ns, n_modes)
    rows += r
    del ymc, runs_y
    r, tables["lemma23"] = _lemma23_rows(f, n_modes, dt, n_paths, rng)
    rows += r
    runs_k = [_kolmogorov_run(f, n_modes, d, n_paths, rng) for d in (dt, dt / 2.0)]
    r, tables["kolmogorov"] = _kolmogorov_rows(f, n_modes, runs_k)
    rows += r
    r, tables["black_scholes"] = _bs_rows(f, n_modes, runs_k)
    rows += r
    tables["samples"] = _sample_size_table(runs_k[1][0], runs_k[1][1], runs_k[1][2], dt / 2.0)
    r, tables["k"], tables["dt"] = _deterministic_rows(f)
    rows += r
    for name, tab in tables.items():
        save_table(tab, f"exp2_convergence_{name}")
    _plot(tables)
    return save_metrics(rows, EXP)


if __name__ == "__main__":
    run_cli(lambda full: run(full), "exp2: Yosida approximations, Kolmogorov and Black-Scholes equations on L2(0, 2 pi)")
