"""exp8: geometric Brownian motion in Hilbert space (Section 4.1, Theorem 4.1, (4.1)-(4.24)): coordinates, series
convergence, Girsanov shift (4.13), risk-neutral dynamics (4.12) and martingale property (4.14), uniqueness (4.18) and the
parameter studies (4.20)-(4.24)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import zeta

from data.generate_synthetic import diagonal_market
from src import config, diagonal_gbm as gbm
from src.common import make_rng, mean_se, metric_row, run_cli, save_figure, save_metrics, save_table

NAME = "exp8"
T = config.T_MATURITY


def _sizes(full: bool, quick: bool) -> tuple[int, int]:
    """(coordinates, paths) of the Monte Carlo checks."""
    if quick:
        return config.EXP8_N_COORD_QUICK, config.EXP8_N_PATHS_QUICK
    return config.EXP8_N_COORD, config.EXP8_N_PATHS_PAPER if full else config.EXP8_N_PATHS_RUN


def _chunks(n_paths: int) -> list[int]:
    sizes = [config.EXP8_CHUNK] * (n_paths // config.EXP8_CHUNK)
    return sizes + ([n_paths % config.EXP8_CHUNK] if n_paths % config.EXP8_CHUNK else [])


def _z_row(rows: list[dict], check: str, z: np.ndarray, n_tests: int, note: str) -> None:
    rows.append(metric_row(NAME, check, float(np.max(np.abs(z))), gbm.familywise_z(n_tests), 0.0,
                           f"max |z| over {n_tests} tests, family-wise level of MC_Z; {note}"))


def trace_class_rows(rows: list[dict]) -> pd.DataFrame:
    """Check 1: partial sums of lam_i and x_i^2 lam_i stabilise (Q trace class, Sigma(x) Hilbert-Schmidt on U0)."""
    n = config.EXP8_N_SERIES
    mk = diagonal_market(n, config.EXP8_VOL1, x_power=config.EXP8_X_POWER)
    lam, x0 = mk["lam"], mk["x0"]
    ps = gbm.partial_sums(lam)
    hs = gbm.partial_sums(x0**2 * lam)
    limit = config.EXP8_VOL1**2 * np.pi**2 / 6.0
    rows.append(metric_row(NAME, "trace_Q_partial_sum_plus_zeta_tail", ps[-1] + config.EXP8_VOL1**2 * zeta(2.0, n + 1), 1e-12, limit,
                           "tr Q = vol1^2 pi^2/6; sum_{i<=N} lam_i + vol1^2 Hurwitz-zeta tail"))
    rows.append(metric_row(NAME, "trace_Q_cauchy_tail", ps[-1] - ps[n // 2 - 1], config.EXP8_VOL1**2 / (n // 2), 0.0,
                           "partial sums stabilise: |S_N - S_{N/2}| <= vol1^2 / (N/2)"))
    rows.append(metric_row(NAME, "hs_norm_sigma_partial_sum", hs[-1] - hs[n // 2 - 1], config.EXP8_VOL1**2 / (n // 2), 0.0,
                           "||Sigma(x)||_HS(U0,H)^2 = sum x_i^2 lam_i converges for x in H"))
    return pd.DataFrame({"N": config.EXP8_N_LIST, "trace_Q": [ps[k - 1] for k in config.EXP8_N_LIST],
                         "hs_sigma_sq": [hs[k - 1] for k in config.EXP8_N_LIST]})


def series_study_rows(rows: list[dict]) -> tuple[pd.DataFrame, dict]:
    """Check 7: parameter studies (a), (b), (c) of (4.20)-(4.24) with closed-form partial sums."""
    n, nl = config.EXP8_N_SERIES, config.EXP8_N_LIST
    mk = diagonal_market(n, vol1=1.0, x_power=config.EXP8_X_POWER)
    sa = gbm.partial_sums((mk["mu"] - mk["r"])**2 / mk["lam"])
    rows.append(metric_row(NAME, "study_a_partial_sum_plus_zeta_tail", sa[-1] + zeta(2.0, n + 1), 1e-9, np.pi**2 / 6.0,
                           "lam_i = 1/i^2, mu_i = r_i + 1/i^2: sum (mu-r)^2/lam -> pi^2/6 (4.21)"))
    data: dict = {"a": sa}
    table = {"N": nl, "a": [sa[k - 1] for k in nl]}
    growth = []
    for rate in config.EXP8_RATES_B:
        sb = gbm.partial_sums(gbm.shift_terms_counterexample(rate, n))
        closed = np.array([gbm.counterexample_closed_form(rate, k) for k in nl])
        err = np.max(np.abs(np.array([sb[k - 1] for k in nl]) / closed - 1.0))
        rows.append(metric_row(NAME, f"study_b_closed_form_r{rate}", err, 1e-9, 0.0,
                               "partial sums of (1 - r i)^2 against n - r n(n+1) + r^2 n(n+1)(2n+1)/6"))
        slope = np.log10(sb[n - 1] / sb[n // 10 - 1])
        rows.append(metric_row(NAME, f"study_b_growth_exponent_r{rate}", slope, 0.05, 1.0 if rate == 0.0 else 3.0,
                               "log10 S(10^5)/S(10^4): linear growth for r = 0, cubic r^2 N^3/3 for r > 0 (4.24)"))
        if rate > 0.0:
            rows.append(metric_row(NAME, f"study_b_cubic_ratio_r{rate}", sb[-1] / (rate**2 * n**3 / 3.0), 1e-2, 1.0,
                                   "S(N) / (r^2 N^3 / 3) at N = 10^5"))
        table[f"b_r{rate}"] = [sb[k - 1] for k in nl]
        growth.append((rate, sb))
    data["b"] = growth
    lam = 1.0 / np.arange(1, 61, dtype=float)**2
    mu = 0.03 + 0.0 * lam
    a_geo = config.EXP8_FLEX_GEO**np.arange(1, 61)
    sc_geo = gbm.partial_sums(gbm.shift_terms_flexible(a_geo, lam, mu))
    rows.append(metric_row(NAME, "study_c_geometric_sum", sc_geo[-1], 1e-12, np.sum(a_geo**2),
                           "a_i = 0.5^i: (4.11) computed from r_i = mu_i + sqrt(lam_i) a_i equals sum a_i^2 = 1/3"))
    lam_p = 1.0 / np.arange(1, n + 1, dtype=float)**2
    a_pol = 1.0 / np.arange(1, n + 1, dtype=float)
    sc_pol = gbm.partial_sums(gbm.shift_terms_flexible(a_pol, lam_p, 0.03 + 0.0 * lam_p))
    rows.append(metric_row(NAME, "study_c_polynomial_sum", sc_pol[-1], 1e-9, np.sum(a_pol**2),
                           "a_i = 1/i: sum (r-mu)^2/lam equals sum a_i^2"))
    rows.append(metric_row(NAME, "study_c_polynomial_limit", sc_pol[-1] + zeta(2.0, n + 1), 1e-9, np.pi**2 / 6.0, "limit pi^2/6"))
    table["c_geometric_a"] = [sc_geo[min(k, 60) - 1] for k in nl]
    table["c_polynomial_a"] = [sc_pol[k - 1] for k in nl]
    data["c"] = (sc_geo, sc_pol)
    return pd.DataFrame(table), data


def gbm_recovery_rows(rows: list[dict], rng: np.random.Generator, n: int, n_paths: int) -> pd.DataFrame:
    """Checks 2 and 5 (direct Q simulation): OLS recovery of drift and volatility of log X^i under P and under Q."""
    mk = diagonal_market(n, config.EXP8_VOL1, x_power=config.EXP8_X_POWER)
    lam, mu, r, x0 = mk["lam"], mk["mu"], mk["r"], mk["x0"]
    dt = T / config.EXP8_N_STEPS
    out = {}
    for label, drift in (("P", mu), ("Q", r)):
        count, s1, s2 = 0, np.zeros(n), np.zeros(n)
        for size in _chunks(n_paths):
            c, a, b = gbm.log_increment_stats(gbm.simulate_gbm(rng, size, config.EXP8_N_STEPS, T, x0, drift, lam)[0])
            count, s1, s2 = count + c, s1 + a, s2 + b
        fit = gbm.ols_gbm_fit(count, s1, s2, dt)
        zd = (fit["log_drift"] - (drift - 0.5 * lam)) / fit["se_log_drift"]
        zv = (fit["vol"] - np.sqrt(lam)) / fit["se_vol"]
        _z_row(rows, f"ols_log_drift_{label}", zd, n, f"drift {'mu' if label == 'P' else 'r'}_i - lam_i/2 of log X^i (4.7), (4.12)")
        _z_row(rows, f"ols_volatility_{label}", zv, n, "volatility sqrt(lam_i)")
        out[label] = fit
    fit = out["P"]
    return pd.DataFrame({"i": np.arange(1, n + 1), "lam": lam, "mu": mu, "log_drift_true": mu - 0.5 * lam,
                         "log_drift_ols": fit["log_drift"], "se_log_drift": fit["se_log_drift"],
                         "vol_true": np.sqrt(lam), "vol_ols": fit["vol"], "se_vol": fit["se_vol"]})


def series_mc_rows(rows: list[dict], rng: np.random.Generator, n: int, n_paths: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Check 3: E||X_t||^2 = sum x_i^2 exp((2 mu_i + lam_i) t) against Monte Carlo, closed-form tails, pathwise tails."""
    mk = diagonal_market(n, config.EXP8_VOL1, x_power=config.EXP8_X_POWER)
    lam, mu, x0 = mk["lam"], mk["mu"], mk["x0"]
    steps = config.EXP8_N_STEPS
    idx = {0.5 * T: steps // 2, T: steps}
    norms = {k: [] for k in idx}
    tail_list = [k for k in config.EXP8_TAIL_N_LIST if k <= 0.8 * n]
    tails = {k: [] for k in tail_list}
    for size in _chunks(n_paths):
        x = gbm.simulate_gbm(rng, size, steps, T, x0, mu, lam)[0]
        for t, k in idx.items():
            norms[t].append((x[:, k, :]**2).sum(axis=1))
        sq = x[:, steps, :]**2
        for k in tails:
            tails[k].append(sq[:, k:].sum(axis=1))
    table = []
    for t, k in idx.items():
        m, se = mean_se(np.concatenate(norms[t]))
        terms = gbm.second_moment_terms(x0, mu, lam, t)
        no_lam = float(np.sum(x0**2 * np.exp(2.0 * mu * t)))
        rows.append(metric_row(NAME, f"second_moment_t{t}", m, config.MC_Z * se, terms.sum(),
                               "closed form sum x_i^2 exp((2 mu_i + lam_i) t); MC mean of ||X_t||^2"))
        table.append({"t": t, "mc_mean": m, "mc_se": se, "closed_form": terms.sum(),
                      "closed_form_without_lam_term": no_lam, "z_with_lam": (m - terms.sum()) / se,
                      "z_without_lam": (m - no_lam) / se})
    terms_t = gbm.second_moment_terms(x0, mu, lam, T)
    tail_cf = gbm.tail_sums(terms_t)
    tail_rows, zs = [], []
    for k in tail_list:
        v = np.concatenate(tails[k])
        m, se = mean_se(v)
        zs.append((m - tail_cf[k]) / se)
        tail_rows.append({"N": k, "closed_form_tail": tail_cf[k], "mc_tail_mean": m, "mc_tail_se": se,
                          "max_over_paths": v.max(), "max_over_closed_form": v.max() / tail_cf[k]})
    _z_row(rows, "tail_second_moment", np.array(zs), len(zs), "E sum_{i>N} (X^i_T)^2 against the closed-form tail")
    ratio = tail_rows[-1]["max_over_closed_form"]
    rows.append(metric_row(NAME, "pathwise_tail_vanishes", ratio, 4.0, 1.0,
                           "largest pathwise tail norm^2 at the last N over its expectation (no path carries a heavy tail); tails decrease in N"))
    decreasing = all(tail_rows[j]["max_over_paths"] > tail_rows[j + 1]["max_over_paths"] for j in range(len(tail_rows) - 1))
    rows.append(metric_row(NAME, "pathwise_tail_decreasing", float(decreasing), 0.0, 1.0, "max over paths of the tail norm^2 decreases in N"))
    n_inf = config.EXP8_N_SERIES
    mk_inf = diagonal_market(n_inf, config.EXP8_VOL1, x_power=config.EXP8_X_POWER)
    terms = gbm.second_moment_terms(mk_inf["x0"], mk_inf["mu"], mk_inf["lam"], T)
    bound = np.exp(np.max(2.0 * mk_inf["mu"] + mk_inf["lam"]) * T) / (n_inf // 2)
    rows.append(metric_row(NAME, "second_moment_series_tail", terms[n_inf // 2:].sum(), bound, 0.0,
                           "sum_{i>N/2} x_i^2 exp((2 mu_i + lam_i) T) <= e^{c T} sum_{i>N/2} i^-2: series converges"))
    return pd.DataFrame(table), pd.DataFrame(tail_rows)


def _girsanov_market(n: int) -> dict[str, np.ndarray]:
    return diagonal_market(n, config.EXP8_VOL1, x_power=config.EXP8_X_POWER, mu_gap_power=config.EXP8_MU_GAP_POWER_GIRSANOV)


def girsanov_rows(rows: list[dict], rng: np.random.Generator, n: int, n_paths: int) -> pd.DataFrame:
    """Check 4: shift (4.13), its norm (4.11), the identity Sigma(x) theta = (M - A) x and E^P[dQ/dP] = 1."""
    mk = _girsanov_market(n)
    lam, mu, r = mk["lam"], mk["mu"], mk["r"]
    theta, eta = gbm.girsanov_shift(mu, r, lam)
    norm_sq = float(eta @ eta)
    exact = config.EXP8_VOL1**1.2 * (zeta(1.2) - zeta(1.2, n + 1))
    rows.append(metric_row(NAME, "girsanov_norm_sq", norm_sq, 1e-10 * exact, exact,
                           "||theta||^2_U0 = sum lam_i^0.6 = vol1^1.2 (zeta(1.2) - Hurwitz tail) (4.11)"))
    err = max(float(np.max(np.abs(np.diag(x) @ theta - (mu - r) * x))) for x in rng.uniform(0.5, 2.0, size=(50, n)))
    rows.append(metric_row(NAME, "sigma_x_theta_equals_M_minus_A_x", err, 1e-14, 0.0, "diag(x) theta = (M - A) x at 50 random states"))
    z = np.concatenate([np.exp(gbm.girsanov_log_density(rng.standard_normal((size, n)) * np.sqrt(T), eta, T))
                        for size in _chunks(n_paths)])
    m, se = mean_se(z)
    rows.append(metric_row(NAME, "girsanov_density_mean", m, config.MC_Z * se, 1.0, "E^P[dQ/dP] = 1"))
    m2, se2 = mean_se(z**2)
    rows.append(metric_row(NAME, "girsanov_density_second_moment", m2, config.MC_Z * se2, np.exp(norm_sq * T),
                           "E^P[(dQ/dP)^2] = exp(||theta||^2 T) (Novikov / L2 moment)"))
    return pd.DataFrame([{"norm_sq_theta": norm_sq, "norm_sq_closed_form": exact, "mean_density": m, "se_density": se,
                          "second_moment": m2, "second_moment_closed_form": np.exp(norm_sq * T), "se_second_moment": se2}])


def _accumulate(acc: np.ndarray, values: np.ndarray) -> None:
    """Add the per-coordinate sum and sum of squares of ``values`` (paths, n) to ``acc`` (2, n)."""
    acc[0] += values.sum(axis=0)
    acc[1] += (values**2).sum(axis=0)


def martingale_rows(rows: list[dict], rng: np.random.Generator, n: int, n_paths: int) -> pd.DataFrame:
    """Check 5: E^Q[e^{-r_i t} X^i_t] = x_i by direct Q simulation and by importance weighting under P; time strata."""
    mk = _girsanov_market(n)
    lam, mu, r, x0 = mk["lam"], mk["mu"], mk["r"], mk["x0"]
    eta = gbm.girsanov_shift(mu, r, lam)[1]
    steps, times = config.EXP8_N_STEPS, np.linspace(0.0, T, config.EXP8_N_STEPS + 1)
    ks = (steps // 4, steps // 2, steps)
    direct = {k: np.zeros((2, n)) for k in ks}
    weighted = {k: np.zeros((2, n)) for k in ks}
    strata_f, strata_y = [], []
    for size in _chunks(n_paths):
        xq = gbm.simulate_gbm(rng, size, steps, T, x0, r, lam)[0]
        disc = xq / x0 * np.exp(-r * times[None, :, None])
        for k in ks:
            _accumulate(direct[k], disc[:, k, :])
        strata_f.append(disc[:, steps // 2, :5].copy())
        strata_y.append(disc[:, steps, :5] - disc[:, steps // 2, :5])
        xp, bp = gbm.simulate_gbm(rng, size, steps, T, x0, mu, lam)
        for k in ks:
            w = np.exp(gbm.girsanov_log_density(bp[:, k, :], eta, times[k]))
            _accumulate(weighted[k], w[:, None] * xp[:, k, :] / x0 * np.exp(-r * times[k]))
    table = []
    for label, store in (("direct_Q", direct), ("weighted_P", weighted)):
        zs = []
        for k in ks:
            m = store[k][0] / n_paths
            se = np.sqrt((store[k][1] / n_paths - m**2) / (n_paths - 1))
            zs.append((m - 1.0) / se)
            table.append({"method": label, "t": times[k], "max_abs_z": float(np.max(np.abs(zs[-1]))),
                          "mean_abs_deviation": float(np.mean(np.abs(m - 1.0)))})
        _z_row(rows, f"martingale_{label}", np.array(zs), n * len(ks), "E[e^{-r_i t} X^i_t / x_i] = 1 (4.14) at t in {T/4, T/2, T}")
    f, y = np.concatenate(strata_f), np.concatenate(strata_y)
    zs = np.array([gbm.binned_mean_z(f[:, i], y[:, i]) for i in range(f.shape[1])])
    _z_row(rows, "martingale_conditional_strata", zs, 25, "E[M_T - M_{T/2} | X_{T/2} quintile] = 0 for the first five coordinates")
    return pd.DataFrame(table)


def uniqueness_rows(rows: list[dict], rng: np.random.Generator, n: int) -> pd.DataFrame:
    """Check 6: X^i_t != 0, unique solution of X^i (mu_i - r_i - theta~_i) = 0 (4.18) and the contrast with x^i = 0."""
    mk = _girsanov_market(n)
    lam, mu, r, x0 = mk["lam"], mk["mu"], mk["r"], mk["x0"]
    theta = mu - r
    x = gbm.simulate_gbm(rng, 2_000, config.EXP8_N_STEPS, T, x0, mu, lam)[0]
    rows.append(metric_row(NAME, "positivity_count", float(np.sum(x <= 0.0)), 0.0, 0.0,
                           f"number of (path, time, coordinate) with X^i_t <= 0; min relative state {np.min(x / x0):.3e}"))
    sol, rank, res = gbm.solve_shift(x[:config.EXP8_N_UNIQ_STATES, -1, :], mu, r)
    rows.append(metric_row(NAME, "uniqueness_rank", float(rank), 0.0, float(n), "rank of the stacked system diag(X_t^k) theta~ = (mu - r) X_t^k"))
    rows.append(metric_row(NAME, "uniqueness_solution_error", np.max(np.abs(sol - theta)) / np.max(np.abs(theta)), 1e-10, 0.0,
                           "relative error of the least-squares solution against theta (4.13)"))
    rows.append(metric_row(NAME, "uniqueness_residual", res, 1e-14, 0.0, "residual of the least-squares solution"))
    k = config.EXP8_N_ZERO_COORD
    x0z = x0.copy()
    x0z[:k] = 0.0
    xz = gbm.simulate_gbm(rng, config.EXP8_N_UNIQ_STATES, config.EXP8_N_STEPS, T, x0z, mu, lam)[0][:, -1, :]
    solz, rankz, _ = gbm.solve_shift(xz, mu, r)
    rows.append(metric_row(NAME, "contrast_rank_deficiency", float(rankz), 0.0, float(n - k), "x^i = 0 for the first coordinates: X^i stays 0, rank n - k"))
    mats, rhs = gbm.uniqueness_system(xz, mu, r)
    other = theta.copy()
    other[:k] += 1.0
    rows.append(metric_row(NAME, "contrast_nonunique_residual", np.linalg.norm(mats @ other - rhs), 1e-14, 0.0,
                           "theta + 1 on the zero coordinates also solves the equations: no uniqueness"))
    rows.append(metric_row(NAME, "contrast_min_norm_differs", np.linalg.norm(solz - theta), 1e-9, float(np.linalg.norm(theta[:k])),
                           "the minimum-norm solution drops the unidentified components of theta"))
    return pd.DataFrame([{"case": "all x^i > 0", "rank": rank, "n": n, "residual": res},
                         {"case": f"{k} coordinates with x^i = 0", "rank": rankz, "n": n, "residual": 0.0}])


def _figures(series: dict, recovery: pd.DataFrame, tails: pd.DataFrame) -> None:
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    n = np.arange(1, config.EXP8_N_SERIES + 1)
    ax[0].semilogx(n, series["a"], label="(a) lam=1/i^2, mu=r+1/i^2")
    ax[0].axhline(np.pi**2 / 6.0, color="k", ls="--", label="pi^2/6")
    ax[0].set(title="Study (a): partial sums of (4.11)", xlabel="N", ylabel="sum_{i<=N} (mu_i-r_i)^2/lam_i")
    for rate, sb in series["b"]:
        ax[1].loglog(n, sb, label=f"r = {rate}")
    ax[1].set(title="Study (b): divergence (4.23)-(4.24)", xlabel="N", ylabel="partial sum")
    sc_geo, sc_pol = series["c"]
    ax[2].semilogx(n, sc_pol, label="a_i = 1/i")
    ax[2].semilogx(np.arange(1, sc_geo.size + 1), sc_geo, label="a_i = 0.5^i")
    ax[2].set(title="Study (c): flexibility, sum equals sum a_i^2", xlabel="N", ylabel="partial sum")
    for a in ax:
        a.legend()
    save_figure(fig, f"{NAME}_series")
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for a, (c, c_true, c_est, c_se, lab) in zip(ax[:2], (("i", "log_drift_true", "log_drift_ols", "se_log_drift", "log-drift mu_i - lam_i/2"),
                                                        ("i", "vol_true", "vol_ols", "se_vol", "volatility sqrt(lam_i)"))):
        a.errorbar(recovery[c], (recovery[c_est] - recovery[c_true]) / recovery[c_se], fmt="o", ms=3)
        a.axhline(0.0, color="k")
        a.set(title=f"OLS recovery: {lab}", xlabel="coordinate i", ylabel="z-score (estimate - truth)/se")
    ax[2].loglog(tails["N"], tails["closed_form_tail"], "o-", label="closed form")
    ax[2].loglog(tails["N"], tails["mc_tail_mean"], "s--", label="Monte Carlo mean")
    ax[2].loglog(tails["N"], tails["max_over_paths"], "^:", label="max over paths")
    ax[2].set(title="Tail of the series (4.7): sum_{i>N} (X^i_T)^2", xlabel="N", ylabel="tail")
    ax[2].legend()
    save_figure(fig, f"{NAME}_gbm")


def run(full: bool = False, quick: bool = False) -> pd.DataFrame:
    """Run all exp8 checks; returns the metric table."""
    n, n_paths = _sizes(full, quick)
    rng = make_rng(offset=8)
    rows: list[dict] = []
    save_table(trace_class_rows(rows), f"{NAME}_trace_class")
    series_table, series = series_study_rows(rows)
    save_table(series_table, f"{NAME}_series_partial_sums")
    recovery = gbm_recovery_rows(rows, rng, n, n_paths)
    save_table(recovery, f"{NAME}_gbm_recovery")
    moments, tails = series_mc_rows(rows, rng, n, n_paths)
    save_table(moments, f"{NAME}_second_moment")
    save_table(tails, f"{NAME}_tail_convergence")
    save_table(girsanov_rows(rows, rng, n, n_paths), f"{NAME}_girsanov")
    save_table(martingale_rows(rows, rng, n, n_paths), f"{NAME}_martingale")
    save_table(uniqueness_rows(rows, rng, n), f"{NAME}_uniqueness")
    _figures(series, recovery, tails)
    return save_metrics(rows, NAME)


if __name__ == "__main__":
    run_cli(lambda full: run(full), "exp8: geometric Brownian motion in Hilbert space (Section 4.1)")
