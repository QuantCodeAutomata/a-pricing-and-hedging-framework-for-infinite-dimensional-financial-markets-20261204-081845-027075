"""exp7: market completeness (Section 3.2): closed-form martingale integrand Z (3.7)-(3.9), replication operator
T = Z (R^*R)^{-1} R^* (3.27), replication in truncated markets (3.35)-(3.37), asymptotic completeness, incompleteness of the
infinite-dimensional market (Lemma 3.5 / Proposition 3.6) and Theorem 3.7."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from data.generate_synthetic import coefficient_sequence, diagonal_market, strikes
from src import completeness as cp, config
from src.common import make_rng, mean_se, metric_row, run_cli, save_figure, save_metrics, save_table

NAME = "exp7"
CLAIMS = ("call", "linear_poly", "linear_geo", "incomplete")


def _market(n: int) -> dict[str, np.ndarray]:
    return diagonal_market(n, vol1=config.EXP7_VOL1, lam_power=config.EXP7_LAM_POWER, mu_gap_power=config.EXP7_ALPHA_MU_GAP)


def claim_arrays(name: str, mk: dict) -> tuple[str, np.ndarray, np.ndarray, np.ndarray]:
    """(kind, a, strike, offset) of a named diagonal claim in the market ``mk``."""
    n, x0, r = mk["x0"].size, mk["x0"], mk["r"]
    zeros = np.zeros(n)
    if name == "call":
        return "call", np.ones(n), strikes(x0, config.EXP7_STRIKE_MONEYNESS), zeros
    if name == "linear_poly":
        return "linear", coefficient_sequence(n, "polynomial", config.EXP7_POLY_RATE), zeros, zeros
    if name == "linear_geo":
        return "linear", coefficient_sequence(n, "geometric", config.EXP7_GEO_RATE), zeros, zeros
    c = np.arange(1, n + 1, dtype=float)**config.EXP7_INCOMPLETE_POWER
    return "linear", c, zeros, c * x0 * np.exp(r * config.T_MATURITY)


def _slope(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def _n_list(n_max: int) -> list[int]:
    out = [1]
    while out[-1] * 2 < n_max:
        out.append(out[-1] * 2)
    return out + [n_max]


def clark_ocone_rows(rng: np.random.Generator, n_inner: int) -> list[dict]:
    """Closed-form Z(s) against the Clark-Ocone representation Z^i_s = E[D^{(i)}_s M^i_T | F_s] by nested Monte Carlo."""
    n = config.EXP7_N_CO_COORD
    mk = _market(n)
    lam, r, x0, horizon = mk["lam"], mk["r"], mk["x0"], config.T_MATURITY
    zs = []
    for name in ("call", "linear_poly", "incomplete"):
        kind, a, strike, offset = claim_arrays(name, mk)
        for s in (0.3, 0.7):
            for z_state in np.linspace(-1.5, 1.5, config.EXP7_N_CO_STATES):
                xs = x0 * np.exp((r - 0.5 * lam) * s + np.sqrt(lam * s) * z_state)
                closed = cp.martingale_integrand(kind, s, xs, r, lam, a, strike, horizon)
                inner = rng.standard_normal(n_inner)[:, None]
                xt = xs * np.exp((r - 0.5 * lam) * (horizon - s) + np.sqrt(lam * (horizon - s)) * inner)
                co = np.exp(-r * horizon) * cp.payoff_derivative(kind, xt, a, strike) * np.sqrt(lam) * xt
                mu, se = mean_se(co)
                zs.append(np.max(np.abs(mu - closed) / se))
    return [metric_row(NAME, "clark_ocone_closed_form_Z_max_z", max(zs), config.MC_Z, 0.0,
                       f"Z^i(s) = e^(-r_i s) D_xV_i sqrt(lam_i) X^i_s vs E[e^(-r_i T) g_i'(X^i_T) sqrt(lam_i) X^i_T | F_s]; {len(zs)} (claim,s,state) cells x {n} coordinates")]


def isometry_rows(rng: np.random.Generator, n_paths: int) -> list[dict]:
    """E int_0^T ||Z_s||^2_{L2(U0,H)} ds (closed-form Z, midpoint rule in s) = E||M_T - M_0||^2 = sum_i e^{-2 r_i T} Var(xi^i)."""
    n = config.EXP7_N_MC_COORD
    mk = _market(n)
    lam, r, x0, horizon = mk["lam"], mk["r"], mk["x0"], config.T_MATURITY
    n_t = config.EXP7_N_ISO_TIMES
    times = (np.arange(n_t) + 0.5) * horizon / n_t
    rows = []
    for name in ("call", "linear_poly", "linear_geo", "incomplete"):
        kind, a, strike, offset = claim_arrays(name, mk)
        _, var = cp.terminal_moments(kind, x0, r, lam, a, strike, offset, horizon)
        target = np.exp(-2 * r * horizon) * var
        z_scores = []
        lhs_total = 0.0
        for i in range(n):
            xs = x0[i] * np.exp((r[i] - 0.5 * lam[i]) * times + np.sqrt(lam[i] * times) * rng.standard_normal((n_paths, n_t)))
            zi = cp.martingale_integrand(kind, times, xs, r[i], lam[i], a[i], strike[i], horizon)
            sample = (zi**2).mean(axis=1) * horizon
            mu, se = mean_se(sample)
            z_scores.append(abs(mu - target[i]) / se)
            lhs_total += mu
        rows.append(metric_row(NAME, f"ito_isometry_{name}_max_z", max(z_scores), config.MC_Z, 0.0,
                               f"E int ||Z||^2 ds = {lhs_total:.5g} vs sum e^(-2rT)Var = {target.sum():.5g}, {n} coordinates"))
    return rows


def operator_rows(rng: np.random.Generator, n_op: int, n_states: int) -> list[dict]:
    """T R = Z (3.27), phi = S T solves (3.10), T depends on X^n only, theta (3.15)."""
    mk = _market(n_op)
    lam, r, x0, horizon = mk["lam"], mk["r"], mk["x0"], config.T_MATURITY
    kind, a, strike, offset = claim_arrays("call", mk)
    tr_err = phi_err = dep_err = theta_err = theta_norm_err = 0.0
    for n in _n_list(n_op):
        for _ in range(n_states):
            s = rng.uniform(0.2, 0.8)
            x = x0 * np.exp((r - 0.5 * lam) * s + np.sqrt(lam * s) * rng.standard_normal(n_op))
            z = cp.martingale_integrand(kind, s, x, r, lam, a, strike, horizon)
            z_cols = np.zeros((n_op, n))
            z_cols[np.arange(n), np.arange(n)] = z[:n]
            r_mat = cp.risky_matrix(x, lam, n)
            t_op = cp.replication_operator(z_cols, r_mat)
            tr_err = max(tr_err, np.linalg.norm(t_op @ r_mat - z_cols) / np.linalg.norm(z_cols))
            phi = cp.position_operator(s, r, t_op)
            delta = cp.terminal_delta(kind, s, x, r, lam, a, strike, horizon)
            expected = np.zeros((n_op, n_op))
            expected[np.arange(n), np.arange(n)] = delta[:n]
            phi_err = max(phi_err, np.abs(phi[:, :n] - expected[:, :n]).max())
            x_alt = x.copy()
            x_alt[n:] *= rng.uniform(0.5, 2.0, n_op - n)
            t_alt = cp.replication_operator(z_cols, cp.risky_matrix(x_alt, lam, n))
            dep_err = max(dep_err, np.abs(t_alt - t_op).max())
            beta = np.exp(r * s)
            value = rng.uniform(0.5, 1.5, n_op)
            theta = np.outer(value - delta * x, beta) / (beta @ beta)
            resid = value - delta * x
            theta_err = max(theta_err, np.abs(theta @ beta - resid).max() / np.abs(resid).max())
            theta_norm_err = max(theta_norm_err, abs(cp.operator_norm(theta) - np.linalg.norm(resid) / np.linalg.norm(beta)) / (np.linalg.norm(resid) / np.linalg.norm(beta)))
    rows = [
        metric_row(NAME, "T_R_equals_Z_rel_error_max", tr_err, 1e-9, 0.0, f"||T R - Z||_F/||Z||_F, T = Z (R*R)^-1 R*, N = {n_op}, all truncations n, {n_states} states each"),
        metric_row(NAME, "phi_equals_BS_delta_max_abs_error", phi_err, 1e-9, 0.0, "phi = S(s) T(s) on U0^n equals diag(D_xV_i) (solves (3.10)); zero for i > n"),
        metric_row(NAME, "T_depends_only_on_X^n_max_change", dep_err, 1e-12, 0.0, "T(s) unchanged when coordinates i > n of X_s are perturbed (deterministic function of X^n_s)"),
        metric_row(NAME, "theta_3.15_identity_V=phiX+theta_B_rel_error", theta_err, 1e-12, 0.0, "theta h = <h,B_t>/||B_t||^2 (V - phi X) gives theta B_t = V - phi X"),
        metric_row(NAME, "theta_3.15_operator_norm_rel_error", theta_norm_err, 1e-9, 0.0, "||theta||_{L(H)} = ||V - phi X|| / ||B_t||"),
    ]
    return rows


def incompleteness_rows(rng: np.random.Generator, n_op: int) -> tuple[list[dict], pd.DataFrame]:
    """Minimal-norm solution phi^n of (3.10) in the n-th truncated market for every claim: ||phi^n||_{L(H)} versus n.

    For the claim xi^i = c_i (X^i_T - x_i e^{r_i T}) e_i the martingale integrand is Z f_j = c_j e^{-r_j s} sqrt(lam_j) X^j_s e_j and
    (3.10) forces phi_i = c_i, so ||phi^n|| = max_{i<=n} c_i = n^p; xi is in L^2(Omega;H) iff sum_i c_i^2 Var(X^i_T) < infinity,
    i.e. p < 1/2 for lam_i ~ i^-2. Bounded phi for the claim therefore exists in no truncation limit."""
    mk = _market(n_op)
    lam, r, x0, horizon = mk["lam"], mk["r"], mk["x0"], config.T_MATURITY
    s = 0.5
    x = x0 * np.exp((r - 0.5 * lam) * s + np.sqrt(lam * s) * rng.standard_normal(n_op))
    table = []
    for n in _n_list(n_op):
        r_mat = cp.risky_matrix(x, lam, n)
        entry = {"n": n}
        for name in CLAIMS:
            kind, a, strike, offset = claim_arrays(name, mk)
            z = cp.martingale_integrand(kind, s, x, r, lam, a, strike, horizon)
            z_cols = np.zeros((n_op, n))
            z_cols[np.arange(n), np.arange(n)] = z[:n]
            phi = cp.position_operator(s, r, cp.replication_operator(z_cols, r_mat))
            entry[name] = cp.operator_norm(phi)
        table.append(entry)
    df = pd.DataFrame(table)
    n_arr, p = df["n"].to_numpy(dtype=float), config.EXP7_INCOMPLETE_POWER
    rows = [
        metric_row(NAME, "incompleteness_phi_norm_matches_n^p_max_rel_error", np.max(np.abs(df["incomplete"] / n_arr**p - 1.0)), 1e-9, 0.0,
                   f"numerical ||phi^n||_L(H) from (3.27) vs closed form max_i c_i = n^{p}"),
        metric_row(NAME, "incompleteness_phi_norm_loglog_slope", _slope(n_arr, df["incomplete"].to_numpy()), 0.01, p, "||phi^n|| ~ n^p diverges"),
        metric_row(NAME, "incompleteness_phi_norm_nondecreasing", float(np.sum(np.diff(df["incomplete"].to_numpy()) < 0)), 0.0, 0.0, "number of decreases of ||phi^n|| in n"),
        metric_row(NAME, "incompleteness_phi_norm_growth_factor", df["incomplete"].iloc[-1] / df["incomplete"].iloc[0], 1e-6, n_arr[-1]**p, f"||phi^N||/||phi^1|| = N^p for N = {n_op}"),
    ]
    for name in ("call", "linear_poly", "linear_geo"):
        rows.append(metric_row(NAME, f"bounded_phi_{name}_max_norm_excess_over_1", max(0.0, df[name].max() - 1.0), 1e-9, 0.0,
                               f"sup_n ||phi^n|| = {df[name].max():.4f} <= 1 (diag(D_xV_i), Black-Scholes delta or a_i <= 1): attainable with bounded phi"))
    return rows, df


def tail_rows(rng: np.random.Generator, n_paths: int) -> tuple[list[dict], pd.DataFrame]:
    """Asymptotic completeness: E||xi^n - xi||^2_H = sum_{i>n} Var(xi^i) (closed form) vs Monte Carlo, decay in n."""
    horizon = config.T_MATURITY
    n_mc = config.EXP7_N_MC_COORD
    mk = _market(n_mc)
    lam, r, x0 = mk["lam"], mk["r"], mk["x0"]
    rows, z_all = [], []
    xt = cp.sample_terminal(rng, n_paths, x0, r, lam, horizon)
    for name in CLAIMS:
        kind, a, strike, offset = claim_arrays(name, mk)
        xi = cp.payoff(kind, xt, a, strike, offset)
        mean, var = cp.terminal_moments(kind, x0, r, lam, a, strike, offset, horizon)
        for n in _n_list(n_mc)[:-1]:
            err = np.sum((cp.truncated_claim(xi, mean, n) - xi)**2, axis=1)
            mu, se = mean_se(err)
            z_all.append(abs(mu - cp.tail_error_closed_form(var, n)) / se)
    rows.append(metric_row(NAME, "L2_error_xi_n_closed_form_vs_MC_max_z", max(z_all), config.MC_Z, 0.0,
                           f"E||xi^n - xi||^2 = sum_(i>n) Var(xi^i) vs Monte Carlo ({n_paths} paths), all claims, n < {n_mc}"))
    kind, a, strike, offset = claim_arrays("call", mk)
    xi = cp.payoff(kind, xt, a, strike, offset)
    mean, _ = cp.terminal_moments(kind, x0, r, lam, a, strike, offset, horizon)
    z_orth = []
    n = 4
    tests = [xt[:, 0], xt[:, 1] * xt[:, 2], np.cos(3.0 * xt[:, 0] * xt[:, 3]), (xt[:, 1] > x0[1]).astype(float)]
    for f in tests:
        for i in range(n, n + 4):
            mu, se = mean_se((xi[:, i] - mean[i]) * f)
            z_orth.append(abs(mu) / se)
    rows.append(metric_row(NAME, "conditional_expectation_xi_n_orthogonality_max_z", max(z_orth), config.MC_Z, 0.0,
                           "E[(xi^i - E xi^i) f(X^1_T..X^4_T)] = 0 for i > 4: coordinates driven by omitted noise are independent of F^4_T (3.35)"))
    mk_tail = _market(config.EXP7_N_TAIL)
    table, ns = [], [2**k for k in range(0, 11)]
    for name in CLAIMS:
        kind, a, strike, offset = claim_arrays(name, mk_tail)
        _, var = cp.terminal_moments(kind, mk_tail["x0"], mk_tail["r"], mk_tail["lam"], a, strike, offset, horizon)
        tails = np.concatenate([np.cumsum(var[::-1])[::-1], [0.0]])
        for n in ns:
            table.append({"claim": name, "n": n, "l2_error_sq": float(tails[n])})
    df = pd.DataFrame(table)
    expected = {"call": -1.0, "linear_poly": -(2 * config.EXP7_POLY_RATE + config.EXP7_LAM_POWER - 1.0), "incomplete": 2 * config.EXP7_INCOMPLETE_POWER - 1.0}
    tolerance = {"call": 0.05, "linear_poly": 0.05, "incomplete": 0.03}
    for name in CLAIMS:
        sub = df[df["claim"] == name]
        err = sub["l2_error_sq"].to_numpy()
        rows.append(metric_row(NAME, f"asymptotic_completeness_{name}_strictly_decreasing", float(np.sum(np.diff(err) >= 0)), 0.0, 0.0,
                               f"E||xi^n - xi||^2 for n = 1..1024: {err[0]:.3e} -> {err[-1]:.3e} (infinite market proxy with {config.EXP7_N_TAIL} coordinates)"))
        if name in expected:
            fit = sub[sub["n"] >= 64]
            rows.append(metric_row(NAME, f"asymptotic_completeness_{name}_decay_exponent", _slope(fit["n"].to_numpy(dtype=float), fit["l2_error_sq"].to_numpy()),
                                   tolerance[name], expected[name], "log-log slope of the tail sum for 64 <= n <= 1024 vs the exponent implied by lam_i ~ i^-2 and the claim weights (tail ~ n^(1-2*power))"))
    return rows, df


def replication_rows(rng: np.random.Generator, n_paths: int, steps_list: tuple[int, ...], n_coord: int) -> tuple[list[dict], pd.DataFrame]:
    """Replication of xi^n by the hedge phi = D_xV (3.10), terminal error V^n_T - xi^n and V^n_T - xi versus the rebalancing step."""
    mk = _market(n_coord)
    lam, r, x0, horizon = mk["lam"], mk["r"], mk["x0"], config.T_MATURITY
    table, rows = [], []
    ns = _n_list(n_coord)
    for name, schemes in (("call", ("mild", "bank")), ("linear_poly", ("mild", "bank"))):
        kind, a, strike, offset = claim_arrays(name, mk)
        _, var = cp.terminal_moments(kind, x0, r, lam, a, strike, offset, horizon)
        for scheme in schemes:
            z_mean = 0.0
            for steps in steps_list:
                err = cp.hedge_errors(rng, n_paths, steps, x0, r, lam, kind, a, strike, offset, horizon, scheme)
                mu, se = mean_se(err)
                if not (name == "linear_poly" and scheme == "bank"):
                    z_mean = max(z_mean, float(np.max(np.abs(mu) / se)))
                ms = np.mean(err**2, axis=0)
                for n in ns:
                    rep_n = float(ms[:n].sum())
                    table.append({"claim": name, "scheme": scheme, "steps": steps, "dt": horizon / steps, "n": n, "replication_error_sq": rep_n,
                                  "total_error_sq_vs_xi": rep_n + cp.tail_error_closed_form(var, n), "tail_sq": cp.tail_error_closed_form(var, n)})
            df = pd.DataFrame([t for t in table if t["claim"] == name and t["scheme"] == scheme and t["n"] == n_coord])
            tag = f"{name}_{scheme}"
            if name == "linear_poly" and scheme == "bank":
                rows.append(metric_row(NAME, f"replication_{tag}_exact", float(df["replication_error_sq"].max()**0.5), 1e-12, 0.0,
                                       "linear claim: delta = a_i is constant, the self-financing hedge replicates exactly"))
                continue
            rate = _slope(df["dt"].to_numpy(), np.sqrt(df["replication_error_sq"].to_numpy()))
            rows += [
                metric_row(NAME, f"replication_{tag}_rate", rate, 0.1, 0.5, f"log-log slope of E||V^n_T - xi^n||_H^{{1/2}} vs rebalancing step (n = {n_coord}); error {np.sqrt(df['replication_error_sq'].iloc[0]):.4f} -> {np.sqrt(df['replication_error_sq'].iloc[-1]):.5f}"),
                metric_row(NAME, f"replication_{tag}_monotone", float(np.sum(np.diff(df["replication_error_sq"].to_numpy()) > 0)), 0.0, 0.0, "number of increases of the replication error when the step is halved"),
                metric_row(NAME, f"replication_{tag}_mean_error_max_z", z_mean, config.MC_Z, 0.0, "E[V^n_T - xi^n] = 0 per coordinate and step count"),
            ]
    tab = pd.DataFrame(table)
    fine = tab[(tab["claim"] == "call") & (tab["scheme"] == "mild") & (tab["steps"] == steps_list[-1])].sort_values("n")
    total = fine["total_error_sq_vs_xi"].to_numpy()
    rows.append(metric_row(NAME, "replication_total_error_V^n_T_vs_xi_decreasing_in_n", float(np.sum(np.diff(total) >= 0)), 0.0, 0.0,
                           f"E||V^n_T - xi||^2 = replication^2 + tail at finest step, n = {ns}: " + ", ".join(f"{v:.2e}" for v in total)))
    return rows, tab


def theorem37_rows(rng: np.random.Generator, n_op: int) -> list[dict]:
    """Theorem 3.7 in finite-dimensional truncations: R injective <=> every Z attainable (T R = Z) <=> unique Girsanov shift."""
    mk = _market(n_op)
    lam, r, mu, x0 = mk["lam"], mk["r"], mk["mu"], mk["x0"]
    x = x0 * np.exp(0.3 * rng.standard_normal(n_op))
    eta_exact = (mu - r) / np.sqrt(lam)
    worst = {"shift": 0.0, "resid": 0.0, "kernel": 0.0, "tr": 0.0}
    equivalent = 1.0
    for n in _n_list(n_op):
        r_mat = cp.risky_matrix(x[:n], lam[:n], n)
        f = ((mu - r) * x)[:n]
        eta, resid, kdim = cp.shift_equation(r_mat, f)
        z_rand = rng.standard_normal((n, n))
        tr = np.linalg.norm(cp.replication_operator(z_rand, r_mat) @ r_mat - z_rand) / np.linalg.norm(z_rand)
        worst["shift"] = max(worst["shift"], float(np.abs(eta - eta_exact[:n]).max() / np.abs(eta_exact[:n]).max()))
        worst["resid"], worst["kernel"], worst["tr"] = max(worst["resid"], resid), max(worst["kernel"], kdim), max(worst["tr"], tr)
        equivalent = min(equivalent, float((kdim == 0) == (tr < 1e-8) == (resid < 1e-10)))
    rows = [
        metric_row(NAME, "theorem3.7_shift_matches_closed_form_max_rel_error", worst["shift"], 1e-8, 0.0, "eta_j = (mu_j - r_j)/sqrt(lam_j) (Eq. 4.11) solves B(X)theta = F(X) = (M-A)X in every truncation"),
        metric_row(NAME, "theorem3.7_least_squares_residual_max", worst["resid"], 1e-10, 0.0, "||R eta - F||/||F||"),
        metric_row(NAME, "theorem3.7_kernel_dimension_max", worst["kernel"], 0.0, 0.0, "R = B(X^n)|U0^n injective: shift unique"),
        metric_row(NAME, "theorem3.7_T_R_equals_Z_random_Z_max_rel_error", worst["tr"], 1e-8, 0.0, "every (random) Z attainable in the truncated markets: complete"),
        metric_row(NAME, "theorem3.7_equivalence_complete_iff_unique_shift", equivalent, 0.0, 1.0, "per truncation: (ker R trivial) <=> (T R = Z solvable for random Z) <=> (shift equation solvable)"),
    ]
    n_assets, n_noise = config.EXP7_CONTRAST
    xs, f = x[:n_assets], ((mu - r) * x)[:n_assets]
    r_mat = cp.risky_matrix(xs, lam, n_noise)
    eta, resid, kdim = cp.shift_equation(r_mat, f)
    kernel_vec = np.zeros(n_noise)
    kernel_vec[-1] = 1.0
    alt_resid = np.linalg.norm(r_mat @ (eta + kernel_vec) - f) / np.linalg.norm(f)
    z_rand = rng.standard_normal((n_assets, n_noise))
    tr = np.linalg.norm(z_rand @ np.linalg.pinv(r_mat) @ r_mat - z_rand) / np.linalg.norm(z_rand)
    rows += [
        metric_row(NAME, "theorem3.7_contrast_more_noise_than_assets_kernel_dim", kdim, 0.0, n_noise - n_assets, f"{n_assets} assets, {n_noise} noise sources: R not injective"),
        metric_row(NAME, "theorem3.7_contrast_shift_not_unique", abs(alt_resid - resid), 1e-12, 0.0, "eta + k solves the shift equation for every k in ker R (residual unchanged): theta not unique"),
        metric_row(NAME, "theorem3.7_contrast_Z_not_attainable", float(tr > 0.1), 0.0, 1.0, f"random Z not of the form phi R: relative defect {tr:.2f}; incomplete market"),
    ]
    return rows


def _figures(inc: pd.DataFrame, tail: pd.DataFrame, rep: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for name in CLAIMS:
        axes[0].loglog(inc["n"], inc[name], "o-", label=name)
    axes[0].set_xlabel("truncation n"); axes[0].set_ylabel("||phi^n||_{L(H)}"); axes[0].set_title("minimal-norm solution of (3.10)")
    axes[0].legend(fontsize=8)
    for name in CLAIMS:
        sub = tail[(tail["claim"] == name) & (tail["l2_error_sq"] > 1e-300)]
        axes[1].loglog(sub["n"], sub["l2_error_sq"], "o-", label=name)
    axes[1].set_xlabel("truncation n"); axes[1].set_ylabel("E||xi^n - xi||^2"); axes[1].set_title("asymptotic completeness")
    axes[1].legend(fontsize=8)
    for (name, scheme), sub in rep[rep["n"] == rep["n"].max()].groupby(["claim", "scheme"]):
        if sub["replication_error_sq"].max() > 1e-20:
            axes[2].loglog(sub["dt"], np.sqrt(sub["replication_error_sq"]), "o-", label=f"{name}, {scheme}")
    axes[2].set_xlabel("rebalancing step dt"); axes[2].set_ylabel("E||V^n_T - xi^n||^{1/2}"); axes[2].set_title("replication in the truncated market")
    axes[2].legend(fontsize=8)
    save_figure(fig, "exp7_completeness")


def run(full: bool = False, quick: bool = False) -> pd.DataFrame:
    """Run all exp7 checks; returns the metric table."""
    rng = make_rng(offset=7)
    if quick:
        n_op, n_paths, n_inner = config.EXP7_N_OP_QUICK, config.EXP7_N_PATHS_QUICK, config.EXP7_N_PATHS_INNER_QUICK
        steps, n_hedge = config.EXP7_HEDGE_STEPS_QUICK, config.EXP7_N_PATHS_HEDGE_QUICK
    else:
        n_op = config.EXP7_N_OP_PAPER if full else config.EXP7_N_OP_RUN
        n_paths = config.EXP7_N_PATHS_PAPER if full else config.EXP7_N_PATHS_RUN
        n_inner = config.EXP7_N_PATHS_INNER_PAPER if full else config.EXP7_N_PATHS_INNER_RUN
        steps = config.EXP7_HEDGE_STEPS
        n_hedge = config.EXP7_N_PATHS_HEDGE_PAPER if full else config.EXP7_N_PATHS_HEDGE_RUN
    rows = clark_ocone_rows(rng, n_inner) + isometry_rows(rng, n_paths // 10)
    rows += operator_rows(rng, n_op, config.EXP7_N_STATES)
    inc_rows, inc = incompleteness_rows(rng, n_op)
    tail_r, tail = tail_rows(rng, n_paths)
    rep_rows, rep = replication_rows(rng, n_hedge, steps, config.EXP7_N_HEDGE_COORD)
    rows += inc_rows + tail_r + rep_rows + theorem37_rows(rng, n_op)
    save_table(inc, "exp7_phi_norm_vs_n")
    save_table(tail, "exp7_truncation_error_vs_n")
    save_table(rep, "exp7_replication_convergence")
    _figures(inc, tail, rep)
    return save_metrics(rows, NAME)


if __name__ == "__main__":
    run_cli(lambda full: run(full), "exp7: completeness of the truncated diagonal GBM market")
