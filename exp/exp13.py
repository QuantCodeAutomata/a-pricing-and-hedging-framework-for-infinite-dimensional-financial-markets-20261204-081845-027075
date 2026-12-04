"""Experiment 13: segmented markets in H = R^2, pricing and replication of two-market claims (Section 4.3)."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config, segmented_market as sm
from src.common import make_rng, mean_se, metric_row, run_cli, save_figure, save_metrics, save_table
from src.replication import bank_account, gram_determinant, theta_min_frobenius

EXP = "exp13"


def _setup() -> tuple[dict, dict]:
    """Market (4.112)-(4.113) and the two-market call claim (4.117)."""
    mkt = {"r": np.array([config.EXP13_R1, config.EXP13_R2]), "sigma": np.array([config.EXP13_SIGMA1, config.EXP13_SIGMA2]),
           "x0": np.full(2, config.EXP13_X0)}
    claim = {"eps": 0.0, "k1": config.EXP13_K1, "c": config.EXP13_C, "k2": config.EXP13_K2, "k3": config.EXP13_K3}
    return mkt, claim


def _slope(xs, ys) -> float:
    """Log-log slope of ys against xs."""
    return float(np.polyfit(np.log(np.asarray(xs, dtype=float)), np.log(np.asarray(ys, dtype=float)), 1)[0])


def _states(n: int, rng: np.random.Generator) -> np.ndarray:
    """Sampled asset states (n, 2) around the initial prices."""
    return config.EXP13_X0 * np.exp(0.25 * rng.standard_normal((n, 2)))


def _pricing_checks(mkt: dict, claim: dict, rng: np.random.Generator, mc_paths: int, rows: list[dict]) -> pd.DataFrame:
    """Gauss-Hermite engine vs closed forms (Black-Scholes legs, exchange option), QuantLib legs and Monte Carlo."""
    x = np.array([[1.0, 1.0], [1.2, 0.8], [0.9, 1.1]])
    tau = 219 / 365
    exact = sm.closed_form_hard_price(x, tau, mkt, claim)
    table = pd.DataFrame([{"nodes": n, "max_abs_error": float(np.abs(sm.price_value(x, tau, mkt, claim, sm.gh_grid(n)) - exact).max())}
                          for n in config.EXP13_GH_NODES_LIST])
    rows.append(metric_row(EXP, "2-D Gauss-Hermite price of the kinked claim vs closed forms (largest rule)",
                           table["max_abs_error"].iloc[-1], 3e-4, 0.0,
                           f"error {table['max_abs_error'].iloc[0]:.1e} -> {table['max_abs_error'].iloc[-1]:.1e} over nodes {config.EXP13_GH_NODES_LIST}"))
    rows.append(metric_row(EXP, "Gauss-Hermite error of the kinked claim: log-log slope in nodes",
                           _slope(table["nodes"], table["max_abs_error"]), 0.5, -1.0, "kink of (x1 - x2)^+ and calls limits the rate"))
    leg_only = dict(claim, c=0.0)
    ql_err = max(abs(sm.closed_form_hard_price(np.array([[s, 1.0]]), t, mkt, leg_only)[0, 0] -
                     sm.quantlib_call(s, claim["k1"], mkt["r"][0], mkt["sigma"][0], t))
                 for s in (0.9, 1.0, 1.1, 1.3) for t in (73 / 365, 219 / 365, 1.0))
    rows.append(metric_row(EXP, "market-1 leg vs QuantLib AnalyticEuropeanEngine", ql_err, 1e-9, 0.0, "r_1, sigma_1, Actual365Fixed"))
    leg2 = max(abs(np.exp((mkt["r"][1] - mkt["r"][0]) * t) * sm.quantlib_call(s, claim["k2"], mkt["r"][1], mkt["sigma"][1], t) * claim["c"]
                   - (sm.closed_form_hard_price(np.array([[1.0, s]]), t, mkt, claim)[0, 0]
                      - sm.closed_form_hard_price(np.array([[1.0, s]]), t, mkt, leg_only)[0, 0]))
               for s in (0.9, 1.1) for t in (219 / 365, 1.0))
    rows.append(metric_row(EXP, "cross-market leg c e^{(r2-r1) tau} BS_2 vs QuantLib (r_2, sigma_2)", leg2, 1e-9, 0.0,
                           "leg priced with r_2 and re-discounted with r_1"))
    z_max = 0.0
    for state in x:
        m, se = sm.monte_carlo_price(state, tau, mkt, claim, mc_paths, rng)
        z_max = max(z_max, float(np.max(np.abs(m - sm.closed_form_hard_price(state[None], tau, mkt, claim)[0]) / se)))
    rows.append(metric_row(EXP, "V_i(t,x) = e^{-r_i tau} E^Q[G_i|X_t=x] (4.122)/(4.123): Monte Carlo vs closed form, max z",
                           z_max, config.MC_Z, 0.0, f"{mc_paths} paths, 3 states, both components"))
    return table


def _greeks_checks(mkt: dict, claim: dict, rng: np.random.Generator, rows: list[dict]) -> None:
    """Closed-form Greeks vs central differences; analytic-integrand quadrature Greeks of a smoothed claim vs differences."""
    x = _states(config.EXP13_STATES, rng)
    worst = {"DV": 0.0, "D2V": 0.0, "dtV": 0.0, "pde": 0.0, "Q": 0.0}
    for tau in (0.1, 0.5, 1.0):
        g = sm.closed_form_greeks(x, tau, mkt, claim)
        fd = sm.fd_greeks(lambda y, s: sm.closed_form_hard_price(y, s, mkt, claim), x, tau, rel=1e-4)
        worst["DV"] = max(worst["DV"], float(np.abs(g["DV"] - fd["DV"]).max()))
        worst["D2V"] = max(worst["D2V"], float(np.abs(np.diagonal(g["D2V"], axis1=2, axis2=3) - fd["D2V_diag"]).max()))
        worst["dtV"] = max(worst["dtV"], float(np.abs(g["dtV"] - fd["dtV"]).max()))
        worst["pde"] = max(worst["pde"], float(np.abs(sm.pde_residual(x, mkt, g)).max()))
        rr, qq = sm.risk_terms(x, g)
        av_minus = mkt["r"] * g["V"] - np.einsum("paj,pj->pa", g["DV"], mkt["r"] * x)
        worst["Q"] = max(worst["Q"], float(np.abs(qq - av_minus).max()))
    rows.append(metric_row(EXP, "analytic Phi_t = D_xV (4.124) vs central differences", worst["DV"], 1e-6, 0.0, "kinked claim, 3 maturities"))
    rows.append(metric_row(EXP, "analytic diagonal of D^2_xV vs central differences", worst["D2V"], 1e-4, 0.0, "second differences, relative step 1e-4"))
    rows.append(metric_row(EXP, "analytic d_tV vs central differences", worst["dtV"], 1e-6, 0.0, ""))
    rows.append(metric_row(EXP, "pricing equation (2.21): d_tV + D_xV A x + 1/2 Tr D^2 V - A V", worst["pde"], 1e-12, 0.0, "closed-form Greeks"))
    rows.append(metric_row(EXP, "Q_t = A V - D_xV A X (below (4.127))", worst["Q"], 1e-12, 0.0, "Q_t from (4.125) vs right-hand side"))
    smooth = dict(claim, eps=config.EXP13_EPS_SMOOTH)
    grid = sm.gh_grid(config.EXP13_GH_NODES_SMOOTH)
    tau = 0.6
    g = sm.price_and_greeks(x[:50], tau, mkt, smooth, grid)
    fd = sm.fd_greeks(lambda y, s: sm.price_value(y, s, mkt, smooth, grid), x[:50], tau, rel=1e-4)
    err = max(float(np.abs(g["DV"] - fd["DV"]).max()), float(np.abs(np.diagonal(g["D2V"], axis1=2, axis2=3) - fd["D2V_diag"]).max()),
              float(np.abs(g["dtV"] - fd["dtV"]).max()))
    rows.append(metric_row(EXP, "quadrature Greeks (analytic integrand derivative) of the smoothed claim vs central differences",
                           err, 1e-6, 0.0, f"psi_eps with eps = {config.EXP13_EPS_SMOOTH}, {config.EXP13_GH_NODES_SMOOTH}^2 nodes"))
    near_maturity = _states(1000, rng)
    v_t = sm.closed_form_hard_price(near_maturity, 1e-10, mkt, claim)
    rows.append(metric_row(EXP, "V(t,x) -> G(x) as t -> T (terminal condition of V)", float(np.abs(v_t - sm._terminal_payoff(near_maturity, claim)).max()),
                           1e-4, 0.0, "tau = 1e-10, 1000 states"))


def _algebra_checks(mkt: dict, claim: dict, rng: np.random.Generator, rows: list[dict]) -> None:
    """Linear independence of B_t, A B_t, Psi against the generic least-squares construction and the symbolic solution."""
    ts = np.linspace(0.0, config.T_MATURITY, 11)
    gram = min(float(gram_determinant(*bank_account(t, mkt["r"]))) for t in ts)
    rows.append(metric_row(EXP, "Gram determinant of (B_t, A B_t), r_1 != r_2 (min over t)", float(gram > 1e-12), 0.0, 1.0, f"min {gram:.3e}"))
    equal = np.array([config.EXP13_R1, config.EXP13_R1])
    gram_eq = max(abs(float(gram_determinant(*bank_account(t, equal)))) for t in ts)
    rows.append(metric_row(EXP, "negative control: Gram determinant for r_1 = r_2", gram_eq, 1e-14, 0.0, "B_t and A B_t collinear"))
    x = _states(20, rng)
    t = 0.4
    g = sm.closed_form_greeks(x, config.T_MATURITY - t, mkt, claim)
    pos = sm.market_positions(x, t, mkt, g)
    b, ab = bank_account(t, mkt["r"])
    lstsq = max(float(np.abs(theta_min_frobenius(b, ab, pos["R"][i], pos["Q"][i]) - pos["Psi"][i]).max()) for i in range(x.shape[0]))
    rows.append(metric_row(EXP, "Psi (4.127) vs minimum-Frobenius least-squares solution of Psi B = R, Psi A B = Q", lstsq, 1e-10, 0.0, "20 states"))
    rows.append(metric_row(EXP, "symbolic solution of Psi B = R, Psi A B = Q vs (4.127): number of differing entries",
                           float(sm.symbolic_psi_defect()), 0.0, 0.0, "sympy"))


def _martingale(sim: dict) -> tuple[float, float]:
    """Largest z of E[S(-t)V_t] = V_0 and of the conditional mean E[(M_t - M_s)(M_s - E M_s)] = 0 over recorded dates."""
    keys = sorted(sim["martingale"])
    z_mean = max(float(np.max(np.abs(mean_se(sim["martingale"][k])[0] - sim["v0"]) / mean_se(sim["martingale"][k])[1])) for k in keys)
    z_cond = 0.0
    for s, t in zip(keys[:-1], keys[1:]):
        ms, mt = sim["martingale"][s], sim["martingale"][t]
        m, se = mean_se((mt - ms) * (ms - ms.mean(axis=0)))
        z_cond = max(z_cond, float(np.max(np.abs(m) / se)))
    return z_mean, z_cond


def _variance_se(x: np.ndarray) -> float:
    """Standard error of the sample variance."""
    return float(np.sqrt((np.mean((x - x.mean()) ** 4) - x.var() ** 2) / x.size))


def _hedging_study(mkt: dict, claim: dict, steps_list: list[int], paths: int, rng: np.random.Generator,
                   rows: list[dict]) -> tuple[pd.DataFrame, dict]:
    """Discrete rebalancing: two-market operator portfolio versus the market-1-only hedge of G_1."""
    table, sims = [], {}
    for steps in steps_list:
        rec = tuple(int(round(steps * f)) for f in config.EXP13_MARTINGALE_FRACTIONS)
        sim = sm.simulate_hedges(mkt, claim, steps, paths, config.T_MATURITY, rng, config.EXP13_BATCH, rec)
        sims[steps] = sim
        ef, es, qd = sim["error_full"], sim["error_single"], sim["quadrature"]
        table.append({"steps": steps, "dt": config.T_MATURITY / steps, "full_rms_error": float(np.sqrt(np.mean(np.sum(ef**2, axis=1)))),
                      "full_sup_date_rms_error": float(sim["rms_by_step"].max()), "full_mean_error": float(ef.mean()),
                      "full_q50_norm": float(np.quantile(np.linalg.norm(ef, axis=1), 0.5)),
                      "full_q99_norm": float(np.quantile(np.linalg.norm(ef, axis=1), 0.99)),
                      "single_var": float(es.var(ddof=1)), "single_var_se": _variance_se(es), "single_mean_error": float(es.mean()),
                      "theory_var": float(qd.mean()), "theory_var_se": float(qd.std(ddof=1) / np.sqrt(qd.size))})
    tab = pd.DataFrame(table)
    last = sims[steps_list[-1]]
    worst = last["worst"]
    for key, label, tol in (("psi_b", "Psi_t B_t = R_t (4.126)", 1e-12), ("psi_ab", "Psi_t A B_t = Q_t (4.126)", 1e-12),
                            ("portfolio", "V = Phi X + Psi B (4.128)", 1e-12), ("psi_vs_generic", "Psi (4.127) vs generic projection construction (2.85)", 1e-12),
                            ("admissibility", "admissibility (2.79): Phi A X + Psi A B - A V", 1e-12), ("pde", "pricing equation (2.21) along paths", 1e-12),
                            ("beta_simplification", "beta^i simplification (4.129)-(4.130): psi_ii + cross terms vs (V_i - X^i d_i V_i)/B^i", 1e-12),
                            ("market_decomposition", "market-by-market decomposition (4.131) V_i = d_{x_i}V_i X^i + beta^i B^i", 1e-12)):
        rows.append(metric_row(EXP, f"{label}: max pathwise violation", worst[key], tol, 0.0,
                               f"all dates and {paths} paths, steps = {steps_list[-1]}"))
    rows.append(metric_row(EXP, "self-financing (4.128): L2(Omega;H) terminal error of the two-market portfolio, log-log slope in dt",
                           _slope(tab["dt"], tab["full_rms_error"]), 0.2, 0.5, f"finest rms error {tab['full_rms_error'].iloc[-1]:.4f}"))
    ratio = tab["full_rms_error"].iloc[0] / tab["full_rms_error"].iloc[-1]
    rows.append(metric_row(EXP, "terminal error of the two-market portfolio decreases with dt (coarsest/finest >= 1.5)", float(ratio >= 1.5), 0.0, 1.0,
                           f"ratio {ratio:.2f}"))
    z_mean, z_cond = _martingale(last)
    rows.append(metric_row(EXP, "martingale (4.128): max z of E[S(-t)V(t,X_t)] - V_0", z_mean, config.MC_Z, 0.0, f"dates {config.EXP13_MARTINGALE_FRACTIONS} T"))
    rows.append(metric_row(EXP, "martingale: max z of conditional mean E[(M_t - M_s)(M_s - E M_s)]", z_cond, config.MC_Z, 0.0, "consecutive dates"))
    fine = tab.iloc[-1]
    gap = abs(fine["single_var"] - fine["theory_var"])
    rows.append(metric_row(EXP, "market-1-only hedge: error variance vs E int e^{2 r1 (T-s)} (d_{x2}V_1 sigma_2 X^2)^2 ds", gap,
                           config.MC_Z * float(np.hypot(fine["single_var_se"], fine["theory_var_se"])), 0.0,
                           f"observed {fine['single_var']:.5f}, quadrature {fine['theory_var']:.5f}, dt = {fine['dt']:.4f}"))
    var_ratio = tab["single_var"].iloc[-1] / tab["single_var"].iloc[0]
    rows.append(metric_row(EXP, "market-1-only hedge: variance does not vanish as dt -> 0 (finest/coarsest within 0.85..1.15)", var_ratio,
                           0.15, 1.0, f"variance {tab['single_var'].iloc[0]:.5f} -> {tab['single_var'].iloc[-1]:.5f}"))
    rows.append(metric_row(EXP, "market-1-only hedge: finest-grid variance is positive and above the two-market error (ratio of rms)",
                           float(np.sqrt(fine["single_var"]) > 2.0 * fine["full_rms_error"]), 0.0, 1.0,
                           f"std {np.sqrt(fine['single_var']):.4f} vs rms {fine['full_rms_error']:.4f}"))
    return tab, last


def _plots(gh: pd.DataFrame, tab: pd.DataFrame, last: dict) -> None:
    """Quadrature convergence, hedging-error convergence and error distributions."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].loglog(gh["nodes"], gh["max_abs_error"], "o-", label="kinked claim")
    ax[0].loglog(gh["nodes"], gh["max_abs_error"].iloc[0] * gh["nodes"].iloc[0] / gh["nodes"], "k:", label="slope -1")
    ax[0].set(xlabel="Gauss-Hermite nodes per dimension", ylabel="max abs error vs closed form", title="Price engine (4.122)")
    ax[0].legend()
    ax[1].loglog(tab["dt"], tab["full_rms_error"], "o-", label="two-market portfolio, rms error")
    ax[1].loglog(tab["dt"], np.sqrt(tab["single_var"]), "s-", label="market-1-only hedge, std")
    ax[1].loglog(tab["dt"], np.sqrt(tab["theory_var"]), "k--", label="theoretical limit sqrt(E int ...)")
    ax[1].set(xlabel="rebalancing interval dt", ylabel="terminal hedging error", title="Replication vs incomplete hedge")
    ax[1].legend()
    save_figure(fig, "exp13_convergence")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(last["error_single"], bins=80, density=True, alpha=0.6, label="market-1-only hedge")
    ax.hist(last["error_full"][:, 0], bins=80, density=True, alpha=0.6, label="two-market portfolio, e_1")
    ax.set(xlabel="terminal hedging error", ylabel="density", title="Error distributions, finest grid")
    ax.legend()
    save_figure(fig, "exp13_error_distribution")


def run(full: bool = False, quick: bool = False) -> pd.DataFrame:
    """Run all verifications of Section 4.3 and write results/exp13_*.{csv,png}."""
    rng = make_rng(offset=13)
    mkt, claim = _setup()
    steps_list = (config.EXP13_STEPS_LIST_QUICK if quick else config.EXP13_STEPS_LIST_PAPER if full else config.EXP13_STEPS_LIST_RUN)
    paths = config.EXP13_PATHS_QUICK if quick else config.EXP13_PATHS_PAPER if full else config.EXP13_PATHS_RUN
    rows: list[dict] = []
    gh = _pricing_checks(mkt, claim, rng, 40_000 if quick else config.EXP13_MC_PATHS_RUN, rows)
    save_table(gh, "exp13_quadrature_convergence")
    _greeks_checks(mkt, claim, rng, rows)
    _algebra_checks(mkt, claim, rng, rows)
    tab, last = _hedging_study(mkt, claim, steps_list, paths, rng, rows)
    save_table(tab, "exp13_dt_convergence")
    _plots(gh, tab, last)
    return save_metrics(rows, EXP)


if __name__ == "__main__":
    run_cli(lambda full: run(full), "Experiment 13: segmented markets, two-market claims in H = R^2 (Section 4.3)")
