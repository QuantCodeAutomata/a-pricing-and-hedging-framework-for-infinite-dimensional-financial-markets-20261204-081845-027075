"""exp6: no-arbitrage in the Hilbert-lattice order (Section 3.1, Proposition 3.1, Corollary 3.2, (3.1), (3.6), Q-order (4.83)):
order structure, a large family of admissible portfolios, the martingale obstruction, the mechanism of the necessity
discussion (drift outside the range of B(x)) and the range subtlety for a compact volatility operator."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.linalg import expm
from scipy.special import zeta

from data.generate_synthetic import diagonal_market, general_market
from src import arbitrage_lattice as al, config, diagonal_gbm as gbm
from src.common import make_rng, mean_se, metric_row, run_cli, save_figure, save_metrics, save_table

NAME = "exp6"
T = config.T_MATURITY
KINDS_DENSE = ("buy_hold", "tanh_col", "tanh_row", "piecewise", "delta")


def _sizes(full: bool, quick: bool) -> dict[str, int]:
    if quick:
        return {"portfolios": config.EXP6_N_PORTFOLIOS_QUICK, "paths": config.EXP6_N_PATHS_QUICK, "steps": config.EXP6_N_STEPS_QUICK,
                "mech_paths": config.EXP6_MECH_PATHS_QUICK, "mech_steps": config.EXP6_MECH_STEPS_QUICK}
    return {"portfolios": config.EXP6_N_PORTFOLIOS_PAPER if full else config.EXP6_N_PORTFOLIOS_RUN,
            "paths": config.EXP6_N_PATHS_PAPER if full else config.EXP6_N_PATHS_RUN, "steps": config.EXP6_N_STEPS,
            "mech_paths": config.EXP6_MECH_PATHS_PAPER if full else config.EXP6_MECH_PATHS_RUN, "mech_steps": config.EXP6_MECH_STEPS}


def order_rows(rows: list[dict], rng: np.random.Generator) -> None:
    """Check 1: partial-order axioms, lattice sup/inf, cone membership and the arbitrage indicator on integer vectors."""
    n, m = config.EXP6_N_ASSETS, config.EXP6_N_ORDER_SAMPLES
    x, y, z = (rng.integers(0, 3, size=(m, n)).astype(float) for _ in range(3))
    xs = np.minimum(x, y)  # chains x <= y <= w for the transitivity check
    ys = np.maximum(x, y)
    w = ys + rng.integers(0, 2, size=(m, n))
    chain = al.leq(xs, ys) & al.leq(ys, w)
    viol = {
        "reflexive": int(np.sum(~al.leq(x, x))),
        "antisymmetric": int(np.sum(al.leq(x, y) & al.leq(y, x) & np.any(x != y, axis=1))),
        "transitive": int(np.sum(chain & ~al.leq(xs, w)))
        + int(np.sum(al.leq(x, y) & al.leq(y, z) & ~al.leq(x, z))),
    }
    sup, inf = al.lattice_sup(x, y), al.lattice_inf(x, y)
    upper = sup + rng.integers(0, 2, size=(m, n))
    viol["sup_is_upper_bound"] = int(np.sum(~(al.leq(x, sup) & al.leq(y, sup))))
    e0 = np.eye(n)[0]
    viol["sup_is_least"] = int(np.sum(~al.leq(sup, upper))) + int(np.sum(al.leq(x, sup - e0) & al.leq(y, sup - e0)))
    lower = inf - rng.integers(0, 2, size=(m, n))
    viol["inf_is_greatest_lower_bound"] = int(np.sum(~(al.leq(inf, x) & al.leq(inf, y)))) + int(np.sum(~al.leq(lower, inf))) \
        + int(np.sum(al.leq(inf + e0, x) & al.leq(inf + e0, y)))
    viol["cone_iff_order"] = int(np.sum(al.leq(x, y) != al.in_cone(y - x)))
    pos, neg = al.lattice_sup(x - 1.0, 0.0), al.lattice_sup(1.0 - x, 0.0)
    viol["positive_negative_parts"] = int(np.sum(np.any(np.abs(pos - neg - (x - 1.0)) > 0.0, axis=1))) \
        + int(np.sum(np.any(al.lattice_inf(pos, neg) != 0.0, axis=1)))
    cases = [(np.zeros(n), np.eye(n)[0], True), (np.zeros(n), np.zeros(n), False), (np.zeros(n), np.eye(n)[0] - 0.1 * np.eye(n)[1], False),
             (np.ones(n), np.eye(n)[0], False), (np.zeros(n), np.ones(n), True)]
    viol["arbitrage_indicator_known_cases"] = sum(bool(al.arbitrage_event(v0, vt)) != expected for v0, vt, expected in cases)
    for name, count in viol.items():
        rows.append(metric_row(NAME, f"order_{name}", count, 0.0, 0.0, f"violations among {m} random integer vectors / chains"))
    rows.append(metric_row(NAME, "order_leq_pairs_exercised", float(np.sum(al.leq(x, y)) + chain.sum() > 0), 0.0, 1.0,
                           f"the order relation holds for {int(np.sum(al.leq(x, y)))} random pairs and {int(chain.sum())} chains"))


def _family_specs(rng: np.random.Generator, n_portfolios: int, n_steps: int, dense: bool) -> list[dict]:
    kinds = KINDS_DENSE
    specs = [al.make_portfolio(rng, kinds[j % len(kinds)], config.EXP6_N_ASSETS, n_steps, dense) for j in range(n_portfolios)]
    return specs + [al.make_portfolio(rng, "zero", config.EXP6_N_ASSETS, n_steps, dense) for _ in range(config.EXP6_N_ZERO_PORTFOLIOS)]


def family_rows(rows: list[dict], rng: np.random.Generator, label: str, dense: bool, sz: dict[str, int]) -> tuple[dict, pd.DataFrame]:
    """Checks 2 and 3 for one family: arbitrage event, martingale obstruction, sign balance, conditional martingale property."""
    n_assets = config.EXP6_N_ASSETS
    rate = (config.EXP6_RATE, config.EXP6_RATE) if dense else (0.01, 0.08)
    mk = diagonal_market(n_assets, config.EXP6_VOL1, r_low=rate[0], r_high=rate[1])
    specs = _family_specs(rng, sz["portfolios"], sz["steps"], dense)
    st = al.evaluate_family(rng, mk, specs, sz["paths"], sz["steps"], T, config.EXP6_CHUNK, config.EXP6_N_STRATA)
    n = st["n"]
    kinds = np.array([s["kind"] for s in specs])
    nz = kinds != "zero"
    n_zero = int((~nz).sum())
    mean = st["sum"] / n
    se = np.sqrt(np.maximum(st["sumsq"] / n - mean**2, 0.0) * n / (n - 1) / n)
    active = se > 0.0
    arb = (st["n_cone"] == n) & (st["n_cone_nonzero"] > 0)
    rows.append(metric_row(NAME, f"{label}_arbitrage_count", float(arb.sum()), 0.0, 0.0,
                           f"{nz.sum()} nonzero portfolios, {n} paths: V_T in H_+ on all paths with a nonzero value (3.1)"))
    trivial = (st["n_cone"] == n) & (st["n_cone_nonzero"] == 0)
    rows.append(metric_row(NAME, f"{label}_trivial_portfolios", float(trivial.sum()), 0.0, float(n_zero),
                           "only the portfolios phi = 0 have V_T = 0 on all paths (the only element of H_+ with zero mean)"))
    bounds = [al.clopper_pearson(int(k), n) for k in st["n_cone"][nz]]
    viol_lo = min(1.0 - b[1] for b in bounds)
    rows.append(metric_row(NAME, f"{label}_max_cp_upper_P_cone", max(b[1] for b in bounds), 0.9, 0.0,
                           "max over nonzero portfolios of the Clopper-Pearson upper bound of P(V_T in H_+): below 1, so V_T in H_+ a.s. fails"))
    rows.append(metric_row(NAME, f"{label}_min_cp_lower_P_violation", viol_lo, 1.0 - 1e-3, 1.0,
                           "min over nonzero portfolios of the Clopper-Pearson lower bound of P(V_T not in H_+) is >= 1e-3"))
    zs = (mean[active] / se[active])
    k = int(active.sum())
    rows.append(metric_row(NAME, f"{label}_mean_V_T_zero", float(np.max(np.abs(zs))), gbm.familywise_z(k), 0.0,
                           f"max |z| of the per-coordinate sample mean of V_T over {k} (portfolio, coordinate) pairs; "
                           "S(-T) is diagonal and invertible so S(-T)E[V_T] = 0 is the same statement (3.6)"))
    one_sided = int(np.sum(nz[:, None] & active & ((st["sum_pos"] == 0.0) | (st["sum_neg"] == 0.0))))
    rows.append(metric_row(NAME, f"{label}_sign_balance_violations", float(one_sided), 0.0, 0.0,
                           "(portfolio, coordinate) pairs with E[V^+] = 0 or E[V^-] = 0 although V is not identically 0"))
    f, inc = st["strata_feature"], st["strata_inc"]
    z_cond = [gbm.binned_mean_z(f[:, c], inc[j][:, i]) for j in range(inc.shape[0]) for i in range(n_assets) if active[j, i] for c in range(2)]
    rows.append(metric_row(NAME, f"{label}_conditional_martingale", float(max(z_cond)), gbm.familywise_z(len(z_cond)), 0.0,
                           f"max |z| of E[S(-T)V_T - S(-T/2)V_T/2 | Y_(T/2) quintile] over {len(z_cond)} tests"))
    v0 = max(float(np.max(np.abs(al.phi_matrix(s, 0, mk["x0"][None], mk["x0"], mk["r"], np.sqrt(mk["lam"]), T, sz["steps"])[0] @ mk["x0"]
                                 + al.initial_bank_value(s, mk["x0"], mk["r"], np.sqrt(mk["lam"]), T, sz["steps"])))) for s in specs)
    rows.append(metric_row(NAME, f"{label}_initial_value_zero", v0, 1e-14, 0.0, "V_0 = phi_0 X_0 + theta_0 B_0 = 0 for the self-financing bank holding"))
    p_cone = st["n_cone"] / n
    table = pd.DataFrame([{"family": label, "kind": kd, "portfolios": int(np.sum(kinds == kd)),
                           "mean_P_cone": float(np.mean(p_cone[kinds == kd])), "max_P_cone": float(np.max(p_cone[kinds == kd])),
                           "max_abs_z_mean": float(np.max(np.abs(mean[kinds == kd] / np.where(active, se, np.inf)[kinds == kd]))),
                           "arbitrage_events": int(arb[kinds == kd].sum())} for kd in list(KINDS_DENSE) + ["zero"]])
    summary = {"family": label, "portfolios": len(specs), "paths": n, "frac_all_paths_in_cone": float(np.mean(st["n_cone"] == n)),
               "frac_arbitrage": float(np.mean(arb)), "max_cp_upper_P_cone": max(b[1] for b in bounds),
               "min_cp_lower_P_violation": viol_lo, "max_abs_z_mean_V_T": float(np.max(np.abs(zs))), "p_cone": p_cone[nz], "z": zs}
    return summary, table


def mechanism_rows(rows: list[dict], rng: np.random.Generator, sz: dict[str, int]) -> tuple[pd.DataFrame, dict]:
    """Check 4: a drift perturbation with a component in ker B(x)^* produces a strictly positive discounted gain with
    vanishing stochastic part; a perturbation in range B(x) produces none."""
    mk = general_market(config.EXP6_MECH_ASSETS, config.EXP6_MECH_NOISE)
    w = rng.normal(size=config.EXP6_MECH_ASSETS)
    v = rng.normal(size=config.EXP6_MECH_NOISE)
    eps = config.EXP6_MECH_EPS
    out = lambda x: al.force_outside_range(x, w, eps)
    inside = lambda x: al.force_in_range(x, mk["b"], mk["Gamma"], v)
    states = mk["x0"] * np.exp(0.2 * rng.normal(size=(200, mk["x0"].size)))
    bmat = al.noise_matrix(states, mk["b"], mk["Gamma"])
    proj = al.kernel_projector(bmat)
    rows.append(metric_row(NAME, "mechanism_projector_annihilates_range", float(np.max(np.abs(np.swapaxes(bmat, 1, 2) @ proj))), 1e-12, 0.0,
                           f"max |B(x)^T P| over 200 states: P projects onto ker B(x)^* (dimension {config.EXP6_MECH_ASSETS - config.EXP6_MECH_NOISE})"))
    rows.append(metric_row(NAME, "mechanism_projector_idempotent_symmetric", float(max(np.max(np.abs(proj @ proj - proj)),
                                                                                     np.max(np.abs(proj - np.swapaxes(proj, 1, 2))))), 1e-12, 0.0,
                           "max |P^2 - P|, |P - P^T| over the same states"))
    res = al.mechanism_paths(rng, mk, out, sz["mech_paths"], sz["mech_steps"], T)
    ctl = al.mechanism_paths(rng, mk, inside, sz["mech_paths"], sz["mech_steps"], T)
    d = res["drift"]
    m, se = mean_se(d)
    rows.append(metric_row(NAME, "mechanism_nonpositive_drift_paths", float(np.sum(d <= 0.0)), 0.0, 0.0,
                           f"paths with int ||P F||^2 ds <= 0; min {d.min():.4g}, mean {m:.4g} (F outside range)"))
    rows.append(metric_row(NAME, "mechanism_drift_nonzero_z", float(m / se > config.MC_Z), 0.0, 1.0,
                           f"z-test of a nonzero mean drift: z = {m / se:.1f} > MC_Z"))
    rows.append(metric_row(NAME, "mechanism_stochastic_part_zero", float(np.max(np.abs(res["stoch"]))), 1e-12, 0.0,
                           "max over paths of the discounted stochastic gain <phi, S(-s) B(X) dW>: phi = S P F annihilates B"))
    event = al.arbitrage_event(np.zeros(config.EXP6_MECH_ASSETS), d[:, None] * np.eye(config.EXP6_MECH_ASSETS)[0])
    rows.append(metric_row(NAME, "mechanism_arbitrage_event_frequency", float(event.mean()), 0.0, 1.0,
                           "V_T = (discounted gain) e_1 in H_+ \\ {0} on every path: arbitrage when F is not in the range"))
    rows.append(metric_row(NAME, "mechanism_gain_equals_drift_integral", float(abs(np.mean(res["gain"] - d)) / m), 1e-2, 0.0,
                           "relative gap between the discounted gain sum <phi_k, Y_{k+1} - Y_k> of the Euler states and the drift integral "
                           "(first-order in dt, see the order row)"))
    rows.append(metric_row(NAME, "control_in_range_drift_zero", float(np.max(np.abs(ctl["drift"]))), 1e-12, 0.0,
                           "F(x) = B(x) v in range B(x): P F = 0, no drift (removable by a Girsanov shift)"))
    rows.append(metric_row(NAME, "control_in_range_projection_fraction", float(np.max(ctl["fraction"])), 1e-12, 0.0, "mean ||P F|| / ||F||"))
    conv = []
    for steps in config.EXP6_MECH_STEPS_LIST:
        r = al.mechanism_paths(rng, mk, out, max(sz["mech_paths"] // 2, 500), min(steps, 2 * sz["mech_steps"]), T)
        dm, dse = mean_se(r["drift"])
        conv.append({"steps": min(steps, 2 * sz["mech_steps"]), "mean_drift": dm, "se_drift": dse,
                     "mean_gain_minus_drift": float(np.mean(r["gain"] - r["drift"])), "max_abs_stochastic": float(np.max(np.abs(r["stoch"])))})
    table = pd.DataFrame(conv + [
        {"steps": sz["mech_steps"], "mean_drift": m, "se_drift": se, "mean_gain_minus_drift": float(np.mean(res["gain"] - d)),
         "max_abs_stochastic": float(np.max(np.abs(res["stoch"])))}]).drop_duplicates("steps", keep="last").sort_values("steps")
    gap = np.abs(table["mean_gain_minus_drift"].to_numpy())
    st = table["steps"].to_numpy()
    rows.append(metric_row(NAME, "mechanism_gain_gap_order", float(np.log(gap[0] / gap[-1]) / np.log(st[-1] / st[0])), 0.15, 1.0,
                           f"observed order of |gain - drift integral| in dt between {st[0]} and {st[-1]} Euler steps"))
    table["min_drift_main_run"] = d.min()
    table["mean_projection_fraction"] = float(res["fraction"].mean())
    return table, {"drift": d, "control": ctl["drift"]}


def range_rows(rows: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Check 5: F in H, F in the closure of the range but not in the range of a compact diagonal B; diverging shifts."""
    n_max = config.EXP6_RANGE_N_MAX
    i = np.arange(1, n_max + 1, dtype=float)
    s = 1.0 / i
    c = i**(-config.EXP6_RANGE_EXPONENT)
    rows.append(metric_row(NAME, "range_F_in_H", float(np.sum(c**2) + zeta(2.0, n_max + 1)), 1e-9, np.pi**2 / 6.0, "sum c_i^2 -> pi^2/6 < infinity"))
    n_list = [n for n in config.EXP6_RANGE_N_LIST if n <= n_max]
    norms, res = al.shift_norm_truncated(c, s, n_list)
    rows.append(metric_row(NAME, "range_truncated_residual_zero", float(res.max()), 1e-12, 0.0, "B_n theta^n = F_n holds at each truncation"))
    rows.append(metric_row(NAME, "range_shift_norm_growth", float(np.max(np.abs(norms / np.sqrt(np.array(n_list, dtype=float)) - 1.0))), 1e-12, 0.0,
                           "||theta^n|| = sqrt(n): theta_i = c_i / s_i = 1"))
    rows.append(metric_row(NAME, "range_shift_norm_unbounded", float(np.all(np.diff(norms) > 0.0) and norms[-1] > 100.0), 0.0, 1.0,
                           f"||theta^n|| increases without bound (last {norms[-1]:.1f}), no l^2 limit: F is not in range B"))
    t1 = pd.DataFrame({"n": n_list, "norm_theta_n": norms, "residual": res, "sum_c_sq_to_n": [np.sum(c[:k]**2) for k in n_list]})
    opt, floor, n_c = [], [], []
    for bound in config.EXP6_RANGE_BOUNDS:
        opt.append(al.bounded_shift_residual(c, s, bound))
        k, f = al.tail_floor(c, s, bound)
        n_c.append(k)
        floor.append(f)
    opt, floor = np.array(opt), np.array(floor)
    rows.append(metric_row(NAME, "range_bounded_residual_positive", float(np.min(opt) > 0.0), 0.0, 1.0, "no bounded shift solves B theta = F exactly"))
    rows.append(metric_row(NAME, "range_bounded_residual_vs_tail_floor", float(np.max(opt / floor)), 0.5, 0.5,
                           "optimal residual under ||theta|| <= C is below the tail sqrt(sum_{i>n_C} c_i^2) of the truncated exact solution"))
    rows.append(metric_row(NAME, "range_bounded_residual_decreasing", float(np.all(np.diff(opt) < 0.0)), 0.0, 1.0, "residual decreases in C, tends to 0 only as C -> infinity"))
    slope = float(np.polyfit(np.log(config.EXP6_RANGE_BOUNDS), np.log(opt), 1)[0])
    rows.append(metric_row(NAME, "range_bounded_residual_rate", slope, 0.1, -1.0, "log-log slope of the residual in C: tail sqrt(1/n_C) with n_C = C^2"))
    t2 = pd.DataFrame({"bound_C": config.EXP6_RANGE_BOUNDS, "n_C": n_c, "optimal_residual": opt, "tail_floor": floor, "ratio": opt / floor})
    return t1, t2


def _figures(sfam: list[dict], mech: dict, t1: pd.DataFrame, t2: pd.DataFrame) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for s in sfam:
        ax[0].hist(s["p_cone"], bins=30, alpha=0.6, label=f"{s['family']} ({len(s['p_cone'])} portfolios)")
        ax[1].hist(s["z"], bins=40, alpha=0.6, density=True, label=s["family"])
    zz = np.linspace(-4, 4, 200)
    ax[1].plot(zz, np.exp(-zz**2 / 2) / np.sqrt(2 * np.pi), "k--", label="N(0,1)")
    ax[0].set(title="Frequency of {V_T in H_+} per portfolio", xlabel="empirical P(V_T in H_+)", ylabel="portfolios")
    ax[1].set(title="Mean of V_T per coordinate (3.6)", xlabel="z = mean / se", ylabel="density")
    ax[0].legend()
    ax[1].legend()
    save_figure(fig, f"{NAME}_portfolios")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(mech["drift"], bins=40, alpha=0.7, label="F outside range B(x)")
    ax[0].hist(mech["control"], bins=10, alpha=0.7, label="F in range B(x) (control)")
    ax[0].set(title="Discounted gain of phi = S P F", xlabel="int ||P F||^2 ds", ylabel="paths")
    ax[0].legend()
    ax[1].loglog(t2["bound_C"], t2["optimal_residual"], "o-", label="optimal residual, ||theta|| <= C")
    ax[1].loglog(t2["bound_C"], t2["tail_floor"], "s--", label="tail sqrt(sum_{i>n_C} c_i^2)")
    ax[1].loglog(t1["n"], t1["norm_theta_n"], "^:", label="||theta^n|| of exact truncated solutions (x = n)")
    ax[1].set(title="Compact volatility: F in closure of range, not in range", xlabel="C (or n)", ylabel="residual / norm")
    ax[1].legend()
    save_figure(fig, f"{NAME}_mechanism_range")


def run(full: bool = False, quick: bool = False) -> pd.DataFrame:
    """Run all exp6 checks; returns the metric table."""
    sz = _sizes(full, quick)
    rng = make_rng(offset=6)
    rows: list[dict] = []
    order_rows(rows, rng)
    summaries, tables = [], []
    for label, dense in (("dense_const_r", True), ("diagonal_nonconst_r", False)):
        s, t = family_rows(rows, rng, label, dense, {**sz, "portfolios": sz["portfolios"] // 2})
        summaries.append(s)
        tables.append(t)
    n_a = config.EXP6_N_ASSETS
    err = max(float(np.max(np.abs(expm(T * np.diag(r)) @ expm(-T * np.diag(r)) - np.eye(n_a))))
              for r in (np.full(n_a, config.EXP6_RATE), np.linspace(0.01, 0.08, n_a)))
    rows.append(metric_row(NAME, "S_T_invertible", err, 1e-14, 0.0, "S(T) S(-T) = I for the semigroups exp(T A) of both markets (matrix exponentials)"))
    save_table(pd.DataFrame([{k: v for k, v in s.items() if k not in ("p_cone", "z")} for s in summaries]), f"{NAME}_family_summary")
    save_table(pd.concat(tables), f"{NAME}_family_by_kind")
    mech_table, mech = mechanism_rows(rows, rng, sz)
    save_table(mech_table, f"{NAME}_mechanism")
    t1, t2 = range_rows(rows)
    save_table(t1, f"{NAME}_range_truncation")
    save_table(t2, f"{NAME}_range_bounds")
    _figures(summaries, mech, t1, t2)
    return save_metrics(rows, NAME)


if __name__ == "__main__":
    run_cli(lambda full: run(full), "exp6: no-arbitrage in the Hilbert-lattice order (Section 3.1)")
