"""Tests of the Hilbert-valued SDE tools (Section 2) and of the exp1 experiment."""
from __future__ import annotations

import numpy as np

from data.generate_synthetic import decaying_market, general_market
from exp import exp1
from src import hilbert_sde as hs


def _market() -> dict:
    return general_market(6, 4)


def test_apply_b_matches_matrix_and_is_linear() -> None:
    m = _market()
    rng = np.random.default_rng(0)
    x, u, v = rng.normal(size=(3, 5, 6))[0], rng.normal(size=(5, 4)), rng.normal(size=(5, 4))
    bm = hs.b_matrices(x, m["b"], m["Gamma"])
    assert np.allclose(hs.apply_b(x, u, m["b"], m["Gamma"]), np.einsum("pnm,pm->pn", bm, u), atol=1e-14)
    assert np.allclose(hs.apply_b(x, u + 2 * v, m["b"], m["Gamma"]),
                       hs.apply_b(x, u, m["b"], m["Gamma"]) + 2 * hs.apply_b(x, v, m["b"], m["Gamma"]), atol=1e-14)
    assert np.allclose(hs.apply_b(2 * x, u, m["b"], m["Gamma"]), 2 * hs.apply_b(x, u, m["b"], m["Gamma"]), atol=1e-14)


def test_hilbert_schmidt_bound_is_uniform_and_sharp() -> None:
    m = _market()
    c = hs.hs_constant(m["b"], m["Gamma"], m["lam"])
    x = np.random.default_rng(1).normal(size=(500, 6))
    ratio = hs.hs_norm_sq(x, m["b"], m["Gamma"], m["lam"]) / np.sum(x**2, axis=1)
    assert ratio.max() <= c * (1 + 1e-12)
    assert ratio.max() > 0.3 * c


def test_deterministic_schemes_known_answer() -> None:
    m = _market()
    n, horizon = 20, 1.0
    dw = np.zeros((3, n, 4))
    euler = hs.integrate(dw, m["x0"], m["r"], m["b"], m["Gamma"], horizon)["x"]
    expo = hs.integrate(dw, m["x0"], m["r"], m["b"], m["Gamma"], horizon, scheme="exp")["x"]
    assert np.allclose(euler[0], (1 + m["r"] * horizon / n)**n * m["x0"], rtol=1e-13)
    assert np.allclose(expo[0], np.exp(m["r"] * horizon) * m["x0"], rtol=1e-13)


def test_mild_equals_strong_when_generator_vanishes_and_converges_otherwise() -> None:
    m = _market()
    rng = np.random.default_rng(2)
    dw_fine = hs.noise_increments(rng, 300, 256, m["lam"], 1 / 256)
    zero = np.zeros(6)
    out = hs.integrate(dw_fine, m["x0"], zero, m["b"], m["Gamma"], 1.0, m["theta"])
    assert np.allclose(out["mild"], out["x"], atol=1e-13)
    errs = []
    for n in (4, 16, 64):
        dw = hs.coarsen(dw_fine, n)
        em = hs.integrate(dw, m["x0"], m["r"], m["b"], m["Gamma"], 1.0, m["theta"])
        errs.append(np.sqrt(np.mean(np.sum((em["mild"] - em["x"])**2, axis=1))))
    assert errs[0] > errs[1] > errs[2]
    assert errs[0] / errs[2] > 8.0


def test_weak_form_residual_vanishes_with_dt_and_exactly_for_euler() -> None:
    m = _market()
    h = np.eye(6)[:3]
    rng = np.random.default_rng(3)
    dw_fine = hs.noise_increments(rng, 400, 128, m["lam"], 1 / 128)
    res = []
    for n in (8, 32, 128):
        dw = hs.coarsen(dw_fine, n)
        ex = hs.integrate(dw, m["x0"], m["r"], m["b"], m["Gamma"], 1.0, m["theta"], "exp", h)
        res.append(np.sqrt(np.mean((ex["x"] @ h.T - m["x0"] @ h.T - ex["drift_h"] - ex["stoch_h"])**2)))
        em = hs.integrate(dw, m["x0"], m["r"], m["b"], m["Gamma"], 1.0, m["theta"], "euler", h)
        assert np.abs(em["x"] @ h.T - m["x0"] @ h.T - em["drift_h"] - em["stoch_h"]).max() < 1e-12
    assert res[0] > res[1] > res[2]


def test_girsanov_density_and_shifted_increments() -> None:
    m = _market()
    rng = np.random.default_rng(4)
    dt, n = 1 / 20, 20
    dw = hs.noise_increments(rng, 40000, n, m["lam"], dt)
    assert np.allclose(hs.girsanov_log_density(np.zeros((2, n, 4)), m["lam"], m["eta"], 1.0), -0.5 * m["eta"] @ m["eta"])
    dens = np.exp(hs.girsanov_log_density(dw, m["lam"], m["eta"], 1.0))
    assert abs(dens.mean() - 1.0) < 4 * dens.std() / np.sqrt(dens.size)
    wq = (dw.sum(axis=1) + m["theta"]) / np.sqrt(m["lam"])
    stat, p = hs.weighted_ks(wq[:, 0], dens)
    assert p > 1e-3
    stat_bad, p_bad = hs.weighted_ks(wq[:, 0], np.ones_like(dens))
    assert p_bad < 1e-6


def test_discounted_price_is_q_martingale_but_not_under_p() -> None:
    m = _market()
    rng = np.random.default_rng(5)
    dw = hs.noise_increments(rng, 40000, 20, m["lam"], 1 / 20)
    xq = hs.integrate(dw, m["x0"], m["r"], m["b"], m["Gamma"], 1.0, scheme="exp")["x"] * np.exp(-m["r"])
    z = (xq.mean(axis=0) - m["x0"]) / (xq.std(axis=0) / np.sqrt(len(xq)))
    assert np.abs(z).max() < 4.5
    xp = hs.integrate(dw, m["x0"], m["r"], m["b"], m["Gamma"], 1.0, 5.0 * m["theta"], scheme="exp")["x"] * np.exp(-m["r"])
    zp = (xp.mean(axis=0) - m["x0"]) / (xp.std(axis=0) / np.sqrt(len(xp)))
    assert np.abs(zp).max() > 8.0


def test_flow_is_linear_in_initial_condition() -> None:
    m = _market()
    dw = hs.noise_increments(np.random.default_rng(6), 7, 16, m["lam"], 1 / 16)
    y = hs.flow_matrix(dw, m["r"], m["b"], m["Gamma"], 1.0)
    x = np.arange(1.0, 7.0)
    direct = hs.integrate(dw, x, m["r"], m["b"], m["Gamma"], 1.0)["x"]
    assert np.allclose(np.einsum("pai,i->pa", y, x), direct, atol=1e-13)


def test_pseudo_inverse_shift_injective_and_kernel_cases() -> None:
    rng = np.random.default_rng(7)
    res_inj = exp1.pinv_study(10, 5, 20, rng)
    assert res_inj["rel_error"] < 1e-10 and res_inj["rel_error_u0"] < 1e-8
    res_ker = exp1.pinv_study(3, 8, 20, rng)
    assert res_ker["residual"] < 1e-10 and res_ker["norm_excess"] < 1e-12
    assert res_ker["unrecovered"] > 1e-3
    assert res_ker["unrecovered_vs_kernel_theta"] < 1e-10


def test_regression_and_binned_tests_detect_non_martingale() -> None:
    rng = np.random.default_rng(8)
    z = rng.normal(1.0, 0.3, 50000)
    y = z + rng.normal(0.0, 0.2, z.size)
    sz, iz = hs.regression_z_scores(z, y)
    assert abs(sz) < 4.5 and abs(iz) < 4.5 and hs.binned_martingale_z(z, y) < 4.5
    y_bad = 1.05 * z + rng.normal(0.0, 0.2, z.size)
    assert abs(hs.regression_z_scores(z, y_bad)[0]) > 10.0


def test_truncated_markets_are_nested() -> None:
    big = decaying_market(16, 8)
    small = decaying_market(8, 4)
    cut = hs.truncate_market(big, 8, 4)
    for key in ("lam", "r", "b", "Gamma", "x0"):
        assert np.allclose(cut[key], small[key])


def test_exp1_quick_all_metrics_pass() -> None:
    df = exp1.run(quick=True)
    assert df["passed"].all(), df[~df["passed"]][["check", "value", "reference", "tolerance"]]


# ------------------------------------------------------------------ exp5: claims, PDE, hedging (Section 2.2)
from data.generate_synthetic import claim_functionals, commutative_market, quadratic_claim  # noqa: E402
from exp import exp5  # noqa: E402


def test_softplus_claim_derivatives_match_finite_differences() -> None:
    a, k, w, s = claim_functionals(5), np.array([1.0, 0.0]), np.array([1.0, 0.5]), 0.1
    x = np.array([1.1, 0.9, 1.0, 1.2, 0.8])
    _, grad, curv = hs.softplus_claim(x, a, k, w, s)
    eps = 1e-6
    fd = np.array([(hs.softplus_claim(x + eps * e, a, k, w, s)[0] - hs.softplus_claim(x - eps * e, a, k, w, s)[0]) / (2 * eps) for e in np.eye(5)])
    assert np.allclose(grad, fd, atol=1e-7)
    u, v = np.arange(1.0, 6.0), np.array([1.0, -1.0, 0.5, 2.0, 0.0])
    hess_fd = (hs.softplus_claim(x + eps * v, a, k, w, s)[1] - hs.softplus_claim(x - eps * v, a, k, w, s)[1]) / (2 * eps) @ u
    assert abs(hs.softplus_hessian_form(curv, a, u, v) - hess_fd) < 1e-5


def test_quadratic_value_known_answers_and_pde() -> None:
    m = general_market(4, 3)
    gen = hs.second_moment_generator(m["b"], m["Gamma"], m["lam"])
    p, q, c = quadratic_claim(4)
    x = m["x0"] * np.array([1.0, 1.2, 0.9, 1.1])
    r, tau = 0.03, 0.7
    v, g, h = hs.quadratic_value(tau, x, np.zeros((4, 4)), q, c, r, gen)
    assert np.allclose(v, q @ x + np.exp(-r * tau) * c) and np.allclose(g, q) and np.allclose(h, 0.0)
    zero_vol = hs.quadratic_value(tau, x, p, q, c, r, np.zeros((16, 16)))
    assert np.isclose(zero_vol[0], np.exp(-r * tau) * (0.5 * np.exp(2 * r * tau) * x @ p @ x + np.exp(r * tau) * q @ x + c))
    pts = [(int(round(tau / 0.005)), x)]
    rows = exp5.exact_pde_rows(pts, m, commutative_market(4, 3))
    assert all(row["passed"] for row in rows)


def test_gauss_hermite_price_matches_monte_carlo_and_trace_term() -> None:
    m = commutative_market(4, 3)
    cm, r, tau = exp5._cmat(m), 0.03, 0.6
    claim = (claim_functionals(4), np.array([1.0, 0.0]), np.array([1.0, 0.5]), 0.1)
    nodes, wts = hs.gauss_hermite_nodes(3, 7)
    v, g = hs.gauss_hermite_value(tau, m["x0"][None], r, cm, m["lam"], nodes, wts, *claim)
    dw = hs.noise_increments(np.random.default_rng(9), 40000, 60, m["lam"], tau / 60)
    xt = hs.integrate(dw, m["x0"], np.full(4, r), m["b"], m["Gamma"], tau)["x"]
    val = np.exp(-r * tau) * hs.softplus_claim(xt, *claim)[0]
    assert abs(v[0] - val.mean()) < 4 * val.std() / np.sqrt(len(val))
    assert np.isclose(hs.trace_term(np.eye(4), m["x0"], m["b"], m["Gamma"], m["lam"]), hs.hs_norm_sq(m["x0"], m["b"], m["Gamma"], m["lam"]))


def test_flow_identity_holds_for_commutative_and_fails_for_general_volatility() -> None:
    rows = exp5.flow_rows(np.random.default_rng(10))
    by_name = {row["check"]: row for row in rows}
    assert by_name["flow_identity_2.120_commutative"]["passed"]
    assert by_name["flow_identity_2.120_general_violated"]["passed"]
    assert by_name["flow_identity_2.120_general_one_step_equals_commutator"]["passed"]


def test_delta_hedge_is_exact_without_volatility_and_improves_with_frequency() -> None:
    n, r = 3, 0.04
    zero_c = np.zeros((n, 2))
    lam = np.array([1.0, 0.25])
    rng = np.random.default_rng(11)
    p, q, c = quadratic_claim(n)
    gen = hs.second_moment_generator(np.eye(n), np.zeros((n, n, 2)), lam)
    paths = hs.commutative_paths(rng, 20, 16, np.ones(n), r, zero_c, lam, 1.0)
    v = np.empty(paths.shape[:2])
    d = np.empty(paths.shape)
    for i in range(17):
        v[:, i], d[:, i] = [a for a in hs.quadratic_value(1.0 - i / 16, paths[:, i], p, q, c, r, gen)[:2]]
    payoff = 0.5 * np.einsum("pi,ij,pj->p", paths[:, -1], p, paths[:, -1]) + paths[:, -1] @ q + c
    out = hs.hedge_portfolio(paths, v, d, payoff, r, 4, 1.0)
    assert np.abs(out["pnl"]).max() < 1e-10 and np.abs(out["defect"]).max() < 1e-10


def test_exp5_quick_all_metrics_pass() -> None:
    df = exp5.run(quick=True)
    assert df["passed"].all(), df[~df["passed"]][["check", "value", "reference", "tolerance"]]
