"""Tests of the finite-N Gaussian representation and the Kolmogorov equation (Section 4.1, (4.51)-(4.76))."""
from __future__ import annotations

import numpy as np

from data.generate_synthetic import diagonal_market, strikes
from exp import exp9
from src.kolmogorov_gauss import (call_closed_form, flow, flow_multiplier, gh_expect, integrand_dt, integrand_dx_ax,
                                  integrand_dxx, integrand_dxx_ibp, integrand_ibp_lhs, integrand_ibp_rhs,
                                  integrand_u, kolmogorov_residual_integrand, kolmogorov_rhs, mc_expect, qmc_expect,
                                  reference_1d)

N, T_EVAL = 3, 0.5
MARKET = diagonal_market(N, x_power=1.5)
X, R, LAM = MARKET["x0"], MARKET["r"], MARKET["lam"]
K = strikes(X, 1.0)


def test_flow_moments_follow_wiener_coordinate_variance() -> None:
    log_m = lambda z: np.log(flow_multiplier(T_EVAL, R, LAM, z))
    mean = gh_expect(lambda z: log_m(z), N, 6)
    second = gh_expect(lambda z: (log_m(z) - mean) ** 2, N, 6)
    assert np.allclose(mean, (R - 0.5 * LAM) * T_EVAL, atol=1e-13)
    assert np.allclose(second, LAM * T_EVAL, atol=1e-13)  # <W(t), e_i> has variance lam_i t
    assert np.allclose(gh_expect(lambda z: flow(T_EVAL, X, R, LAM, z), N, 10), X * np.exp(R * T_EVAL), atol=1e-13)


def test_quadrature_rules_agree_on_smooth_integrand() -> None:
    f = lambda z: integrand_u("tanh", T_EVAL, X, R, LAM, K, z)
    ref = gh_expect(f, N, 12)
    qmc, qmc_se = qmc_expect(f, N, 12, 8, 3)
    mc, mc_se = mc_expect(f, N, 40_000, np.random.default_rng(0))
    assert np.all(np.abs(qmc - ref) < 5.0 * qmc_se + 1e-9)
    assert np.all(np.abs(mc - ref) < 5.0 * mc_se + 1e-9)


def test_smooth_payoff_satisfies_kolmogorov_and_integration_by_parts() -> None:
    args = ("tanh", T_EVAL, X, R, LAM, K)
    dt = gh_expect(lambda z: integrand_dt(*args, z), N, 12)
    dx = gh_expect(lambda z: integrand_dx_ax(*args, z), N, 12)
    dxx = gh_expect(lambda z: integrand_dxx(*args, z), N, 12)
    dxx_ibp = gh_expect(lambda z: integrand_dxx_ibp(*args, z), N, 12)
    lhs = gh_expect(lambda z: integrand_ibp_lhs(*args, z), N, 12)
    rhs = gh_expect(lambda z: integrand_ibp_rhs(*args, z), N, 12)
    assert np.allclose(lhs, rhs, atol=1e-12)  # (4.65)
    assert np.allclose(dxx, dxx_ibp, atol=1e-11)  # (4.68) equals the G''-free form
    assert np.allclose(dt, kolmogorov_rhs(dx, dxx, X, LAM), atol=1e-12)  # (4.61)
    res = gh_expect(lambda z: kolmogorov_residual_integrand(*args, z), N, 12)
    assert np.max(np.abs(res)) < 1e-12
    assert np.allclose(dxx, np.diag(np.diag(dxx)))


def test_time_derivative_matches_finite_difference() -> None:
    h = 1e-5
    u = lambda t: gh_expect(lambda z: integrand_u("tanh", t, X, R, LAM, K, z), N, 12)
    fd = (u(T_EVAL + h) - u(T_EVAL - h)) / (2 * h)
    dt = gh_expect(lambda z: integrand_dt("tanh", T_EVAL, X, R, LAM, K, z), N, 12)
    assert np.allclose(dt, fd, atol=1e-8)


def test_call_needs_dirac_mass_and_closed_forms_hold() -> None:
    x, r, lam = MARKET["x0"], MARKET["r"], MARKET["lam"]
    ref = reference_1d("call", T_EVAL, x, r, lam, K)
    cf = call_closed_form(T_EVAL, x, r, lam, K)
    assert np.allclose(ref["u"], cf["u"], atol=1e-13)
    assert np.allclose(ref["x_dx"], cf["x_dx"], atol=1e-10)
    assert np.allclose(ref["x2_dxx_ibp"], cf["x2_dxx"], atol=1e-10)  # (4.65) reproduces the Black-Scholes gamma (4.91)
    args = ("call", T_EVAL, x, r, lam, K)
    naive = gh_expect(lambda z: kolmogorov_residual_integrand(*args, z), N, 24)
    assert np.max(np.abs(naive)) > 1e-3  # G'' = 0 almost everywhere would give a wrong equation
    dt = ref["dt"]
    full = dt - r * ref["x_dx"] - 0.5 * lam * cf["x2_dxx"]
    assert np.max(np.abs(full)) < 1e-10  # with the Dirac mass the equation holds


def test_call_derivative_of_closed_form_is_delta_and_u_positive() -> None:
    ref = reference_1d("call", T_EVAL, X, R, LAM, K)
    assert np.all(ref["u"] > 0.0) and np.all(ref["u"] <= X * np.exp(R * T_EVAL))
    assert np.all((ref["x_dx"] > 0.0) & (ref["x_dx"] < X * np.exp(R * T_EVAL)))


def test_exp9_quick_all_checks_pass() -> None:
    df = exp9.run(quick=True)
    assert df["passed"].all(), df.loc[~df["passed"], ["check", "value", "reference", "tolerance"]]
