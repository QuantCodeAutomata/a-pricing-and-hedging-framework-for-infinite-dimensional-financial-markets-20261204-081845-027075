"""Tests of the arithmetic basket call machinery (Example 3, (4.105)-(4.111))."""
from __future__ import annotations

import numpy as np

from exp import exp12
from src import config as cfg
from src.basket_option import (basket_discounted_conditional, basket_discounted_payoff, conditional_gamma,
                               conditional_gamma_second, conditional_gamma_slope, gauss_hermite_standard_normal,
                               l1_convergence, monte_carlo, partial_sums, pde_residual_samples,
                               quantlib_forward_call, tail_l1_norm, tensor_gauss_hermite)
from src.black_scholes import bs_call

R, TAU, K, LAM_C = 0.03, 1.0, 1.0, 0.04


def _market(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    i = np.arange(1, n + 1, dtype=float)
    return 2.0**-i, np.ones(n), LAM_C / i**2


def test_gamma_is_black_scholes_call_below_strike() -> None:
    a_vals = np.array([0.0, 0.4, 0.9])
    s1, lam1 = 0.5, LAM_C
    got = conditional_gamma(a_vals, s1, K, R, lam1, TAU) * np.exp(-R * TAU)
    ref = bs_call(s1, K - a_vals, R, np.sqrt(lam1), TAU)
    assert np.allclose(got, ref, atol=1e-13)


def test_gamma_continuous_linear_above_and_slope_in_unit_interval() -> None:
    s1, lam1 = 0.5, LAM_C
    eps = 1e-10
    below = conditional_gamma(np.array(K - eps), s1, K, R, lam1, TAU)
    above = conditional_gamma(np.array(K), s1, K, R, lam1, TAU)
    assert abs(float(below - above)) < 1e-9
    assert np.isclose(float(above), s1 * np.exp(R * TAU))
    grid = np.linspace(0.0, 3.0, 3001)
    slope = conditional_gamma_slope(grid, s1, K, R, lam1, TAU)
    assert slope.min() >= 0.0 and slope.max() <= 1.0
    assert np.all(slope[grid >= K] == 1.0)
    fd = (conditional_gamma(grid + 1e-6, s1, K, R, lam1, TAU) - conditional_gamma(grid - 1e-6, s1, K, R, lam1, TAU)) / 2e-6
    assert np.max(np.abs(fd - slope)) < 1e-6
    assert np.all(conditional_gamma_second(grid, s1, K, R, lam1, TAU) >= 0.0)


def test_gauss_hermite_moments_and_conditioning_identity() -> None:
    z, w = gauss_hermite_standard_normal(12)
    assert np.isclose(w.sum(), 1.0) and np.isclose(w @ z**2, 1.0) and np.isclose(w @ z**4, 3.0)
    a, x, lam = _market(3)
    direct = tensor_gauss_hermite(lambda zz: basket_discounted_payoff(zz, a, x, lam, R, TAU, K), 3, 48)
    cond = tensor_gauss_hermite(lambda zz: basket_discounted_conditional(zz, a, x, lam, R, TAU, K), 2, 24)
    assert abs(direct - cond) < 5e-5  # the direct integrand has a kink, so its quadrature converges slowly
    assert abs(tensor_gauss_hermite(lambda zz: basket_discounted_conditional(zz, a, x, lam, R, TAU, K), 2, 24)
               - tensor_gauss_hermite(lambda zz: basket_discounted_conditional(zz, a, x, lam, R, TAU, K), 2, 16)) < 1e-10


def test_conditioning_reduces_variance_and_single_asset_limit() -> None:
    a, x, lam = _market(4)
    rng = np.random.default_rng(0)
    _, _, var_dir = monte_carlo(lambda zz: basket_discounted_payoff(zz, a, x, lam, R, TAU, K), 4, 50_000, rng)
    _, _, var_con = monte_carlo(lambda zz: basket_discounted_conditional(zz, a, x, lam, R, TAU, K), 3, 50_000, rng)
    assert var_con < var_dir
    one = basket_discounted_conditional(np.zeros((1, 0)), a[:1], x[:1], lam[:1], R, TAU, 0.3)
    assert np.isclose(float(one[0]), float(bs_call(a[0] * x[0], 0.3, R, np.sqrt(lam[0]), TAU)))


def test_l1_tail_exact_and_gamma_lipschitz() -> None:
    a, x, lam = _market(30)
    assert np.isclose(tail_l1_norm(a, x, R, TAU, 5), np.exp(R * TAU) * 2.0**-5 * (1 - 2.0**-25))
    rng = np.random.default_rng(1)
    out = l1_convergence(a, x, lam, R, TAU, K, [3, 6, 10], 40_000, rng, 20_000)
    assert out[0]["mc_l1_A"] > out[1]["mc_l1_A"] > out[2]["mc_l1_A"]
    for row in out:
        assert row["mc_l1_gamma"] <= row["mc_l1_A"] + 1e-15
        assert abs(row["mc_l1_A"] - row["exact_l1_A"]) < 0.05 * row["exact_l1_A"]
    cum = partial_sums(rng.standard_normal((5, 29)), a, x, lam, R, TAU)
    assert np.all(np.diff(cum, axis=1) > 0.0)


def test_pde_residual_vanishes_and_detects_wrong_sign() -> None:
    n = 6
    a, x, lam = _market(n)
    z = np.random.default_rng(2).standard_normal((100_000, n - 1))
    d = pde_residual_samples(z, x, a, lam, R, TAU, K, 2e-3)
    se = d["residual"].std(ddof=1) / np.sqrt(len(z))
    assert abs(d["residual"].mean()) < 4.0 * se
    wrong = d["residual"] - 2.0 * d["dt"]
    assert abs(wrong.mean()) > 20.0 * se


def test_quantlib_matches_conditional_call() -> None:
    for days in (73, 365):
        tau = days / 365.0
        for a_val in (0.0, 0.5):
            ours = np.exp(-R * tau) * conditional_gamma(np.array(a_val), 0.5, K, R, LAM_C, tau)
            assert abs(quantlib_forward_call(a_val, 0.5, K, R, LAM_C, days) - float(ours)) < 1e-12


def test_exp12_quick_all_checks_pass() -> None:
    df = exp12.run(quick=True)
    assert df["passed"].all(), df.loc[~df["passed"], ["check", "value", "reference", "tolerance"]]
    assert cfg.EXP12_N_SMALL <= 5
