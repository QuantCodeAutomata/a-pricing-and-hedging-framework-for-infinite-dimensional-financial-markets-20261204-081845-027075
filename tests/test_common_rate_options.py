"""Tests of the common-rate diagonal call options of Example 2 (Section 4.2) and of experiment 11."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.special import ndtr

from data.generate_synthetic import coefficient_sequence, common_rate_market, strikes
from exp import exp11
from src.black_scholes import bs_call
from src.common import make_rng
from src.common_rate_options import (condition_partial_sums, delta, legs, mc_value, pde_residual_analytic,
                                     pde_residual_fd, simulate_hedge, truncated_residuals, value)

T, R = 1.0, 0.05


@pytest.fixture(scope="module")
def setup() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    m = common_rate_market(8, R, 0.04)
    x = m["x0"]
    return x, strikes(x), coefficient_sequence(8, "geometric", 0.5), m["lam"]


def test_condition_4_20_partial_sums_converge_to_pi_squared_over_6c() -> None:
    for c in (1.0, 0.04):
        m = common_rate_market(100_000, R, c)
        s = condition_partial_sums(R, m["mu"], m["lam"])
        assert np.all(np.diff(s) > 0)
        assert s[-1] == pytest.approx(np.pi**2 / (6 * c), abs=1.0 / (c * 100_000))


def test_value_is_weighted_sum_of_legs_and_bounded(setup) -> None:
    x, k, a, lam = setup
    leg = legs(0.25, x, k, R, lam, T)
    assert value(0.25, x, a, k, R, lam, T) == pytest.approx(np.sum(a * bs_call(x, k, R, np.sqrt(lam), 0.75)))
    assert np.all(leg >= 0) and np.all(leg <= x)
    assert 0.0 <= value(0.25, x, a, k, R, lam, T) <= np.sum(a * x)


def test_value_at_maturity_is_payoff(setup) -> None:
    x, k, a, lam = setup
    y = x * np.linspace(0.8, 1.3, x.size)
    assert value(T, y, a, k, R, lam, T) == pytest.approx(np.sum(a * np.maximum(y - k, 0.0)))


def test_pde_residuals_vanish(setup) -> None:
    x, k, a, lam = setup
    assert abs(np.sum(pde_residual_analytic(0.4, x, a, k, R, lam, T))) < 1e-12
    assert abs(pde_residual_fd(0.4, x, a, k, R, lam, T, 0.01, 1e-3)) < 1e-5


def test_truncated_equations(setup) -> None:
    x, k, a, lam = setup
    r2142, r2143, tail = truncated_residuals(0.3, x, a, k, R, lam, T, [1, 2, 4, 8])
    assert np.max(np.abs(r2142)) < 1e-12
    assert np.allclose(r2143, tail, atol=1e-12)
    assert abs(r2143[-1]) < 1e-12  # all coordinates retained: equation (4.100) itself
    assert abs(r2143[0]) > 1e-5  # cutting the series after one coordinate leaves a residual


def test_delta_is_gradient_of_value(setup) -> None:
    x, k, a, lam = setup
    h = 1e-6
    for i in (0, 2):
        up, dn = x.copy(), x.copy()
        up[i] += h
        dn[i] -= h
        fd = (value(0.25, up, a, k, R, lam, T) - value(0.25, dn, a, k, R, lam, T)) / (2 * h)
        assert fd == pytest.approx(delta(0.25, x, a, k, R, lam, T)[i], abs=1e-6)


def test_monte_carlo_matches_closed_form(setup) -> None:
    x, k, a, lam = setup
    mean, se = mc_value(0.75, x, a, k, R, lam, 200_000, make_rng(offset=11), 50_000)
    assert abs(mean - value(0.25, x, a, k, R, lam, T)) < 4.5 * se


def test_hedge_replicates_with_error_shrinking_like_sqrt_dt(setup) -> None:
    x, k, a, lam = setup
    kw = dict(x0=x, a=a, strike=k, r=R, lam=lam, big_t=T, n_paths=3000, chunk=1500, n_trunc=[8], mart_steps=[4])
    coarse = simulate_hedge(n_steps=20, rng=make_rng(offset=11), **kw)
    fine = simulate_hedge(n_steps=80, rng=make_rng(offset=11), **kw)
    assert abs(coarse["pnl_mean"][0]) < 4.5 * coarse["pnl_se"][0]
    assert abs(fine["pnl_mean"][0]) < 4.5 * fine["pnl_se"][0]
    assert fine["pnl_std"][0] < 0.65 * coarse["pnl_std"][0]  # 1 / sqrt(4) = 0.5
    assert fine["defect_rms"] < 0.35 * coarse["defect_rms"]  # order dt: 1/4
    assert abs(coarse["mart_mean"][0] - coarse["v0"]) < 4.5 * coarse["mart_se"][0]


def test_hedge_fast_legs_agree_with_black_scholes(setup) -> None:
    x, k, a, lam = setup
    d1 = (np.log(x / k) + (R + 0.5 * lam) * 0.5) / np.sqrt(lam * 0.5)
    leg = x * ndtr(d1) - k * np.exp(-R * 0.5) * ndtr(d1 - np.sqrt(lam * 0.5))
    assert np.allclose(leg, legs(0.5, x, k, R, lam, T), atol=1e-14)


def test_truncated_hedge_has_bias_equal_to_tail_price(setup) -> None:
    x, k, a, lam = setup
    out = simulate_hedge(x, a, k, R, lam, T, 40, 4000, make_rng(offset=11), 2000, [2, 8], [40])
    tail = np.sum(a[2:] * legs(0.0, x, k, R, lam, T)[2:])
    assert out["pnl_mean"][0] == pytest.approx(-np.exp(R * T) * tail, abs=4.5 * out["pnl_se"][0])


def test_experiment_11_quick() -> None:
    df = exp11.run(quick=True)
    assert df["passed"].all(), df[~df["passed"]]
