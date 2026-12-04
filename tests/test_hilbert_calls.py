"""Tests of the Hilbert-valued call options of Example 1 (Section 4.1) and of experiment 10."""
from __future__ import annotations

import numpy as np
import pytest

from data.generate_synthetic import diagonal_market, strikes
from exp import exp10
from src.common import make_rng
from src.hilbert_calls import (call_delta, call_gamma, call_price, estimate_ratios, hvalued_residual_fd, mc_price,
                               pde_residual_closed_form, pde_residual_fd, quantlib_call, tail_norms_sq,
                               terminal_distance)

T = 1.0


@pytest.fixture(scope="module")
def market() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    m = diagonal_market(12, x_power=1.0)
    return m["x0"], strikes(m["x0"]), m["r"], m["lam"]


def test_price_known_answer() -> None:
    """x = K = 1, r = 0, vol = 0.2, tau = 1 gives 2 Phi(0.1) - 1 (Eq. 4.86)."""
    v = call_price(0.0, np.array([1.0]), np.array([1.0]), np.array([0.0]), np.array([0.04]), T)
    assert v[0] == pytest.approx(0.0796556745, abs=1e-9)


def test_bounds_and_terminal_payoff(market) -> None:
    x, k, r, lam = market
    v = call_price(0.3, x, k, r, lam, T)
    assert np.all(v >= 0) and np.all(v <= x)
    assert np.allclose(call_price(T, x, k * 0.9, r, lam, T), np.maximum(x - 0.9 * k, 0.0))


def test_terminal_distance_decreases_like_sqrt_tau(market) -> None:
    x, k, r, lam = market
    d = [terminal_distance(tau, x, k, r, lam) for tau in (1e-3, 1e-4, 1e-5, 1e-6)]
    assert all(a > b for a, b in zip(d, d[1:]))
    assert np.log(d[0] / d[-1]) / np.log(1e3) == pytest.approx(0.5, abs=0.03)


def test_greeks_match_finite_differences(market) -> None:
    x, k, r, lam = market
    v = lambda xx: call_price(0.25, xx, k, r, lam, T)
    h = 1e-5 * x
    assert np.allclose((v(x + h) - v(x - h)) / (2 * h), call_delta(0.25, x, k, r, lam, T), atol=1e-7)
    h = 1e-3 * x * np.sqrt(0.75 * lam)
    fd2 = (v(x + h) - 2 * v(x) + v(x - h)) / h**2
    assert np.allclose(fd2, call_gamma(0.25, x, k, r, lam, T), rtol=0, atol=1e-5 / (x * np.sqrt(0.75 * lam)))


def test_pde_residuals(market) -> None:
    x, k, r, lam = market
    assert np.max(np.abs(pde_residual_closed_form(0.4, x, k, r, lam, T))) < 1e-12
    assert np.max(np.abs(pde_residual_fd(0.4, x, k, r, lam, T, 1e-4, 1e-3))) < 1e-5


def test_pde_residual_is_not_vacuous(market) -> None:
    """The price of another rate does not solve the equation with rate r."""
    x, k, r, lam = market
    v = lambda tt: call_price(tt, x, k, r + 0.02, lam, T)
    d_t = (v(0.4 + 1e-4) - v(0.4 - 1e-4)) / 2e-4
    res = (d_t + r * x * call_delta(0.4, x, k, r + 0.02, lam, T) + 0.5 * lam * x**2 * call_gamma(0.4, x, k, r + 0.02, lam, T)
           - r * v(0.4))
    assert np.max(np.abs(res)) > 1e-3


def test_hvalued_residual_with_cross_terms(market) -> None:
    x, k, r, lam = market
    assert np.linalg.norm(hvalued_residual_fd(0.25, x, k, r, lam, T, 1e-4, 1e-3)) < 1e-5


def test_summability_estimates_and_blowup(market) -> None:
    x, k, r, lam = market
    for t in (0.0, 0.5, 0.99, 0.9999):
        assert all(q <= 1.0 for q in estimate_ratios(t, x, k, r, lam, T))
    ratio = lambda tau: estimate_ratios(T - tau, x, k, r, lam, T)[2]
    assert ratio(1e-6) == pytest.approx(ratio(1e-5), rel=0.05)  # LHS of (4.94) scales like 1/(T-t)


def test_tail_norms_are_reverse_cumulative_sums() -> None:
    v = np.array([3.0, 2.0, 1.0])
    assert np.allclose(tail_norms_sq(v, [0, 1, 2, 3]), [14.0, 5.0, 1.0, 0.0])


def test_monte_carlo_matches_closed_form(market) -> None:
    x, k, r, lam = market
    mean, se = mc_price(0.75, x, k, r, lam, 200_000, make_rng(offset=10), 50_000)
    assert np.max(np.abs(mean - call_price(0.25, x, k, r, lam, T)) / se) < 4.5


def test_quantlib_matches_closed_form(market) -> None:
    x, k, r, lam = market
    for days in (30, 365):
        ql_v = [quantlib_call(x[i], k[i], r[i], np.sqrt(lam[i]), days) for i in range(4)]
        assert np.allclose(ql_v, call_price(T - days / 365, x[:4], k[:4], r[:4], lam[:4], T), atol=1e-10)


def test_experiment_10_quick() -> None:
    df = exp10.run(quick=True)
    assert df["passed"].all(), df[~df["passed"]]
