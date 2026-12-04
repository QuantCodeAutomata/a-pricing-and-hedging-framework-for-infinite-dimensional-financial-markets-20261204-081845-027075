"""Tests of the diagonal Hilbert-space GBM (Section 4.1, Theorem 4.1) and of exp8."""
from __future__ import annotations

import numpy as np
import pytest

from data.generate_synthetic import diagonal_market
from exp import exp8
from src import diagonal_gbm as gbm
from src.common import make_rng, mean_se


def test_exact_gbm_moments_and_second_moment_contains_lam_term() -> None:
    rng = make_rng(offset=80)
    mk = diagonal_market(3, vol1=0.4, x_power=0.0)
    x = gbm.simulate_gbm(rng, 200_000, 2, 1.0, mk["x0"], mk["mu"], mk["lam"])[0][:, -1, :]
    m, se = mean_se(x)
    assert np.all(np.abs(m - mk["x0"] * np.exp(mk["mu"])) < 4 * se)
    m2, se2 = mean_se(x**2)
    exact = gbm.second_moment_terms(mk["x0"], mk["mu"], mk["lam"], 1.0)
    assert np.all(np.abs(m2 - exact) < 4 * se2)
    assert np.all(np.abs(m2 - mk["x0"]**2 * np.exp(2 * mk["mu"])) > 4 * se2)  # the lam_i term is present


def test_ols_recovers_log_drift_and_volatility() -> None:
    rng = make_rng(offset=81)
    mk = diagonal_market(4, vol1=0.3)
    x = gbm.simulate_gbm(rng, 4_000, 10, 1.0, mk["x0"], mk["mu"], mk["lam"])[0]
    fit = gbm.ols_gbm_fit(*gbm.log_increment_stats(x), dt=0.1)
    assert np.all(np.abs(fit["log_drift"] - (mk["mu"] - 0.5 * mk["lam"])) < 4 * fit["se_log_drift"])
    assert np.all(np.abs(fit["vol"] - np.sqrt(mk["lam"])) < 4 * fit["se_vol"])


def test_girsanov_shift_makes_discounted_gbm_a_martingale() -> None:
    mk = diagonal_market(5, vol1=0.3, mu_gap_power=0.8)
    theta, eta = gbm.girsanov_shift(mk["mu"], mk["r"], mk["lam"])
    x = np.array([0.7, 1.1, 2.0, 0.4, 1.3])
    assert np.allclose(np.diag(x) @ theta, (mk["mu"] - mk["r"]) * x, atol=1e-15)
    assert np.isclose(eta @ eta, np.sum((mk["mu"] - mk["r"])**2 / mk["lam"]))
    rng = make_rng(offset=82)
    b = rng.standard_normal((400_000, 5))
    z = np.exp(gbm.girsanov_log_density(b, eta, 1.0))
    m, se = mean_se(z)
    assert abs(m - 1.0) < 4 * se
    # P-samples weighted by dQ/dP reproduce the Q-expectation of the discounted state (4.14)
    xt = mk["x0"] * np.exp((mk["mu"] - 0.5 * mk["lam"]) + np.sqrt(mk["lam"]) * b)
    m, se = mean_se(z[:, None] * xt * np.exp(-mk["r"]))
    assert np.all(np.abs(m - mk["x0"]) < 4 * se)


def test_uniqueness_full_rank_and_rank_deficiency_with_zero_coordinates() -> None:
    rng = make_rng(offset=83)
    mk = diagonal_market(6, vol1=0.3, mu_gap_power=0.8)
    states = np.exp(rng.normal(size=(4, 6)))
    sol, rank, res = gbm.solve_shift(states, mk["mu"], mk["r"])
    assert rank == 6 and res < 1e-14 and np.allclose(sol, mk["mu"] - mk["r"], atol=1e-14)
    states[:, :2] = 0.0
    sol, rank, res = gbm.solve_shift(states, mk["mu"], mk["r"])
    assert rank == 4 and res < 1e-14 and np.allclose(sol[:2], 0.0)


def test_series_studies() -> None:
    n = 20_000
    mk = diagonal_market(n, vol1=1.0)
    assert abs(gbm.partial_sums((mk["mu"] - mk["r"])**2 / mk["lam"])[-1] - np.pi**2 / 6) < 1 / n + 1e-9
    for rate in (0.05, 1.0):
        s = gbm.partial_sums(gbm.shift_terms_counterexample(rate, n))
        assert np.isclose(s[-1], gbm.counterexample_closed_form(rate, n), rtol=1e-10)
        assert s[-1] / s[n // 10 - 1] > 900.0  # cubic growth, no limit
    a = 0.5**np.arange(1, 40)
    lam = 1.0 / np.arange(1, 40)**2
    assert np.isclose(gbm.shift_terms_flexible(a, lam, 0.03 + 0 * lam).sum(), np.sum(a**2), rtol=1e-12)
    t = gbm.tail_sums(np.array([1.0, 2.0, 3.0]))
    assert np.allclose(t, [6.0, 5.0, 3.0, 0.0])


def test_familywise_z_grows_with_number_of_tests() -> None:
    assert gbm.familywise_z(1) == pytest.approx(4.0)
    assert gbm.familywise_z(100) > gbm.familywise_z(10) > 4.0


def test_exp8_quick_integration() -> None:
    df = exp8.run(quick=True)
    assert df["passed"].all(), df[~df["passed"]].to_string()
