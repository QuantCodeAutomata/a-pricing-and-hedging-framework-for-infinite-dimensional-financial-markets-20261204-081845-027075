"""Tests of the completeness tools (Section 3.2) and of exp7."""
from __future__ import annotations

import numpy as np

from data.generate_synthetic import diagonal_market
from exp import exp7
from src import completeness as cp
from src.black_scholes import bs_call


def _market(n: int = 6) -> dict:
    return diagonal_market(n, vol1=0.2, lam_power=2.0)


def test_replication_operator_solves_T_R_equals_Z_for_injective_R() -> None:
    m = _market()
    x = m["x0"] * np.linspace(0.8, 1.3, 6)
    r_mat = cp.risky_matrix(x, m["lam"], 4)
    z = np.random.default_rng(0).standard_normal((6, 4))
    t_op = cp.replication_operator(z, r_mat)
    assert np.allclose(t_op @ r_mat, z, atol=1e-12)
    assert np.allclose(t_op, z @ np.linalg.pinv(r_mat), atol=1e-12)


def test_risky_matrix_is_injective_only_with_enough_assets() -> None:
    m = _market(4)
    assert np.linalg.matrix_rank(cp.risky_matrix(m["x0"], m["lam"], 4)) == 4
    wide = cp.risky_matrix(m["x0"], m["lam"], 7)
    assert wide.shape == (4, 7) and np.linalg.matrix_rank(wide) == 4


def test_call_integrand_matches_bs_delta_and_ito_representation() -> None:
    m = _market(3)
    lam, r, x0 = m["lam"], m["r"], m["x0"]
    a, k, off = np.ones(3), x0.copy(), np.zeros(3)
    s, h = 0.4, 1e-5
    z = cp.martingale_integrand("call", s, x0, r, lam, a, k, 1.0)
    fd = (bs_call(x0 * (1 + h), k, r, np.sqrt(lam), 0.6) - bs_call(x0 * (1 - h), k, r, np.sqrt(lam), 0.6)) / (2 * h * x0)
    assert np.allclose(z, np.exp(-r * s) * fd * np.sqrt(lam) * x0, rtol=1e-6)
    price0 = cp.terminal_price("call", 0.0, x0, r, lam, a, k, off, 1.0)
    mean, _ = cp.terminal_moments("call", x0, r, lam, a, k, off, 1.0)
    assert np.allclose(price0, np.exp(-r) * mean)


def test_terminal_moments_match_sampling() -> None:
    m = _market(4)
    a, k, off = np.ones(4), m["x0"].copy(), np.zeros(4)
    xt = cp.sample_terminal(np.random.default_rng(1), 400_000, m["x0"], m["r"], m["lam"], 1.0)
    for kind, kk in (("call", k), ("linear", np.zeros(4))):
        g = cp.payoff(kind, xt, a, kk, off)
        mean, var = cp.terminal_moments(kind, m["x0"], m["r"], m["lam"], a, kk, off, 1.0)
        assert np.allclose(g.mean(0), mean, atol=5e-4) and np.allclose(g.var(0), var, rtol=2e-2)


def test_truncated_claim_is_conditional_expectation_and_error_decreases() -> None:
    m = _market(8)
    a, off = coefficient_arrays(8)
    xt = cp.sample_terminal(np.random.default_rng(2), 5000, m["x0"], m["r"], m["lam"], 1.0)
    xi = cp.payoff("linear", xt, a, np.zeros(8), off)
    mean, var = cp.terminal_moments("linear", m["x0"], m["r"], m["lam"], a, np.zeros(8), off, 1.0)
    errs = [cp.tail_error_closed_form(var, n) for n in range(9)]
    assert all(e1 > e2 for e1, e2 in zip(errs[:-1], errs[1:])) and errs[-1] == 0.0
    full = cp.truncated_claim(xi, mean, 8)
    assert np.array_equal(full, xi)
    assert np.allclose(cp.truncated_claim(xi, mean, 3)[:, 3:], mean[3:])


def coefficient_arrays(n: int) -> tuple[np.ndarray, np.ndarray]:
    return 1.0 / np.arange(1, n + 1), np.full(n, 0.1)


def test_hedge_error_vanishes_for_linear_claim_and_shrinks_for_call() -> None:
    m = _market(3)
    a, off = np.array([1.0, 0.5, 0.2]), np.full(3, 0.1)
    rng = np.random.default_rng(3)
    err = cp.hedge_errors(rng, 200, 10, m["x0"], m["r"], m["lam"], "linear", a, np.zeros(3), off, 1.0, "bank")
    assert np.abs(err).max() < 1e-12
    k = m["x0"].copy()
    rms = [np.sqrt(np.mean(cp.hedge_errors(rng, 4000, steps, m["x0"], m["r"], m["lam"], "call", np.ones(3), k, np.zeros(3), 1.0, "bank")[:, 0]**2))
           for steps in (8, 32, 128)]
    assert rms[0] > rms[1] > rms[2]


def test_shift_equation_unique_in_injective_and_not_unique_in_non_injective_market() -> None:
    m = _market(4)
    f = (m["mu"] - m["r"]) * m["x0"]
    eta, resid, kdim = cp.shift_equation(cp.risky_matrix(m["x0"], m["lam"], 4), f)
    assert kdim == 0 and resid < 1e-12 and np.allclose(eta, (m["mu"] - m["r"]) / np.sqrt(m["lam"]))
    eta, resid, kdim = cp.shift_equation(cp.risky_matrix(m["x0"], m["lam"], 6), f)
    assert kdim == 2 and resid < 1e-12 and np.allclose(eta[4:], 0.0)


def test_incompleteness_claim_has_diverging_position_norm() -> None:
    rows, df = exp7.incompleteness_rows(np.random.default_rng(4), 32)
    assert all(r["passed"] for r in rows)
    assert np.all(np.diff(df["incomplete"]) > 0) and np.isclose(df["incomplete"].iloc[-1], 32**0.3)


def test_exp7_quick_all_metrics_pass() -> None:
    df = exp7.run(quick=True)
    assert df["passed"].all(), df[~df["passed"]][["check", "value", "reference", "tolerance"]]
