"""Tests of the operator-valued replication of Theorem 2.6."""
from __future__ import annotations

import numpy as np
from scipy.integrate import quad

from data.generate_synthetic import cross_payoff_parameters, diagonal_market
from exp import exp3
from src import replication as rep


def _setup(n: int = 3, nodes: int = 14):
    mkt = diagonal_market(n, vol1=0.25)
    pay = cross_payoff_parameters(n)
    return mkt, pay, rep.gauss_hermite_grid(n, nodes)


def test_gauss_hermite_moments() -> None:
    z, w = rep.gauss_hermite_grid(2, 6)
    assert abs(w.sum() - 1.0) < 1e-13
    assert abs(np.sum(w * z[:, 0] ** 2) - 1.0) < 1e-12
    assert abs(np.sum(w * z[:, 0] ** 2 * z[:, 1] ** 2) - 1.0) < 1e-12


def test_price_matches_scalar_quadrature_for_coordinatewise_payoff() -> None:
    """With c = d = 0 the price of coordinate a is e^{-r_a tau} E[w_a tanh(h_a X_a - k0_a)] (one-dimensional integral)."""
    mkt = diagonal_market(3, vol1=0.25)
    pay = cross_payoff_parameters(3)
    pay["c"], pay["d"] = np.zeros(3), np.zeros(3)
    x, tau = np.array([[1.1, 0.9, 1.0]]), 0.5
    g = rep.price_and_greeks(x, tau, mkt, pay, rep.gauss_hermite_grid(3, 20))
    for a in range(3):
        m, s = (mkt["r"][a] - 0.5 * mkt["lam"][a]) * tau, np.sqrt(mkt["lam"][a] * tau)
        f = lambda z: np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi) * pay["w"][a] * np.tanh(
            pay["h"][a] * x[0, a] * np.exp(m + s * z) - pay["k0"][a])
        ref = np.exp(-mkt["r"][a] * tau) * quad(f, -12, 12, epsabs=1e-13)[0]
        assert abs(g["V"][0, a] - ref) < 1e-10
    assert np.allclose(g["DV"][0], np.diag(np.diag(g["DV"][0])))


def test_greeks_match_finite_differences_and_pde() -> None:
    mkt, pay, grid = _setup()
    rng = np.random.default_rng(0)
    x = np.exp(0.2 * rng.standard_normal((4, 3)))
    g = rep.price_and_greeks(x, 0.6, mkt, pay, grid, full_hessian=True)
    f = rep.fd_greeks(x, 0.6, mkt, pay, grid, 1e-4)
    assert np.abs(g["DV"] - f["DV"]).max() < 1e-6
    assert np.abs(g["D2V"] - f["D2V"]).max() < 1e-5
    assert np.abs(g["dtV"] - f["dtV"]).max() < 1e-6
    assert np.abs(rep.trace_from_hessian(x, g["D2V"], mkt["lam"]) - g["trace"]).max() < 1e-12
    assert np.abs(rep.pde_residual(x, 0.6, mkt, g)).max() < 1e-6


def test_delta_is_full_matrix() -> None:
    mkt, pay, grid = _setup()
    g = rep.price_and_greeks(np.ones((1, 3)), 0.5, mkt, pay, grid)
    off = g["DV"][0] * (1 - np.eye(3))
    assert np.linalg.norm(off) > 0.05 * np.linalg.norm(g["DV"][0])


def test_theta_projection_equals_min_frobenius_and_interpolates() -> None:
    mkt, pay, grid = _setup()
    x = np.ones((3, 3)) * np.array([0.9, 1.0, 1.2])
    g = rep.price_and_greeks(x, 0.7, mkt, pay, grid)
    h = rep.hedge_ratios(g, x, 0.3, mkt)
    resid = rep.identity_residuals(g, h, x, mkt)
    assert resid["theta_B_minus_R"] < 1e-12 and resid["theta_AB_minus_Q"] < 1e-12
    assert resid["portfolio_2_87"] < 1e-12 and resid["admissibility_2_79"] < 1e-7
    th = rep.theta_min_frobenius(h["B"], h["AB"], h["R"][1], h["Q"][1])
    assert np.abs(th - h["theta"][1]).max() < 1e-12
    # theta vanishes on the orthogonal complement of M_t (theta = theta~ P_M)
    comp = np.linalg.svd(np.stack([h["B"], h["AB"]]))[2][2:]
    assert np.abs(h["theta"][1] @ comp.T).max() < 1e-12


def test_constant_rates_violate_assumption_2_2() -> None:
    b, ab = rep.bank_account(0.4, np.full(3, 0.05))
    assert abs(rep.gram_determinant(b, ab)) < 1e-14
    b, ab = rep.bank_account(0.4, diagonal_market(3)["r"])
    assert rep.gram_determinant(b, ab) > 1e-6


def test_terminal_replication_exact() -> None:
    mkt, pay, _ = _setup()
    x = np.exp(0.3 * np.random.default_rng(2).standard_normal((20, 3)))
    assert rep.terminal_replication_error(x, mkt, pay, 1.0) < 1e-12


def test_self_financing_error_decreases_with_dt() -> None:
    mkt, pay, _ = _setup()
    grid = rep.gauss_hermite_grid(3, 7)
    errs = []
    for steps in (6, 24):
        sim = rep.simulate_hedge(mkt["x0"], mkt, pay, grid, steps, 300, np.random.default_rng(5), 1.0, 300)
        errs.append(np.sqrt(np.mean(np.sum(sim["terminal_error"] ** 2, axis=1))))
    assert errs[1] < 0.75 * errs[0]


def test_exp3_quick_all_checks_pass() -> None:
    df = exp3.run(quick=True)
    assert df["passed"].all(), df[~df["passed"]]
