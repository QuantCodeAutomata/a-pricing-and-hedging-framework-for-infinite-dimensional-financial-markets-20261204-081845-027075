"""Tests of the segmented two-market model in H = R^2 (Section 4.3)."""
from __future__ import annotations

import numpy as np

from exp import exp13
from src import segmented_market as sm
from src.common import make_rng

MKT = {"r": np.array([0.03, 0.05]), "sigma": np.array([0.2, 0.3]), "x0": np.array([1.0, 1.0])}
CLAIM = {"eps": 0.0, "k1": 1.0, "c": 0.5, "k2": 1.0, "k3": 0.0}
X = np.array([[1.0, 1.0], [1.2, 0.8], [0.9, 1.1]])


def test_psi_matrix_solves_account_equations() -> None:
    """Psi_t of (4.127) satisfies Psi B = R and Psi A B = Q for arbitrary R, Q."""
    rng = np.random.default_rng(0)
    rr, qq = rng.normal(size=(5, 2)), rng.normal(size=(5, 2))
    psi = sm.psi_matrix(rr, qq, 0.7, MKT["r"])
    b, ab = sm.account_vectors(0.7, MKT)
    assert np.allclose(psi @ b, rr, atol=1e-13) and np.allclose(psi @ ab, qq, atol=1e-13)


def test_symbolic_solution_matches_paper_formula() -> None:
    assert sm.symbolic_psi_defect() == 0


def test_closed_forms_match_quadrature_and_quantlib() -> None:
    exact = sm.closed_form_hard_price(X, 0.6, MKT, CLAIM)
    assert np.abs(sm.price_value(X, 0.6, MKT, CLAIM, sm.gh_grid(200)) - exact).max() < 3e-4
    ql_price = sm.quantlib_call(1.1, 1.0, 0.03, 0.2, 219 / 365)
    leg = sm.closed_form_hard_price(np.array([[1.1, 1.0]]), 219 / 365, MKT, dict(CLAIM, c=0.0))[0, 0]
    assert abs(ql_price - leg) < 1e-10


def test_pricing_equation_and_fd_greeks() -> None:
    g = sm.closed_form_greeks(X, 0.6, MKT, CLAIM)
    assert np.abs(sm.pde_residual(X, MKT, g)).max() < 1e-12
    fd = sm.fd_greeks(lambda y, s: sm.closed_form_hard_price(y, s, MKT, CLAIM), X, 0.6)
    assert np.abs(g["DV"] - fd["DV"]).max() < 1e-6
    assert np.abs(g["dtV"] - fd["dtV"]).max() < 1e-6
    assert np.abs(g["DV"][:, 1, :] - fd["DV"][:, 1, :]).max() < 1e-6 and np.abs(g["DV"][:, 0, 1]).min() > 0.0


def test_quadrature_greeks_of_smoothed_claim() -> None:
    claim, grid = dict(CLAIM, eps=0.1), sm.gh_grid(60)
    g = sm.price_and_greeks(X, 0.6, MKT, claim, grid)
    fd = sm.fd_greeks(lambda y, s: sm.price_value(y, s, MKT, claim, grid), X, 0.6)
    assert np.abs(g["DV"] - fd["DV"]).max() < 1e-6
    assert np.abs(g["dtV"] - fd["dtV"]).max() < 1e-6
    assert np.abs(sm.pde_residual(X, MKT, g)).max() < 1e-3


def test_hedging_full_portfolio_vs_single_market() -> None:
    """Two-market error shrinks with dt, single-market error variance stays near the theoretical positive limit."""
    rng = make_rng(offset=131)
    coarse = sm.simulate_hedges(MKT, CLAIM, 10, 3000, 1.0, rng, 3000)
    fine = sm.simulate_hedges(MKT, CLAIM, 40, 3000, 1.0, rng, 3000)
    assert np.sqrt((fine["error_full"] ** 2).sum(1).mean()) < 0.75 * np.sqrt((coarse["error_full"] ** 2).sum(1).mean())
    assert abs(fine["error_single"].var() - fine["quadrature"].mean()) < 0.003
    assert fine["error_single"].var() > 0.01
    assert max(fine["worst"].values()) < 1e-12


def test_exp13_quick() -> None:
    assert exp13.run(quick=True)["passed"].all()
