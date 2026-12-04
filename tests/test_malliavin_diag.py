"""Tests of the diagonal Clark-Ocone machinery (Theorem 2.7, Eqs. (2.93)-(2.107))."""
from __future__ import annotations

import numpy as np
from scipy.integrate import quad

from data.generate_synthetic import diagonal_market, diagonal_payoff_parameters
from exp import exp4
from src import malliavin_diag as md
from src.black_scholes import bs_call

N = 4


def _setup() -> tuple[dict, dict]:
    return diagonal_market(N, vol1=0.3), diagonal_payoff_parameters(N)


def test_price_matches_black_scholes_and_scalar_quadrature() -> None:
    mkt, pay = _setup()
    x, tau = np.array([[1.1, 0.9, 1.05, 0.95]]), 0.5
    v = md.price(x, tau, mkt, pay)[0]
    for a in range(N):
        vol = np.sqrt(mkt["lam"][a])
        if pay["is_call"][a]:
            ref = bs_call(x[0, a], pay["strike"][a], mkt["r"][a], vol, tau)
        else:
            m, s = (mkt["r"][a] - 0.5 * mkt["lam"][a]) * tau, vol * np.sqrt(tau)
            f = lambda z: np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi) * pay["amp"][a] * np.tanh(
                pay["gain"][a] * (x[0, a] * np.exp(m + s * z) - pay["strike"][a]))
            ref = np.exp(-mkt["r"][a] * tau) * quad(f, -12, 12, epsabs=1e-13)[0]
        assert abs(v[a] - ref) < 1e-10


def test_delta_matches_finite_difference() -> None:
    mkt, pay = _setup()
    x, tau, h = np.array([[1.1, 0.9, 1.05, 0.95]]), 0.7, 1e-5
    d = md.delta(x, tau, mkt, pay)[0]
    for a in range(N):
        up, dn = x.copy(), x.copy()
        up[0, a] += h
        dn[0, a] -= h
        fd = (md.price(up, tau, mkt, pay)[0, a] - md.price(dn, tau, mkt, pay)[0, a]) / (2 * h)
        assert abs(d[a] - fd) < 1e-7


def test_key_identity_clark_ocone() -> None:
    """phi_s B(X_s) f_j = S(s-T) Z_s f_j, Eq. (2.98): delta (likelihood ratio / Phi(d1)) against the g' partial moment."""
    mkt, pay = _setup()
    x = np.exp(0.25 * np.random.default_rng(0).standard_normal((50, N)))
    for tau in (0.1, 0.5, 1.0):
        assert np.abs(md.key_identity_residual(x, tau, mkt, pay)).max() < 1e-10


def test_flow_identity_orders_and_exactness() -> None:
    """Exact exponential step reproduces D_sX_T = B(X_s)-restart exactly; Euler/Milstein converge at orders 1/2 and 1."""
    mkt, _ = _setup()
    rng = np.random.default_rng(1)
    xs = np.ones(N)
    errs = {"exact": [], "euler": [], "milstein": []}
    for steps in (10, 40):
        dt = 0.5 / steps
        db = np.sqrt(dt) * rng.standard_normal((20000, steps, N))
        for sch in errs:
            errs[sch].append(md.flow_identity_error(xs, db, mkt, dt, sch))
    assert max(errs["exact"]) < 1e-12
    assert 1.6 < errs["euler"][0] / errs["euler"][1] < 2.5
    assert errs["milstein"][0] / errs["milstein"][1] > 3.0


def test_cameron_martin_derivative_converges() -> None:
    mkt, _ = _setup()
    dt = 0.5 / 32
    db = np.sqrt(dt) * np.random.default_rng(2).standard_normal((500, 32, N))
    x = np.ones((500, N))
    e8, e2 = (md.cameron_martin_error(x, db, mkt, dt, w, 1.0) for w in (8, 2))
    assert e2 < e8 / 10 and e2 < 1e-4


def test_bank_account_position_rank_one() -> None:
    """theta_t h = <h, B_t>/|B_t|^2 (V - phi X): theta B_t = V - phi X and theta vanishes on B_t^perp, Eq. (2.106)."""
    mkt, _ = _setup()
    t, v, px = 0.3, np.array([1.0, 2.0, 0.5, 0.7]), np.array([0.4, 1.0, 0.2, 0.1])
    b = np.exp(mkt["r"] * t) * mkt["e"]
    assert np.allclose(md.bank_account_position(b, t, mkt, v, px), v - px, atol=1e-14)
    perp = np.array([b[1], -b[0], 0.0, 0.0])
    assert np.allclose(md.bank_account_position(perp, t, mkt, v, px), 0.0, atol=1e-14)


def test_mild_portfolio_terminal_error_decreases() -> None:
    mkt, pay = _setup()
    rng = np.random.default_rng(3)
    err = []
    for steps in (5, 40):
        sim = md.simulate_mild(mkt, pay, steps, 3000, rng, 1.0, 3000)
        err.append(np.sqrt(np.mean(sim["terminal_error"] ** 2)))
    assert err[1] < 0.6 * err[0]


def test_exp4_quick_all_metrics_pass() -> None:
    df = exp4.run(quick=True)
    assert df["passed"].all(), df[~df["passed"]]
