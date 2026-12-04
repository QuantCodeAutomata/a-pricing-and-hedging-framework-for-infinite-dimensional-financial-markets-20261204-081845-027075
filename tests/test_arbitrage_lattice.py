"""Tests of the Hilbert-lattice order, admissible portfolios, the drift mechanism and exp6 (Section 3.1)."""
from __future__ import annotations

import numpy as np
import pytest

from data.generate_synthetic import diagonal_market, general_market
from exp import exp6
from src import arbitrage_lattice as al
from src.common import make_rng, mean_se


def test_order_axioms_and_lattice_operations() -> None:
    rng = make_rng(offset=60)
    x, y, z = (rng.integers(0, 3, size=(500, 3)).astype(float) for _ in range(3))
    assert al.leq(x, x).all()
    assert not (al.leq(x, y) & al.leq(y, x) & np.any(x != y, axis=1)).any()
    assert not (al.leq(x, y) & al.leq(y, z) & ~al.leq(x, z)).any()
    s, i = al.lattice_sup(x, y), al.lattice_inf(x, y)
    assert al.leq(x, s).all() and al.leq(y, s).all() and al.leq(i, x).all() and al.leq(i, y).all()
    upper = np.maximum(s, z)
    assert al.leq(s, upper).all()
    assert (al.leq(x, y) == al.in_cone(y - x)).all()
    assert not al.in_cone(np.array([1.0, -1e-9])) and al.in_cone(np.zeros(2)) and not al.in_cone_nonzero(np.zeros(2))
    assert al.in_cone_nonzero(np.array([0.0, 2.0]))


def test_arbitrage_event_requires_zero_initial_value_and_nonzero_cone_value() -> None:
    zero, e1 = np.zeros(3), np.eye(3)[0]
    assert al.arbitrage_event(zero, e1) and not al.arbitrage_event(zero, zero)
    assert not al.arbitrage_event(zero, e1 - 0.1 * np.eye(3)[1]) and not al.arbitrage_event(np.ones(3), e1)


def test_clopper_pearson_bounds() -> None:
    lo, hi = al.clopper_pearson(0, 1000)
    assert lo == 0.0 and 0.0 < hi < 0.02
    lo, hi = al.clopper_pearson(500, 1000)
    assert lo < 0.5 < hi and hi - lo < 0.15
    assert al.clopper_pearson(1000, 1000)[1] == 1.0


@pytest.mark.parametrize("kind", ["buy_hold", "tanh_col", "tanh_row", "piecewise", "delta"])
def test_fast_gain_matches_operator_matrices(kind: str) -> None:
    rng = make_rng(offset=61)
    mk = diagonal_market(4, 0.3, r_low=0.03, r_high=0.03)
    spec = al.make_portfolio(rng, kind, 4, 10, dense=True)
    y = al.discounted_state(rng, 6, 10, 1.0, mk["x0"], mk["lam"])
    x = y[:, 3, :] * np.exp(0.03 * 0.3)
    dy = y[:, 4, :] - y[:, 3, :]
    fast = al.gain_increment(spec, 3, x, dy, mk["x0"], mk["r"], np.sqrt(mk["lam"]), 1.0, 10)
    ref = np.einsum("pij,pj->pi", al.phi_matrix(spec, 3, x, mk["x0"], mk["r"], np.sqrt(mk["lam"]), 1.0, 10), dy)
    assert np.allclose(fast, ref, atol=1e-14)
    assert np.allclose(al.phi_matrix(spec, 0, mk["x0"][None], mk["x0"], mk["r"], np.sqrt(mk["lam"]), 1.0, 10)[0] @ mk["x0"]
                       + al.initial_bank_value(spec, mk["x0"], mk["r"], np.sqrt(mk["lam"]), 1.0, 10), 0.0, atol=1e-14)


def test_portfolio_terminal_value_is_a_martingale_transform_not_in_cone() -> None:
    rng = make_rng(offset=62)
    mk = diagonal_market(3, 0.4, r_low=0.02, r_high=0.02)
    y = al.discounted_state(rng, 80_000, 8, 1.0, mk["x0"], mk["lam"])
    spec = al.make_portfolio(rng, "tanh_col", 3, 8, dense=True)
    v, inc = al.terminal_values(spec, y, mk["x0"], mk["r"], mk["lam"], 1.0, (4, 8))
    m, se = mean_se(v)
    assert np.all(np.abs(m) < 4 * se)
    assert 0.0 < al.in_cone(v).mean() < 0.5
    assert np.all(np.abs(inc.mean(axis=0)) < 4 * inc.std(axis=0) / np.sqrt(len(inc)))
    zero_v, _ = al.terminal_values(al.make_portfolio(rng, "zero", 3, 8, True), y, mk["x0"], mk["r"], mk["lam"], 1.0)
    assert np.all(zero_v == 0.0) and not al.in_cone_nonzero(zero_v).any()


def test_kernel_projector_and_drift_outside_range() -> None:
    rng = make_rng(offset=63)
    mk = general_market(6, 3)
    states = mk["x0"] * np.exp(0.2 * rng.normal(size=(20, 6)))
    bmat = al.noise_matrix(states, mk["b"], mk["Gamma"])
    proj = al.kernel_projector(bmat)
    assert np.allclose(proj @ proj, proj, atol=1e-12) and np.allclose(proj, np.swapaxes(proj, 1, 2))
    assert np.allclose(np.swapaxes(bmat, 1, 2) @ proj, 0.0, atol=1e-12)
    assert np.allclose(np.trace(proj, axis1=1, axis2=2), 3.0)
    w = rng.normal(size=6)
    out = al.mechanism_paths(rng, mk, lambda x: al.force_outside_range(x, w, 0.3), 500, 40, 1.0)
    assert out["drift"].min() > 0.0 and np.abs(out["stoch"]).max() < 1e-12
    inside = al.mechanism_paths(rng, mk, lambda x: al.force_in_range(x, mk["b"], mk["Gamma"], rng.normal(size=3)), 200, 20, 1.0)
    assert np.abs(inside["drift"]).max() < 1e-12 and inside["fraction"].max() < 1e-12


def test_range_subtlety_for_compact_volatility() -> None:
    i = np.arange(1, 20_001, dtype=float)
    c, s = 1.0 / i, 1.0 / i
    norms, res = al.shift_norm_truncated(c, s, [10, 100, 1000])
    assert np.allclose(norms, np.sqrt([10, 100, 1000])) and np.allclose(res, 0.0)
    resid = [al.bounded_shift_residual(c, s, b) for b in (5.0, 10.0, 20.0)]
    assert resid[0] > resid[1] > resid[2] > 0.0
    for b, r_opt in zip((5.0, 10.0, 20.0), resid):
        assert r_opt <= al.tail_floor(c, s, b)[1]
    assert al.bounded_shift_residual(c[:10], s[:10], 100.0) == 0.0


def test_exp6_quick_integration() -> None:
    df = exp6.run(quick=True)
    assert df["passed"].all(), df[~df["passed"]].to_string()
