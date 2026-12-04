"""Tests of the Yosida approximations and the Kolmogorov / Black-Scholes checks of exp2 (Section 2.1)."""
from __future__ import annotations

import numpy as np

from data.generate_synthetic import periodic_fields
from exp import exp2
from src import yosida as ys

K = 32


def test_yosida_multiplier_is_n_a_resolvent() -> None:
    """A_n = n A R(n, A) = n^2 R(n, A) - n (Lemma 2.1), multiplier n i k / (n - i k)."""
    k = np.arange(K + 1)
    for n in (3.0, 50.0):
        resolvent = 1.0 / (n - 1j * k)
        assert np.allclose(ys.yosida_multiplier(n, K), n * 1j * k * resolvent, atol=1e-12)
        assert np.allclose(ys.yosida_multiplier(n, K), n**2 * resolvent - n, atol=1e-10)


def test_group_is_unitary_and_yosida_group_is_contraction() -> None:
    """S(t) is unitary on H; S_n(t) = exp(t A_n) is a contraction because Re A_n <= 0."""
    f = periodic_fields(K)["x"][0]
    for t in (0.1, 0.7):
        assert abs(ys.norm(ys.group_multiplier(t, K) * f) - ys.norm(f)) < 1e-12
        assert ys.norm(ys.yosida_group_multiplier(10.0, t, K) * f) <= ys.norm(f) + 1e-12


def test_yosida_group_converges_strongly_at_rate_one_over_n() -> None:
    """sup_t ||(S_n(t) - S(t)) x|| -> 0 like 1/n for x in D(A^2), and stays below the spectral bound."""
    x = periodic_fields(K)["x"][0]
    t_grid = np.linspace(0.0, 0.5, 21)
    errs, ns = [], np.array([64.0, 256.0, 1024.0])
    for n in ns:
        diff = ys.yosida_group_multiplier(n, t_grid, K)[:, :] - ys.group_multiplier(t_grid, K)
        err = ys.norm(diff * x[None, :]).max()
        assert err <= ys.yosida_error_bound(n, 0.5, x) + 1e-14
        errs.append(err)
    assert np.all(np.diff(errs) < 0)
    assert abs(np.polyfit(np.log(ns), np.log(errs), 1)[0] + 1.0) < 0.1


def test_trace_term_of_quadratic_payoff_kolmogorov_residual_vanishes() -> None:
    """Eq. (2.47) for G(x) = <x, c>^2: u(t, x) is a closed-form quadratic form, so the residual is at roundoff level."""
    fields = periodic_fields(K)
    lam, gamma = ys.noise_eigenvalues(K, 0.5), ys.smoothing_multiplier(K, 3.0)
    res = ys.kolmogorov_residual_quadratic(0.25, fields["x"][0], fields["b"], fields["c"], gamma, lam)
    assert abs(res) < 1e-7


def test_scheme_second_moments_converge_to_continuous_equation() -> None:
    """Weak error of the exponential scheme for E||X_T||^2 is O(dt)."""
    f = exp2._setup(K)
    kb, _, tr = ys.volatility_constants(f["b"], f["c"], f["gamma"], f["lam"])
    ref = ys.continuous_second_moments(f["x"][0], f["b"], kb, tr, np.array([0.5]))[0][0]
    errs = [abs(ys.scheme_second_moments(f["x"][0], f["b"], kb, tr, dt, round(0.5 / dt))[0][-1] - ref) for dt in (1 / 8, 1 / 16, 1 / 32)]
    assert errs[0] > errs[1] > errs[2]
    assert abs(np.polyfit(np.log([1 / 8, 1 / 16, 1 / 32]), np.log(errs), 1)[0] - 1.0) < 0.2


def test_exp2_quick_all_checks_pass() -> None:
    """Integration test of the quick configuration of exp2."""
    df = exp2.run(quick=True)
    assert df["passed"].all(), df.loc[~df["passed"], ["check", "value", "tolerance"]]
