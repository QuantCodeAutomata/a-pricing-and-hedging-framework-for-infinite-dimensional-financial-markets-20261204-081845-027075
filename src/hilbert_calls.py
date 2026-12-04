"""Hilbert-valued European call options with coordinatewise payoff (x-K)^+ (paper Section 4.1, Example 1).

All functions act on the coordinate vectors x, K, r, lam (shape (n,), or broadcastable arrays);
the H-valued price V(t, x) = sum_i V_i(t, x_i) e_i has the closed form (4.85)-(4.86).
"""
from __future__ import annotations

import numpy as np
import QuantLib as ql
from scipy.stats import norm

from src.black_scholes import bs_call, bs_call_delta, bs_call_gamma, bs_call_theta, d1_d2

Array = np.ndarray


def call_price(t: float, x: Array, strike: Array, r: Array, lam: Array, big_t: float) -> Array:
    """Coordinates V_i(t, x) of the price (4.85)-(4.86), tau = T - t, vol_i = sqrt(lam_i)."""
    return bs_call(x, strike, r, np.sqrt(lam), big_t - t)


def call_delta(t: float, x: Array, strike: Array, r: Array, lam: Array, big_t: float) -> Array:
    """dV_i/dx_i = Phi(d_{1,i}) (4.91)."""
    return bs_call_delta(x, strike, r, np.sqrt(lam), big_t - t)


def call_gamma(t: float, x: Array, strike: Array, r: Array, lam: Array, big_t: float) -> Array:
    """d^2 V_i/dx_i^2 = phi(d_{1,i}) / (x_i sqrt(lam_i (T-t))) (4.91)."""
    return bs_call_gamma(x, strike, r, np.sqrt(lam), big_t - t)


def call_theta_closed_form(t: float, x: Array, strike: Array, r: Array, lam: Array, big_t: float) -> Array:
    """dV_i/dt in calendar time from differentiating (4.86) directly: -x phi(d1) sqrt(lam) / (2 sqrt(tau)) - r K e^{-r tau} Phi(d2)."""
    tau = big_t - t
    vol = np.sqrt(lam)
    d1, d2 = d1_d2(x, strike, r, vol, tau)
    return -x * norm.pdf(d1) * vol / (2.0 * np.sqrt(tau)) - r * strike * np.exp(-r * tau) * norm.cdf(d2)


def pde_residual_helpers(t: float, x: Array, strike: Array, r: Array, lam: Array, big_t: float) -> Array:
    """Residual of (4.95) per coordinate with the Greeks of ``src.black_scholes`` (theta there is defined through the PDE)."""
    vol, tau = np.sqrt(lam), big_t - t
    v = bs_call(x, strike, r, vol, tau)
    return (bs_call_theta(x, strike, r, vol, tau) + r * x * bs_call_delta(x, strike, r, vol, tau)
            + 0.5 * lam * x**2 * bs_call_gamma(x, strike, r, vol, tau) - r * v)


def pde_residual_closed_form(t: float, x: Array, strike: Array, r: Array, lam: Array, big_t: float) -> Array:
    """Residual of (4.95) per coordinate with dV/dt differentiated directly from (4.86) (independent of the PDE)."""
    v = call_price(t, x, strike, r, lam, big_t)
    return (call_theta_closed_form(t, x, strike, r, lam, big_t) + r * x * call_delta(t, x, strike, r, lam, big_t)
            + 0.5 * lam * x**2 * call_gamma(t, x, strike, r, lam, big_t) - r * v)


def pde_residual_fd(t: float, x: Array, strike: Array, r: Array, lam: Array, big_t: float,
                    step_t: float, rel_step: float) -> Array:
    """Central finite-difference residual of (4.95) built only from the price (V_i depends on x_i alone)."""
    v = lambda tt, xx: call_price(tt, xx, strike, r, lam, big_t)
    h = rel_step * x
    v0 = v(t, x)
    d_t = (v(t + step_t, x) - v(t - step_t, x)) / (2.0 * step_t)
    d_x = (v(t, x + h) - v(t, x - h)) / (2.0 * h)
    d_xx = (v(t, x + h) - 2.0 * v0 + v(t, x - h)) / h**2
    return d_t + r * x * d_x + 0.5 * lam * x**2 * d_xx - r * v0


def hvalued_residual_fd(t: float, x: Array, strike: Array, r: Array, lam: Array, big_t: float,
                        step_t: float, rel_step: float) -> Array:
    """H-valued residual of the weak equation (2.141) with B(x)e_j = x_j e_j, by finite differences in directions of H.

    d_t V + D_x V[Ax] + (1/2) sum_j lam_j D_xx V[x_j e_j, x_j e_j] - A V; V is evaluated as a map R^n -> R^n, so that
    the cross terms j != i (which vanish for the diagonal price) are computed rather than assumed.
    """
    n = x.size
    v = lambda tt, xx: call_price(tt, xx, strike, r, lam, big_t)
    v0 = v(t, x)
    d_t = (v(t + step_t, x) - v(t - step_t, x)) / (2.0 * step_t)
    drift_dir = r * x
    s = rel_step
    d_x = (v(t, x + s * drift_dir) - v(t, x - s * drift_dir)) / (2.0 * s)
    second = np.zeros(n)
    for j in range(n):
        h = np.zeros(n)
        h[j] = s * x[j]
        second += lam[j] * x[j] ** 2 * (v(t, x + h) - 2.0 * v0 + v(t, x - h)) / (s * x[j]) ** 2 / 2.0
    return d_t + d_x + second - r * v0


def estimate_ratios(t: float, x: Array, strike: Array, r: Array, lam: Array, big_t: float) -> tuple[float, float, float]:
    """LHS/RHS of the summability estimates (4.92), (4.93), (4.94) at (t, x); each ratio must be <= 1."""
    tau = big_t - t
    sq = np.sum(x**2)
    lhs92 = np.sum((r * x * call_delta(t, x, strike, r, lam, big_t)) ** 2)
    lhs93 = np.sum((r * call_price(t, x, strike, r, lam, big_t)) ** 2)
    lhs94 = np.sum((lam * x**2 * call_gamma(t, x, strike, r, lam, big_t)) ** 2)
    return (lhs92 / (np.max(r) ** 2 * sq), lhs93 / (np.max(r) ** 2 * sq),
            lhs94 / (np.max(lam) / (2.0 * np.pi * tau) * sq))


def tail_norms_sq(v: Array, n_list: list[int]) -> Array:
    """Tail sums sum_{i>N} v_i^2 for the truncation levels N in ``n_list`` (reverse cumulative sum)."""
    rev = np.concatenate([np.cumsum((v**2)[::-1])[::-1], [0.0]])
    return np.array([rev[n] for n in n_list])


def terminal_distance(tau: float, x: Array, strike: Array, r: Array, lam: Array) -> float:
    """||V(T - tau, x) - (x - K)^+||_H, the terminal-limit distance of (4.86)."""
    v = call_price(0.0, x, strike, r, lam, tau)
    return float(np.linalg.norm(v - np.maximum(x - strike, 0.0)))


def mc_price(tau: float, x: Array, strike: Array, r: Array, lam: Array, n_paths: int, rng: np.random.Generator,
             chunk: int) -> tuple[Array, Array]:
    """Risk-neutral valuation e^{-r_i tau} E^Q[(X_T^i - K_i)^+] with exact lognormal coordinates and antithetic variates.

    ``n_paths`` counts both members of the antithetic pairs; returns the coordinatewise mean and standard error
    (computed from the pair averages).
    """
    n_pairs = n_paths // 2
    n = x.size
    s1, s2, count = np.zeros(n), np.zeros(n), 0
    drift, sd, disc = (r - 0.5 * lam) * tau, np.sqrt(lam * tau), np.exp(-r * tau)
    while count < n_pairs:
        m = min(chunk, n_pairs - count)
        z = rng.standard_normal((m, n))
        f = 0.5 * (np.maximum(x * np.exp(drift + sd * z) - strike, 0.0)
                   + np.maximum(x * np.exp(drift - sd * z) - strike, 0.0)) * disc
        s1 += f.sum(axis=0)
        s2 += (f**2).sum(axis=0)
        count += m
    mean = s1 / n_pairs
    var = (s2 - n_pairs * mean**2) / (n_pairs - 1)
    return mean, np.sqrt(var / n_pairs)


def quantlib_call(spot: float, strike: float, rate: float, vol: float, days: int) -> float:
    """NPV of a European call by ``ql.AnalyticEuropeanEngine`` (flat continuous rate, flat vol, Actual365Fixed, maturity ``days``/365)."""
    today = ql.Date(15, 1, 2024)
    ql.Settings.instance().evaluationDate = today
    dc = ql.Actual365Fixed()
    cal = ql.NullCalendar()
    spot_h = ql.QuoteHandle(ql.SimpleQuote(spot))
    rate_h = ql.YieldTermStructureHandle(ql.FlatForward(today, rate, dc, ql.Continuous))
    div_h = ql.YieldTermStructureHandle(ql.FlatForward(today, 0.0, dc, ql.Continuous))
    vol_h = ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, cal, vol, dc))
    process = ql.BlackScholesMertonProcess(spot_h, div_h, rate_h, vol_h)
    option = ql.VanillaOption(ql.PlainVanillaPayoff(ql.Option.Call, strike), ql.EuropeanExercise(today + days))
    option.setPricingEngine(ql.AnalyticEuropeanEngine(process))
    return option.NPV()
