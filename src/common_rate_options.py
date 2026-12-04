"""Real-valued diagonal call options under a common interest rate (paper Section 4.2, Example 2, (4.97)-(4.103)).

The claim is g(x) = sum_i a_i (x_i - K_i)^+ (4.101); its price is V(t, x) = sum_i a_i L_i(t, x_i) with the Black-Scholes legs
L_i = x Phi(d1) - K e^{-r tau} Phi(d2), vol_i = sqrt(lam_i), tau = T - t (4.102)-(4.103). Coordinate arrays have the
coordinate index on the last axis; ``r`` is a scalar (common rate).
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr

from src.black_scholes import bs_call, bs_call_delta, bs_call_gamma, d1_d2
from src.hilbert_calls import call_theta_closed_form

Array = np.ndarray


def condition_partial_sums(r: float, mu: Array, lam: Array) -> Array:
    """Partial sums of sum_i (r - mu_i)^2 / lam_i, the condition (4.20)."""
    return np.cumsum((r - mu) ** 2 / lam)


def legs(t: float, x: Array, strike: Array, r: float, lam: Array, big_t: float) -> Array:
    """Call legs L_i(t, x_i) of (4.103)."""
    return bs_call(x, strike, r, np.sqrt(lam), big_t - t)


def value(t: float, x: Array, a: Array, strike: Array, r: float, lam: Array, big_t: float) -> Array:
    """Price V(t, x) = sum_i a_i L_i of (4.102); sums over the last axis."""
    return np.sum(a * legs(t, x, strike, r, lam, big_t), axis=-1)


def delta(t: float, x: Array, a: Array, strike: Array, r: float, lam: Array, big_t: float) -> Array:
    """Coordinates a_i Phi(d_{1,i}) of D_x V(t, x) (Prop. 2.9 pattern)."""
    return a * bs_call_delta(x, strike, r, np.sqrt(lam), big_t - t)


def pde_residual_analytic(t: float, x: Array, a: Array, strike: Array, r: float, lam: Array, big_t: float) -> Array:
    """Terms a_i [d_t L_i + r x_i d_x L_i + (lam_i/2) x_i^2 d_xx L_i - r L_i] of the residual of (4.100).

    d_t L_i is differentiated directly from (4.103); every term vanishes because each leg solves the 1-D Black-Scholes equation.
    """
    vol = np.sqrt(lam)
    tau = big_t - t
    leg = bs_call(x, strike, r, vol, tau)
    d_t = call_theta_closed_form(t, x, strike, r, lam, big_t)
    return a * (d_t + r * x * bs_call_delta(x, strike, r, vol, tau)
                + 0.5 * lam * x**2 * bs_call_gamma(x, strike, r, vol, tau) - r * leg)


def pde_residual_fd(t: float, x: Array, a: Array, strike: Array, r: float, lam: Array, big_t: float, step_sd: float,
                    step_t: float) -> float:
    """Finite-difference residual of (4.100) for the assembled scalar function V(t, x) of x in R^n.

    d_t V + r D_xV[x] + (1/2) sum_i lam_i D_xxV(e_i, e_i) x_i^2 - rV; D_xV[x] along the direction x, D_xxV(e_i, e_i) along e_i,
    steps in units of the width x_i sqrt(lam_i tau) of the smooth region of the i-th leg.
    """
    val = lambda tt, xx: value(tt, xx, a, strike, r, lam, big_t)
    v0 = val(t, x)
    sd = np.sqrt(lam * (big_t - t))
    d_t = (val(t + step_t, x) - val(t - step_t, x)) / (2.0 * step_t)
    s = step_sd * np.min(sd)
    d_x = (val(t, x * (1.0 + s)) - val(t, x * (1.0 - s))) / (2.0 * s)
    second = 0.0
    for i in range(x.size):
        h = step_sd * x[i] * sd[i]
        up, dn = x.copy(), x.copy()
        up[i] += h
        dn[i] -= h
        second += 0.5 * lam[i] * x[i] ** 2 * (val(t, up) - 2.0 * v0 + val(t, dn)) / h**2
    return float(d_t + r * d_x + second - r * v0)


def truncated_residuals(t: float, x: Array, a: Array, strike: Array, r: float, lam: Array, big_t: float,
                        n_list: list[int]) -> tuple[Array, Array, Array]:
    """Residuals of the truncated equation (2.142) and of the limit form (2.143), for each N in ``n_list``.

    Returns (res_2142, res_2143, tail_expression): res_2142[N] is the residual of (2.142) for V^N(t, x) = V(t, P_N x);
    res_2143[N] is d_t V + [r sum_{i<=N} x_i d_i V^N + (1/2) sum_{i<=N} lam_i x_i^2 d_ii V^N] - rV with the full price V;
    tail_expression[N] = sum_{i>N} a_i (d_t L_i - r L_i), which equals res_2143[N] because V^N solves (2.142).
    """
    vol = np.sqrt(lam)
    tau = big_t - t
    leg = bs_call(x, strike, r, vol, tau)
    d_t = call_theta_closed_form(t, x, strike, r, lam, big_t)
    spatial = a * (r * x * bs_call_delta(x, strike, r, vol, tau) + 0.5 * lam * x**2 * bs_call_gamma(x, strike, r, vol, tau))
    cum = lambda arr: np.concatenate([[0.0], np.cumsum(arr)])
    c_t, c_s, c_l = cum(a * d_t), cum(spatial), cum(a * leg)
    idx = np.asarray(n_list)
    res_2142 = c_t[idx] + c_s[idx] - r * c_l[idx]
    res_2143 = c_t[-1] + c_s[idx] - r * c_l[-1]
    tail = (c_t[-1] - c_t[idx]) - r * (c_l[-1] - c_l[idx])
    return res_2142, res_2143, tail


def mc_value(tau: float, x: Array, a: Array, strike: Array, r: float, lam: Array, n_paths: int,
             rng: np.random.Generator, chunk: int) -> tuple[float, float]:
    """Brute-force e^{-r tau} E^Q[g(X_T)] (4.98) with exact lognormal coordinates and antithetic variates.

    ``n_paths`` counts both members of each antithetic pair; returns the mean and its standard error.
    """
    n_pairs = n_paths // 2
    drift, sd, disc = (r - 0.5 * lam) * tau, np.sqrt(lam * tau), np.exp(-r * tau)
    s1 = s2 = 0.0
    done = 0
    while done < n_pairs:
        m = min(chunk, n_pairs - done)
        z = rng.standard_normal((m, x.size))
        pay = lambda zz: np.sum(a * np.maximum(x * np.exp(drift + sd * zz) - strike, 0.0), axis=1)
        f = 0.5 * (pay(z) + pay(-z)) * disc
        s1 += f.sum()
        s2 += (f**2).sum()
        done += m
    mean = s1 / n_pairs
    return mean, float(np.sqrt((s2 - n_pairs * mean**2) / (n_pairs - 1) / n_pairs))


def _fast_legs(tau: float, x: Array, strike: Array, r: float, vol: Array) -> tuple[Array, Array]:
    """Legs and deltas for tau > 0 sharing one evaluation of d1, d2."""
    d1, d2 = d1_d2(x, strike, r, vol, tau)
    p1 = ndtr(d1)
    return x * p1 - strike * np.exp(-r * tau) * ndtr(d2), p1


def simulate_hedge(x0: Array, a: Array, strike: Array, r: float, lam: Array, big_t: float, n_steps: int, n_paths: int,
                   rng: np.random.Generator, chunk: int, n_trunc: list[int], mart_steps: list[int]) -> dict[str, Array]:
    """Discrete delta hedge of g under exact Q-dynamics (4.97), rebalanced at n_steps equidistant dates.

    Portfolio recursion Pi_{k+1} = Pi_k + <phi_k, X_{k+1} - X_k> + theta_k (beta_{k+1} - beta_k), Pi_0 = V(0, x), with
    phi_k = D_xV(t_k, X_k) and theta_k = (V - <phi, X>)(t_k, X_k) / e^{r t_k} (Prop. 2.9), beta_t = e^{rt}. The recursion is
    linear in the legs, so the hedge of the claim that keeps only the first N coordinates is obtained from partial sums over
    the coordinate axis; N = n_trunc. Only aggregates over the paths are returned:

    pnl_mean, pnl_se, pnl_std : terminal P&L Pi_T - g(X_T) of the N-truncated hedge of the full claim (arrays over n_trunc);
    defect_rms : root mean square over paths and steps of the self-financing defect (2.139), full hedge;
    mart_mean, mart_se : mean and standard error of e^{-r t} V(t, X_t) at the steps ``mart_steps``.
    """
    n_c = x0.size
    dt = big_t / n_steps
    vol, drift, sd = np.sqrt(lam), (r - 0.5 * lam) * dt, np.sqrt(lam * dt)
    trunc_idx = np.asarray(n_trunc) - 1
    acc = {k: np.zeros(len(n_trunc)) for k in ("s1", "s2")}
    mart = {k: np.zeros(len(mart_steps)) for k in ("s1", "s2")}
    defect_sq, done = 0.0, 0
    v0 = float(value(0.0, x0, a, strike, r, lam, big_t))
    v0_cum = np.cumsum(a * legs(0.0, x0, strike, r, lam, big_t))[trunc_idx]
    while done < n_paths:
        m = min(chunk, n_paths - done)
        x = np.tile(x0, (m, 1))
        gain = np.zeros((m, n_c))
        leg, p1 = _fast_legs(big_t, x, strike, r, vol)
        for k in range(n_steps):
            t_k = k * dt
            x_new = x * np.exp(drift + sd * rng.standard_normal((m, n_c)))
            beta_gain = np.exp(r * (t_k + dt)) - np.exp(r * t_k)
            gain_k = a * (p1 * (x_new - x) + (leg - p1 * x) * np.exp(-r * t_k) * beta_gain)
            if k + 1 < n_steps:
                leg_new, p1_new = _fast_legs(big_t - t_k - dt, x_new, strike, r, vol)
            else:
                leg_new, p1_new = np.maximum(x_new - strike, 0.0), None
            defect_sq += float(np.sum((np.sum(a * (leg_new - leg) - gain_k, axis=1)) ** 2))
            gain += gain_k
            x, leg, p1 = x_new, leg_new, p1_new
            if (k + 1) in mart_steps:
                j = mart_steps.index(k + 1)
                disc_v = np.exp(-r * (t_k + dt)) * np.sum(a * leg_new, axis=1)
                mart["s1"][j] += disc_v.sum()
                mart["s2"][j] += (disc_v**2).sum()
        payoff = np.sum(a * np.maximum(x - strike, 0.0), axis=1)
        pnl = v0_cum + np.cumsum(gain, axis=1)[:, trunc_idx] - payoff[:, None]
        acc["s1"] += pnl.sum(axis=0)
        acc["s2"] += (pnl**2).sum(axis=0)
        done += m
    mean = acc["s1"] / n_paths
    std = np.sqrt((acc["s2"] - n_paths * mean**2) / (n_paths - 1))
    m_mean = mart["s1"] / n_paths
    m_se = np.sqrt((mart["s2"] - n_paths * m_mean**2) / (n_paths - 1) / n_paths)
    return {"pnl_mean": mean, "pnl_std": std, "pnl_se": std / np.sqrt(n_paths), "defect_rms": np.sqrt(defect_sq / (n_paths * n_steps)),
            "mart_mean": m_mean, "mart_se": m_se, "v0": np.array(v0)}
