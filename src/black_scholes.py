"""One-dimensional Black-Scholes call formulas with continuous rate r and volatility vol (vectorised)."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def d1_d2(spot, strike, r, vol, tau):
    """d1, d2 of Eq. (4.85)/(4.103) with vol = sqrt(lambda_i); tau = T - t > 0."""
    spot, strike, r, vol, tau = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (spot, strike, r, vol, tau)))
    sd = vol * np.sqrt(tau)
    d1 = (np.log(spot / strike) + (r + 0.5 * vol**2) * tau) / sd
    return d1, d1 - sd


def bs_call(spot, strike, r, vol, tau):
    """Call price x*Phi(d1) - K*exp(-r*tau)*Phi(d2) (Eq. 4.86); payoff (x-K)^+ for tau = 0."""
    tau = np.asarray(tau, dtype=float)
    safe = np.where(tau > 0, tau, 1.0)
    d1, d2 = d1_d2(spot, strike, r, vol, safe)
    price = spot * norm.cdf(d1) - strike * np.exp(-r * safe) * norm.cdf(d2)
    return np.where(tau > 0, price, np.maximum(np.asarray(spot, dtype=float) - strike, 0.0))


def bs_call_delta(spot, strike, r, vol, tau):
    """dV/dx = Phi(d1) (Eq. 4.91)."""
    d1, _ = d1_d2(spot, strike, r, vol, tau)
    return norm.cdf(d1)


def bs_call_gamma(spot, strike, r, vol, tau):
    """d2V/dx2 = phi(d1) / (x * vol * sqrt(tau)) (Eq. 4.91)."""
    d1, _ = d1_d2(spot, strike, r, vol, tau)
    return norm.pdf(d1) / (np.asarray(spot, dtype=float) * vol * np.sqrt(tau))


def bs_call_theta(spot, strike, r, vol, tau):
    """dV/dt (calendar time, tau = T - t) of the call price, from the Black-Scholes PDE (4.95)."""
    v = bs_call(spot, strike, r, vol, tau)
    return r * v - r * spot * bs_call_delta(spot, strike, r, vol, tau) \
        - 0.5 * vol**2 * spot**2 * bs_call_gamma(spot, strike, r, vol, tau)
