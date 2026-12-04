"""Synthetic instances of the paper's abstract markets (no market data is used).

The paper gives no numerical values for H, Q, A, B, F, theta, e or x; the choices below are
instantiations of the paper's objects. All arrays are plain NumPy arrays; conventions:

* ``lam``  : eigenvalues lambda_j of the trace-class covariance Q = diag(lam) of the Wiener process,
             lambda_j = lam_scale / j^lam_power (Section 2, noise structure).
* ``dW_j = sqrt(lam_j) dB^j`` with independent standard Brownian motions B^j (Karhunen-Loeve expansion);
  the orthonormal basis of U0 = Q^{1/2} U is f_j = sqrt(lam_j) e_j.
* ``theta`` : Girsanov shift in U-coordinates, ``eta = theta / sqrt(lam)`` its coordinates in the ONB f_j of U0,
  so that ||theta||_{U0}^2 = sum eta_j^2 and <theta, dW>_{U0} = sum eta_j dB^j.
* ``r``     : diagonal of the bounded generator A = diag(r); ``mu`` the diagonal of the physical drift M (Section 4.1).
"""
from __future__ import annotations

import numpy as np


def diagonal_market(n: int, vol1: float = 0.2, lam_power: float = 2.0, r_low: float = 0.01,
                    r_high: float = 0.08, x_power: float = 0.0, mu_gap_power: float = 1.0) -> dict[str, np.ndarray]:
    """Truncated diagonal geometric-Brownian market of Section 4.1 with n coordinates.

    lam_i = vol1^2 / i^lam_power (trace class for lam_power > 1); r_i non-constant in [r_low, r_high]
    (bounded generator, Ae not in span{e}); mu_i = r_i + lam_i^mu_gap_power so that
    sum_i (r_i - mu_i)^2 / lam_i < infinity (Eq. 4.11) when lam_power * (2 * mu_gap_power - 1) > 1;
    x_i = i^(-x_power) > 0 (l^2 for x_power > 1/2, constant for 0); e = (1, ..., 1).
    """
    assert n >= 1 and lam_power > 1.0 and vol1 > 0.0
    i = np.arange(1, n + 1, dtype=float)
    lam = vol1**2 / i**lam_power
    r = np.full(n, 0.5 * (r_low + r_high)) if n == 1 else np.linspace(r_low, r_high, n)
    return {"lam": lam, "r": r, "mu": r + lam**mu_gap_power, "x0": i**(-x_power), "e": np.ones(n)}


def general_market(n_assets: int, n_noise: int, n_terms: int = 3, vol_target: float = 0.2,
                   lam_scale: float = 1.0, lam_power: float = 2.0, eta_scale: float = 0.5,
                   seed: int = 7) -> dict[str, np.ndarray]:
    """General linear-volatility market of Section 2: H = R^N, U = R^M,
    B(x)u = sum_k <x, b_k> Gamma_k u, F(x) = B(x) theta, A = diag(r) with non-constant r.

    Returns lam (M,), r (N,), b (K, N), Gamma (K, N, M), theta (M,), eta (M,), e (N,), x0 (N,).
    Gamma_k entries are scaled so that a coordinate of B(x) dW has volatility about ``vol_target`` at x = x0.
    """
    assert n_assets >= 2 and n_noise >= 1 and n_terms >= 1
    rng = np.random.default_rng(seed)
    j = np.arange(1, n_noise + 1, dtype=float)
    lam = lam_scale / j**lam_power
    b = rng.uniform(0.5, 1.5, size=(n_terms, n_assets)) / n_assets
    s = vol_target / np.sqrt(n_terms * lam.sum())
    gamma = rng.normal(0.0, s, size=(n_terms, n_assets, n_noise))
    eta = eta_scale / j
    return {"lam": lam, "r": np.linspace(0.01, 0.08, n_assets), "b": b, "Gamma": gamma,
            "theta": eta * np.sqrt(lam), "eta": eta, "e": np.ones(n_assets), "x0": np.ones(n_assets)}


def coefficient_sequence(n: int, kind: str = "geometric", rate: float = 0.5) -> np.ndarray:
    """Positive l^2 coefficient sequence a_i for payoffs (4.101)/(4.104): 'geometric' a_i = rate^i,
    'polynomial' a_i = i^(-rate) (l^2 for rate > 1/2)."""
    i = np.arange(1, n + 1, dtype=float)
    if kind == "geometric":
        return rate**i
    if kind == "polynomial":
        return i**(-rate)
    raise ValueError(f"unknown coefficient sequence kind: {kind}")


def strikes(x0: np.ndarray, moneyness: float = 1.0) -> np.ndarray:
    """Strikes K_i = moneyness * x0_i > 0 for coordinatewise payoffs (4.84)."""
    assert moneyness > 0
    return moneyness * np.asarray(x0, dtype=float)
