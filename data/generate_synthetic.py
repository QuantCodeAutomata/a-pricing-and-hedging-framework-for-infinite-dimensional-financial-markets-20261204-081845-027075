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


def decaying_market(n_assets: int, n_noise: int, n_terms: int = 3, vol_target: float = 0.2,
                    lam_power: float = 2.0, x_decay: float = 1.0, gamma_decay: float = 1.0,
                    eta_scale: float = 0.5, seed: int = 7, n_max: int = 64) -> dict[str, np.ndarray]:
    """Nested family of linear-volatility markets (same conventions as ``general_market``) for truncation studies.

    Coefficients are drawn once for ``n_max`` coordinates and sliced, so the market with (N, M) is the
    truncation of the market with (N', M') for N <= N', M <= M'. Entries decay in the asset index
    (b_k ~ i^-x_decay, Gamma_k rows ~ i^-gamma_decay, x0_i = i^-x_decay in l^2), lam_j = 1/j^lam_power.
    """
    assert 2 <= n_assets <= n_max and 1 <= n_noise <= n_max
    rng = np.random.default_rng(seed)
    i = np.arange(1, n_max + 1, dtype=float)
    b_full = rng.uniform(0.5, 1.5, size=(n_terms, n_max)) / i**x_decay
    g_full = rng.normal(size=(n_terms, n_max, n_max)) / i[None, :, None]**gamma_decay
    lam_full = 1.0 / i**lam_power
    c0 = b_full @ (i**(-x_decay))
    g_full *= vol_target / np.sqrt(np.sum(c0**2) * lam_full.sum())
    j = i[:n_noise]
    eta = eta_scale / j
    lam = lam_full[:n_noise]
    return {"lam": lam, "r": 0.01 + 0.07 * (i[:n_assets] - 1.0) / (n_max - 1.0), "b": b_full[:, :n_assets],
            "Gamma": g_full[:, :n_assets, :n_noise], "theta": eta * np.sqrt(lam), "eta": eta,
            "e": np.ones(n_assets), "x0": i[:n_assets]**(-x_decay)}


def commutative_market(n_assets: int, n_noise: int, vol_target: float = 0.2, lam_power: float = 2.0,
                       eta_scale: float = 0.5, seed: int = 7) -> dict[str, np.ndarray]:
    """Linear-volatility market B(x)u = x * (C u) (K = N terms, b_k = e_k, Gamma_k = e_k (row k of C)),
    with a dense factor matrix C, so B is non-diagonal in the noise but B(B(x)u)v is symmetric in (u, v).
    Same keys and conventions as ``general_market``; a coordinate of B(x0) dW has volatility about ``vol_target``.
    """
    assert n_assets >= 2 and n_noise >= 1
    rng = np.random.default_rng(seed)
    j = np.arange(1, n_noise + 1, dtype=float)
    lam = 1.0 / j**lam_power
    c = rng.normal(0.0, vol_target / np.sqrt(lam.sum()), size=(n_assets, n_noise))
    gamma = np.zeros((n_assets, n_assets, n_noise))
    gamma[np.arange(n_assets), np.arange(n_assets), :] = c
    eta = eta_scale / j
    return {"lam": lam, "r": np.linspace(0.01, 0.08, n_assets), "b": np.eye(n_assets), "Gamma": gamma,
            "theta": eta * np.sqrt(lam), "eta": eta, "e": np.ones(n_assets), "x0": np.ones(n_assets)}


def cross_payoff_parameters(n: int, seed: int = 11, gain: float = 2.0) -> dict[str, np.ndarray]:
    """Parameters of the smooth bounded Lipschitz H-valued payoff of Section 2.2 with cross-coordinate dependence,
    G_a(x) = d_a tanh(<c, x> - k) + w_a tanh(h_a x_a - k0_a), a = 1..n, centred at x = 1 (at the money).

    <c, 1> = gain, so that D_x G is a genuine full matrix; returns c, d, w, h (n,), k, k0 (scalars / n,).
    """
    assert n >= 2
    rng = np.random.default_rng(seed)
    c = rng.uniform(0.5, 1.5, size=n)
    c *= gain / c.sum()
    d = rng.uniform(0.5, 1.5, size=n)
    w = rng.uniform(0.3, 0.7, size=n)
    h = rng.uniform(1.0, 2.0, size=n)
    return {"c": c, "d": d, "w": w, "h": h, "k": np.array(c.sum()), "k0": h.copy()}


def diagonal_payoff_parameters(n: int, moneyness: float = 1.0, gain: float = 4.0) -> dict[str, np.ndarray]:
    """Coordinatewise payoffs G(x) = sum_i g_i(x_i) e_i of Section 4: even coordinates are calls (x_i - K_i)^+
    (Eq. 4.84), odd coordinates are smooth bounded Lipschitz g_i(x) = a_i tanh(gain (x - K_i)).

    Returns is_call (n,) bool, strike K_i = moneyness (n,), amp a_i (n,) and gain (n,).
    """
    assert n >= 1
    i = np.arange(n)
    return {"is_call": i % 2 == 0, "strike": np.full(n, float(moneyness)), "amp": 1.0 / (1.0 + 0.25 * i),
            "gain": np.full(n, float(gain))}


def claim_functionals(n_assets: int) -> np.ndarray:
    """Linear functionals a_c (2, N) of the smooth payoff G(x) = sum_c w_c softplus(<a_c, x> - K_c): the equally
    weighted basket and an alternating-sign spread, both normalised by N."""
    sign = np.where(np.arange(n_assets) % 2 == 0, 1.0, -1.0)
    return np.stack([np.ones(n_assets), sign]) / n_assets


def quadratic_claim(n_assets: int, seed: int = 11) -> tuple[np.ndarray, np.ndarray, float]:
    """Quadratic payoff G(x) = x^T P x / 2 + q.x + c with symmetric positive-definite P (exactly priceable test claim)."""
    rng = np.random.default_rng(seed)
    g = rng.normal(size=(n_assets, n_assets)) / np.sqrt(n_assets)
    return g @ g.T + 0.5 * np.eye(n_assets), rng.normal(0.0, 0.2, n_assets), 0.1


def periodic_fields(n_modes: int, decay: float = 4.0, n_states: int = 4, seed: int = 21) -> dict[str, np.ndarray]:
    """Smooth real fields on the circle [0, 2*pi), stored as complex Fourier coefficients of modes k = 0..n_modes.

    The coefficient of mode k is ``(1+k)^(-decay)`` times a random phase (mode 0 is real); the coefficients of
    the modes -k are the complex conjugates (real-valued fields).  Fields have unit L2 norm.  Returns ``x``
    (n_states, n_modes+1) initial states in D(A^2) for ``decay > 2.5``, a rough state ``x_rough`` in L2 with
    coefficients ``(1+k)^(-1)`` (not in D(A)), and the fixed vectors ``b`` (volatility functional), ``c``
    (payoff functional) and ``d`` (payoff direction), plus directions ``h``, ``k`` for derivative checks.
    """
    rng = np.random.default_rng(seed)
    k = np.arange(n_modes + 1)

    def field(power: float) -> np.ndarray:
        coef = (1.0 + k) ** (-power) * np.exp(2j * np.pi * rng.random(n_modes + 1))
        coef[0] = coef[0].real
        weights = np.where(k == 0, 1.0, 2.0)
        return coef / np.sqrt(np.sum(weights * np.abs(coef) ** 2))

    out = {"x": np.stack([field(decay) for _ in range(n_states)]), "x_rough": field(1.0)}
    for name in ("b", "c", "d", "h", "k"):
        out[name] = field(decay)
    return out


def common_rate_market(n: int, rate: float = 0.05, lam_c: float = 0.04) -> dict[str, np.ndarray]:
    """Diagonal market of Example 2 (4.97) with one common rate r for all coordinates (Section 4.2).

    lam_i = lam_c / i^2, mu_i = r + 1 / i^2 (Eq. 4.21), x_i = 1 (constant spot of every coordinate); returns lam, mu, x0 and the scalar ``r``.
    """
    base = diagonal_market(n, vol1=float(np.sqrt(lam_c)), lam_power=2.0, x_power=0.0)
    i = np.arange(1, n + 1, dtype=float)
    return {"lam": base["lam"], "mu": rate + 1.0 / i**2, "x0": base["x0"], "r": np.array(rate)}
