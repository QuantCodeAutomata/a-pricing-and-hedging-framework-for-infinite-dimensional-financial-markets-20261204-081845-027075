"""Geometric Brownian motion in Hilbert space with diagonal coefficients (Section 4.1, Theorem 4.1, (4.1)-(4.24)).

Conventions (same as ``data.generate_synthetic``): the Q-Wiener process has coordinates ``dW_i = sqrt(lam_i) dB^i`` with
independent standard Brownian motions ``B^i``; the volatility operator is ``(Sigma x) u = diag(x) u``, so coordinate i of
``Sigma(X) dW`` equals ``X^i sqrt(lam_i) dB^i`` and the covariance of the noise is Q = diag(lam).  Under P
``dX^i = mu_i X^i dt + sqrt(lam_i) X^i dB^i`` (4.1) with exact solution
``X^i_t = x_i exp((mu_i - lam_i/2) t + sqrt(lam_i) B^i_t)`` (4.6)-(4.7).

Girsanov shift (4.13): ``theta_i = mu_i - r_i`` in U-coordinates (so that ``Sigma(x) theta = (M - A) x``), i.e.
``eta_i = theta_i / sqrt(lam_i)`` in the ONB of U0.  The process ``W^Q_t = W^P_t + t theta`` is a Q-Wiener process for
``dQ/dP = exp(-<eta, B^P_T> - |eta|^2 T / 2)``, and then ``dX^i = r_i X^i dt + sqrt(lam_i) X^i dB^{Q,i}`` (4.12) with
``B^Q = B^P + eta t``.  The shift is square summable iff ``sum_i (mu_i - r_i)^2 / lam_i < infinity`` (4.11).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

from src import config


def familywise_z(n_tests: int, z: float = config.MC_Z) -> float:
    """Critical |z| for the maximum of ``n_tests`` standardised statistics whose family-wise error equals
    that of a single test at ``z`` standard errors."""
    return float(norm.isf(norm.sf(z) / max(n_tests, 1)))


def simulate_gbm(rng: np.random.Generator, n_paths: int, n_steps: int, horizon: float, x0: np.ndarray,
                 drift: np.ndarray, lam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact samples of the coordinate GBMs (4.6)-(4.7) on a regular grid.

    Returns ``(x, b)`` of shape (n_paths, n_steps + 1, n): the states X_t and the standard Brownian motions B^i_t
    driving them, X^i_t = x0_i exp((drift_i - lam_i/2) t + sqrt(lam_i) B^i_t); ``drift`` is mu (P) or r (Q).
    """
    dt = horizon / n_steps
    n = x0.size
    b = np.zeros((n_paths, n_steps + 1, n))
    b[:, 1:, :] = np.cumsum(rng.standard_normal((n_paths, n_steps, n)) * np.sqrt(dt), axis=1)
    t = np.linspace(0.0, horizon, n_steps + 1)[None, :, None]
    x = x0 * np.exp((drift - 0.5 * lam) * t + np.sqrt(lam) * b)
    return x, b


def log_increment_stats(x: np.ndarray) -> tuple[int, np.ndarray, np.ndarray]:
    """Sufficient statistics (count, sum, sum of squares per coordinate) of the log-increments of paths ``x``."""
    inc = np.diff(np.log(x), axis=1).reshape(-1, x.shape[2])
    return inc.shape[0], inc.sum(axis=0), (inc**2).sum(axis=0)


def ols_gbm_fit(count: int, s1: np.ndarray, s2: np.ndarray, dt: float) -> dict[str, np.ndarray]:
    """OLS fit of d log X^i = (mu_i - lam_i/2) dt + sqrt(lam_i) dB^i from the log-increment statistics.

    The intercept is the mean increment / dt; the volatility is the root of the residual variance / dt.
    Standard errors: sd/sqrt(count * dt) for the drift and vol/sqrt(2 (count - 1)) for the volatility.
    """
    mean = s1 / count
    var = (s2 - count * mean**2) / (count - 1)
    vol = np.sqrt(var / dt)
    return {"log_drift": mean / dt, "vol": vol, "se_log_drift": vol / np.sqrt(count * dt),
            "se_vol": vol / np.sqrt(2.0 * (count - 1))}


def second_moment_terms(x0: np.ndarray, mu: np.ndarray, lam: np.ndarray, t: float) -> np.ndarray:
    """E[(X^i_t)^2] = x_i^2 exp((2 mu_i + lam_i) t) for the lognormal coordinates (4.7)."""
    return x0**2 * np.exp((2.0 * mu + lam) * t)


def tail_sums(terms: np.ndarray) -> np.ndarray:
    """``out[n] = sum_{i > n} terms_i`` for n = 0..len(terms), computed by reverse cumulative summation."""
    out = np.zeros(terms.size + 1)
    out[:-1] = np.cumsum(terms[::-1])[::-1]
    return out


def girsanov_shift(mu: np.ndarray, r: np.ndarray, lam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Shift theta_i = mu_i - r_i (U-coordinates, (4.13)) and eta_i = theta_i / sqrt(lam_i) (U0-coordinates)."""
    theta = mu - r
    return theta, theta / np.sqrt(lam)


def girsanov_log_density(b_t: np.ndarray, eta: np.ndarray, t: np.ndarray | float) -> np.ndarray:
    """log(dQ/dP) restricted to F_t: -<eta, B^P_t> - |eta|^2 t / 2, with ``b_t`` of shape (..., n)."""
    return -(b_t @ eta) - 0.5 * float(eta @ eta) * np.asarray(t)


def uniqueness_system(states: np.ndarray, mu: np.ndarray, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Stack the shift equations X^i (mu_i - r_i - theta~_i) = 0 of sampled states (rows of ``states``):
    the matrix ``diag(X^k)`` and right-hand side ``(mu - r) X^k`` of each state."""
    n = mu.size
    mats = np.concatenate([np.diag(s) for s in states], axis=0).reshape(-1, n)
    rhs = np.concatenate([(mu - r) * s for s in states])
    return mats, rhs


def solve_shift(states: np.ndarray, mu: np.ndarray, r: np.ndarray) -> tuple[np.ndarray, int, float]:
    """Least-squares solution of the stacked shift equations: (theta~, rank, residual norm); the minimum-norm
    solution is returned when the system is rank deficient."""
    mats, rhs = uniqueness_system(states, mu, r)
    sol, _, rank, _ = np.linalg.lstsq(mats, rhs, rcond=None)
    return sol, int(rank), float(np.linalg.norm(mats @ sol - rhs))


def binned_mean_z(feature: np.ndarray, y: np.ndarray, n_bins: int = 5) -> float:
    """Largest |z| of the mean of ``y`` over quantile bins of ``feature`` (conditional-mean-zero test)."""
    order = np.argsort(feature)
    z = []
    for idx in np.array_split(order, n_bins):
        m, se = y[idx].mean(), y[idx].std(ddof=1) / np.sqrt(idx.size)
        z.append(abs(m / se))
    return float(max(z))


def partial_sums(terms: np.ndarray) -> np.ndarray:
    """Partial sums s_N = sum_{i<=N} terms_i."""
    return np.cumsum(terms)


def shift_terms_flexible(a: np.ndarray, lam: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """Terms (r_i - mu_i)^2 / lam_i of (4.11) for the construction r_i = mu_i + sqrt(lam_i) a_i, computed from r."""
    r = mu + np.sqrt(lam) * a
    return (r - mu)**2 / lam


def shift_terms_counterexample(rate: float, n: int) -> np.ndarray:
    """Terms (mu_i - r)^2 / lam_i with lam_i = 1/i^2, mu_i = 1/i and constant r (4.23): (1 - r i)^2."""
    i = np.arange(1, n + 1, dtype=float)
    return (1.0 / i - rate)**2 * i**2


def counterexample_closed_form(rate: float, n: int) -> float:
    """sum_{i<=n} (1 - r i)^2 = n - r n (n+1) + r^2 n (n+1)(2n+1)/6 (closed form of the partial sums (4.24))."""
    return n - rate * n * (n + 1) + rate**2 * n * (n + 1) * (2 * n + 1) / 6.0
