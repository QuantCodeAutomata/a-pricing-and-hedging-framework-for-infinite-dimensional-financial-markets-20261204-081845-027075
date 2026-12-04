"""Completeness of the truncated diagonal GBM market (Section 3.2, Section 4.1).

Under Q the coordinates are X^i_t = x_i exp((r_i - lam_i/2) t + sqrt(lam_i) B^i_t) with independent Brownian motions B^i,
A = diag(r), B(x) f_j = sqrt(lam_j) x_j e_j on the ONB f_j = sqrt(lam_j) e_j of U0, and dW^Q = sum_j f_j dB^j.

Diagonal claims xi = sum_i g_i(X^i_T) e_i. The martingale M_t = E^Q[S(-T) xi | F_t] has coordinates
M^i_t = e^{-r_i t} V_i(t, X^i_t), V_i(t, x) = e^{-r_i (T-t)} E[g_i(X^i_T) | X^i_t = x] (Black-Scholes price for calls), so that
dM^i = e^{-r_i t} D_xV_i sqrt(lam_i) X^i dB^i, i.e. Z(s) f_j = z_j(s) e_j with z_j = e^{-r_j s} D_xV_j(s, X^j_s) sqrt(lam_j) X^j_s,
and the operator equation phi(s) B(X_s) = S(s) Z_s (3.10) is solved by the diagonal phi_i = D_xV_i(s, X^i_s).

Claim kinds: 'call' g(x) = a (x - K)^+; 'linear' g(x) = a x - b.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

from src.black_scholes import bs_call, bs_call_delta, d1_d2


def terminal_price(kind: str, t: float | np.ndarray, x: np.ndarray, r: np.ndarray, lam: np.ndarray, a: np.ndarray,
                   strike: np.ndarray, offset: np.ndarray, horizon: float) -> np.ndarray:
    """V_i(t, x_i) = e^{-r_i (T-t)} E[g_i(X^i_T) | X^i_t = x_i] for every coordinate (vectorised over x)."""
    tau = horizon - t
    if kind == "call":
        return a * bs_call(x, strike, r, np.sqrt(lam), tau)
    return a * x - offset * np.exp(-r * tau)


def terminal_delta(kind: str, t: float | np.ndarray, x: np.ndarray, r: np.ndarray, lam: np.ndarray, a: np.ndarray,
                   strike: np.ndarray, horizon: float) -> np.ndarray:
    """D_xV_i(t, x_i): Black-Scholes delta (times a) for calls, the constant a for linear claims."""
    if kind == "call":
        return a * bs_call_delta(x, strike, r, np.sqrt(lam), horizon - t)
    return a * np.ones_like(x)


def payoff(kind: str, x: np.ndarray, a: np.ndarray, strike: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """g_i(x_i)."""
    return a * np.maximum(x - strike, 0.0) if kind == "call" else a * x - offset


def terminal_moments(kind: str, x0: np.ndarray, r: np.ndarray, lam: np.ndarray, a: np.ndarray, strike: np.ndarray,
                     offset: np.ndarray, horizon: float) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form E[g_i(X^i_T)] and Var[g_i(X^i_T)] under Q (lognormal moments)."""
    sd = np.sqrt(lam * horizon)
    if kind == "linear":
        mean = a * x0 * np.exp(r * horizon) - offset
        return mean, a**2 * x0**2 * np.exp(2 * r * horizon) * np.expm1(lam * horizon)
    d1, d2 = d1_d2(x0, strike, r, np.sqrt(lam), horizon)
    first = x0 * np.exp(r * horizon) * norm.cdf(d1)
    mean_call = first - strike * norm.cdf(d2)
    second = (x0**2 * np.exp((2 * r + lam) * horizon) * norm.cdf(d2 + 2 * sd) - 2 * strike * first + strike**2 * norm.cdf(d2))
    return a * mean_call, a**2 * (second - mean_call**2)


def martingale_integrand(kind: str, s: float | np.ndarray, x: np.ndarray, r: np.ndarray, lam: np.ndarray, a: np.ndarray,
                         strike: np.ndarray, horizon: float) -> np.ndarray:
    """Diagonal of Z(s): z_i = e^{-r_i s} D_xV_i(s, X^i_s) sqrt(lam_i) X^i_s (coefficient of dB^i in dM^i, (3.9))."""
    return np.exp(-r * s) * terminal_delta(kind, s, x, r, lam, a, strike, horizon) * np.sqrt(lam) * x


def risky_matrix(x: np.ndarray, lam: np.ndarray, n_noise: int) -> np.ndarray:
    """R = B(x)|_{U0^n} as an N x n matrix in the ONB f_j: column j is B(x) f_j = sqrt(lam_j) x_j e_j (zero if the market has
    no asset j, i.e. more noise sources than assets)."""
    n_assets = x.size
    r_mat = np.zeros((n_assets, n_noise))
    idx = np.arange(min(n_assets, n_noise))
    r_mat[idx, idx] = np.sqrt(lam[idx]) * x[idx]
    return r_mat


def replication_operator(z_cols: np.ndarray, r_mat: np.ndarray) -> np.ndarray:
    """T = Z (R^* R)^{-1} R^* (3.27) for Z restricted to U0^n (N x n) and injective R (N x n)."""
    return z_cols @ np.linalg.solve(r_mat.T @ r_mat, r_mat.T)


def position_operator(s: float, r: np.ndarray, t_op: np.ndarray) -> np.ndarray:
    """phi(s) = S(s) T(s), the minimal-norm solution of phi(s) B(X_s)|_{U0^n} = S(s) Z_s (3.10)."""
    return np.exp(r * s)[:, None] * t_op


def sample_terminal(rng: np.random.Generator, n_paths: int, x0: np.ndarray, r: np.ndarray, lam: np.ndarray,
                    horizon: float) -> np.ndarray:
    """Exact samples of X_T under Q, shape (n_paths, N)."""
    z = rng.standard_normal((n_paths, x0.size))
    return x0 * np.exp((r - 0.5 * lam) * horizon + np.sqrt(lam * horizon) * z)


def truncated_claim(xi: np.ndarray, mean: np.ndarray, n_noise: int) -> np.ndarray:
    """xi^n = E^Q[xi | F^n_T]: coordinates driven by the first n Brownian motions are unchanged, the others are
    independent of F^n_T and are replaced by their expectation (3.35)."""
    out = xi.copy()
    out[:, n_noise:] = mean[n_noise:]
    return out


def tail_error_closed_form(variance: np.ndarray, n_noise: int) -> float:
    """E||xi^n - xi||^2_H = sum_{i>n} Var(xi^i) (independent coordinates)."""
    return float(variance[n_noise:].sum())


def hedge_errors(rng: np.random.Generator, n_paths: int, n_steps: int, x0: np.ndarray, r: np.ndarray, lam: np.ndarray,
                 kind: str, a: np.ndarray, strike: np.ndarray, offset: np.ndarray, horizon: float,
                 scheme: str) -> np.ndarray:
    """Terminal replication errors V_T^i - g_i(X^i_T) of the hedge phi_i = D_xV_i(t_k, X^i_{t_k}) rebalanced at n_steps dates,
    shape (n_paths, n_coord) with n_coord = x0.size, on exact paths of X.

    scheme 'mild': V+ = S(dt)(V + phi B(X) dW^Q), the left-point discretisation of the mild self-financing equation (3.16);
    scheme 'bank': V+ = V + phi dX + theta d beta with the bank account e^{r_i t} of market i, theta = (V - phi X)/beta, i.e. the
    self-financing condition (3.14) coordinatewise.
    """
    dt = horizon / n_steps
    db = rng.standard_normal((n_paths, n_steps, x0.size)) * np.sqrt(dt)
    x = np.tile(x0, (n_paths, 1))
    v = np.tile(terminal_price(kind, 0.0, x0, r, lam, a, strike, offset, horizon), (n_paths, 1))
    sq = np.sqrt(lam)
    for k in range(n_steps):
        t = k * dt
        phi = terminal_delta(kind, t, x, r, lam, a, strike, horizon)
        x_new = x * np.exp((r - 0.5 * lam) * dt + sq * db[:, k, :])
        if scheme == "mild":
            v = np.exp(r * dt) * (v + phi * sq * x * db[:, k, :])
        else:
            v = v + phi * (x_new - x) + (v - phi * x) * np.expm1(r * dt)
        x = x_new
    return v - payoff(kind, x, a, strike, offset)


def operator_norm(m: np.ndarray) -> float:
    """Norm in L(H) of a matrix."""
    return float(np.linalg.norm(m, 2))


def shift_equation(r_mat: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, float, int]:
    """Solve B(x) theta = F(x) on U0^n by the pseudo-inverse: returns the minimal-norm solution (coordinates eta in the ONB f_j),
    the relative residual ||R eta - F||/||F|| and the dimension of ker R (non-uniqueness of the shift)."""
    eta = np.linalg.pinv(r_mat) @ f
    sv = np.linalg.svd(r_mat, compute_uv=False)
    rank = int(np.sum(sv > 1e-12 * max(sv.max(), 1e-300)))
    return eta, float(np.linalg.norm(r_mat @ eta - f) / np.linalg.norm(f)), r_mat.shape[1] - rank


def payoff_derivative(kind: str, x: np.ndarray, a: np.ndarray, strike: np.ndarray) -> np.ndarray:
    """g_i'(x_i) (a.e. for calls)."""
    return a * (x > strike) if kind == "call" else a * np.ones_like(x)
