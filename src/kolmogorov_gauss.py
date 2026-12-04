"""Finite-N Gaussian representation of the diagonal geometric Brownian market (Section 4.1, (4.51)-(4.76)).

Coordinates: X^i_t = x_i exp((r_i - lam_i/2) t + <W(t), e_i>) with <W(t), e_i> = sqrt(lam_i t) z_i, z ~ N(0, I).
The flow of (4.58) is Psi^N(t, x, z)_i = x_i m_i, m_i = exp((r_i - lam_i/2) t + sqrt(lam_i t) z_i); its derivative
in x is the diagonal multiplier m_i.  (The printed (4.58) shows ``sqrt(lam_i) t z_i``; the variance of <W(t), e_i>
is lam_i t, which is also what the integration by parts (4.65) requires, so sqrt(lam_i t) z_i is used.)

Payoffs are of diagonal form G(y) = sum_i g(y_i; K_i) e_i with H-valued first and second Frechet-type directional
derivatives G'(y)(v) = g'(y) v and G''(y)(v, w) = g''(y) v w (componentwise).  'tanh': g = tanh (smooth, bounded);
'call': g(y) = (y - K_i)^+, with g' = 1{y > K_i} and g'' = 0 almost everywhere (a Dirac mass at the kink, which is
replaced by the integration by parts (4.65)).
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.stats import norm, qmc

from src.black_scholes import bs_call, bs_call_delta, bs_call_gamma


def flow_multiplier(t: float, r: np.ndarray, lam: np.ndarray, z: np.ndarray) -> np.ndarray:
    """m_i = exp((r_i - lam_i/2) t + sqrt(lam_i t) z_i), the x-derivative of the flow (4.58)."""
    return np.exp((r - 0.5 * lam) * t + np.sqrt(lam * t) * z)


def flow(t: float, x: np.ndarray, r: np.ndarray, lam: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Psi^N(t, x, z) of (4.58) for samples z of shape (m, N); returns the coordinates, shape (m, N)."""
    return x * flow_multiplier(t, r, lam, z)


def payoff(kind: str, y: np.ndarray, strike: np.ndarray) -> np.ndarray:
    """Coordinates of G(y) for the payoff ``kind`` ('tanh' or 'call')."""
    if kind == "tanh":
        return np.tanh(y)
    if kind == "call":
        return np.maximum(y - strike, 0.0)
    raise ValueError(f"unknown payoff kind: {kind}")


def payoff_first(kind: str, y: np.ndarray, strike: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Coordinates of G'(y)(v) = g'(y) v (g' = 1{y > K} a.e. for the call)."""
    if kind == "tanh":
        return (1.0 - np.tanh(y) ** 2) * v
    if kind == "call":
        return (y > strike) * v
    raise ValueError(f"unknown payoff kind: {kind}")


def payoff_second(kind: str, y: np.ndarray, strike: np.ndarray, v: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Coordinates of G''(y)(v, w) = g''(y) v w; zero almost everywhere for the call (Dirac mass at the kink)."""
    if kind == "tanh":
        th = np.tanh(y)
        return -2.0 * th * (1.0 - th**2) * v * w
    if kind == "call":
        return np.zeros_like(v * w)
    raise ValueError(f"unknown payoff kind: {kind}")


def _directions(values: np.ndarray) -> np.ndarray:
    """Directions Psi_i e_i for every i as an array of shape (m, N, N): entry [s, i, j] = Psi_i delta_ij."""
    return values[:, :, None] * np.eye(values.shape[1])[None, :, :]


def integrand_u(kind: str, t: float, x, r, lam, k, z: np.ndarray) -> np.ndarray:
    """G(Psi^N(t, x, z)), the integrand of u^N (4.59); shape (m, N)."""
    return payoff(kind, flow(t, x, r, lam, z), k)


def integrand_dt(kind: str, t: float, x, r, lam, k, z: np.ndarray) -> np.ndarray:
    """Integrand of d_t u^N in (4.63): G'(Psi) applied to the t-derivative of the flow, i.e. the drift part
    sum_i (r_i - lam_i/2) Psi_i e_i plus (1/2t) sum_i z_i sqrt(lam_i t) Psi_i e_i."""
    psi = flow(t, x, r, lam, z)
    drift = payoff_first(kind, psi, k, (r - 0.5 * lam) * psi)
    noise = payoff_first(kind, psi, k, z * np.sqrt(lam * t) * psi) / (2.0 * t)
    return drift + noise


def integrand_dx_ax(kind: str, t: float, x, r, lam, k, z: np.ndarray) -> np.ndarray:
    """Integrand (4.67) of d_x u^N(t,x)(A_N x) = int G'(Psi)(sum_i r_i x_i m_i e_i)."""
    psi = flow(t, x, r, lam, z)
    return payoff_first(kind, psi, k, r * psi)


def integrand_dxx(kind: str, t: float, x, r, lam, k, z: np.ndarray) -> np.ndarray:
    """Integrand (4.68) of ((d_xx u^N e_i) e_i) = G''(Psi)(m_i e_i, m_i e_i): array (m, N, N), entry [s, i, j]
    is the j-th coordinate of the H-valued integrand belonging to i."""
    psi = flow(t, x, r, lam, z)
    m_dir = _directions(flow_multiplier(t, r, lam, z))
    return payoff_second(kind, psi[:, None, :], k, m_dir, m_dir)


def integrand_ibp_lhs(kind: str, t: float, x, r, lam, k, z: np.ndarray) -> np.ndarray:
    """Left-hand side integrand of (4.65): z_i sqrt(lam_i t) G'(Psi)(Psi_i e_i); array (m, N, N)."""
    psi = flow(t, x, r, lam, z)
    return (z * np.sqrt(lam * t))[:, :, None] * payoff_first(kind, psi[:, None, :], k, _directions(psi))


def integrand_ibp_rhs(kind: str, t: float, x, r, lam, k, z: np.ndarray) -> np.ndarray:
    """Right-hand side integrand of (4.65): lam_i t [G''(Psi)(Psi_i e_i, Psi_i e_i) + G'(Psi)(Psi_i e_i)]."""
    psi = flow(t, x, r, lam, z)
    d = _directions(psi)
    inner = payoff_second(kind, psi[:, None, :], k, d, d) + payoff_first(kind, psi[:, None, :], k, d)
    return (lam * t)[None, :, None] * inner


def integrand_dxx_ibp(kind: str, t: float, x, r, lam, k, z: np.ndarray) -> np.ndarray:
    """Integrand of ((d_xx u^N e_i) e_i) obtained from (4.65) without G'': solving (4.65) for the G'' term gives
    x_i^-2 G'(Psi)(Psi_i e_i) (z_i / sqrt(lam_i t) - 1); array (m, N, N)."""
    psi = flow(t, x, r, lam, z)
    factor = (z / np.sqrt(lam * t) - 1.0) / x**2
    return factor[:, :, None] * payoff_first(kind, psi[:, None, :], k, _directions(psi))


def kolmogorov_rhs(dx_ax: np.ndarray, dxx: np.ndarray, x: np.ndarray, lam: np.ndarray) -> np.ndarray:
    """Right-hand side of (4.61)/(4.69): d_x u^N(A_N x) + 1/2 sum_i lam_i x_i^2 ((d_xx u^N e_i) e_i)."""
    return dx_ax + 0.5 * np.einsum("i,ij->j", lam * x**2, dxx)


def gh_expect(f: Callable[[np.ndarray], np.ndarray], dim: int, n_nodes: int, chunk: int = 100_000) -> np.ndarray:
    """Integral of the array-valued f against the standard normal law on R^dim with the full tensor Gauss-Hermite
    rule (physicists' nodes t: z = sqrt(2) t, weights / sqrt(pi) per dimension), evaluated in chunks of nodes."""
    t, w = np.polynomial.hermite.hermgauss(n_nodes)
    z1, w1 = np.sqrt(2.0) * t, w / np.sqrt(np.pi)
    total, acc = n_nodes**dim, 0.0
    for start in range(0, total, chunk):
        idx = np.unravel_index(np.arange(start, min(start + chunk, total)), (n_nodes,) * dim)
        nodes = np.stack([z1[i] for i in idx], axis=1)
        weights = np.prod(np.stack([w1[i] for i in idx], axis=1), axis=1)
        acc = acc + np.tensordot(weights, f(nodes), axes=(0, 0))
    return acc


def mc_expect(f: Callable[[np.ndarray], np.ndarray], dim: int, n: int, rng: np.random.Generator,
              chunk: int = 50_000) -> tuple[np.ndarray, np.ndarray]:
    """iid Monte Carlo mean and standard error of the array-valued f(Z), Z ~ N(0, I_dim), with antithetic pairs."""
    s1 = s2 = 0.0
    half = n // 2
    for start in range(0, half, chunk):
        z = rng.standard_normal((min(chunk, half - start), dim))
        pair = 0.5 * (f(z) + f(-z))
        s1 = s1 + pair.sum(axis=0)
        s2 = s2 + (pair**2).sum(axis=0)
    mean = s1 / half
    var = (s2 - half * mean**2) / (half - 1)
    return mean, np.sqrt(np.maximum(var, 0.0) / half)


def qmc_expect(f: Callable[[np.ndarray], np.ndarray], dim: int, log2_points: int, n_rep: int,
               seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Scrambled Sobol quasi-Monte Carlo mean and standard error over n_rep independent scrambles."""
    est = []
    for rep in range(n_rep):
        u = qmc.Sobol(d=dim, scramble=True, seed=seed + rep).random_base2(log2_points)
        est.append(f(norm.ppf(u)).mean(axis=0))
    est = np.asarray(est)
    return est.mean(axis=0), est.std(axis=0, ddof=1) / np.sqrt(n_rep)


def reference_1d(kind: str, t: float, x: np.ndarray, r: np.ndarray, lam: np.ndarray, k: np.ndarray,
                 n_gl: int = 160, half_width: float = 9.5) -> dict[str, np.ndarray]:
    """Per-coordinate one-dimensional integrals (valid because the coordinates of the diagonal market are
    independent and the payoff is coordinatewise): u_i, d_t u_i (4.63), x_i d_x u_i, x_i^2 d_xx u_i by the
    integration by parts (4.65) and, for the smooth payoff, by G''.  Gauss-Legendre on [-L, b] and [b, L], where
    b is the kink of the call, so every piece is smooth; the Gaussian weight beyond L = 9.5 is below 1e-20."""
    sig = np.sqrt(lam * t)
    shift = (r - 0.5 * lam) * t
    brk = np.clip((np.log(k / x) - shift) / sig, -half_width, half_width) if kind == "call" else np.zeros_like(x)
    xi, wi = np.polynomial.legendre.leggauss(n_gl)
    edges = [(np.full_like(x, -half_width), brk), (brk, np.full_like(x, half_width))]
    out = {name: np.zeros_like(x) for name in ("u", "dt", "x_dx", "x2_dxx_ibp", "x2_dxx_direct")}
    for lo, hi in edges:
        z = 0.5 * (hi - lo)[:, None] * xi[None, :] + 0.5 * (hi + lo)[:, None]
        w = 0.5 * (hi - lo)[:, None] * wi[None, :] * norm.pdf(z)
        psi = x[:, None] * np.exp(shift[:, None] + sig[:, None] * z)
        kk = k[:, None]
        g1_psi = payoff_first(kind, psi, kk, psi)
        out["u"] += (w * payoff(kind, psi, kk)).sum(axis=1)
        out["dt"] += (w * payoff_first(kind, psi, kk, ((r - 0.5 * lam)[:, None] + z * np.sqrt(lam / (4.0 * t))[:, None]) * psi)).sum(axis=1)
        out["x_dx"] += (w * g1_psi).sum(axis=1)
        out["x2_dxx_ibp"] += (w * g1_psi * (z / sig[:, None] - 1.0)).sum(axis=1)
        out["x2_dxx_direct"] += (w * payoff_second(kind, psi, kk, psi, psi)).sum(axis=1)
    if kind == "call":
        out["x2_dxx_direct"] = np.full_like(x, np.nan)
    return out


def call_closed_form(t: float, x: np.ndarray, r: np.ndarray, lam: np.ndarray, k: np.ndarray) -> dict[str, np.ndarray]:
    """Closed forms for the coordinatewise call from (4.86)/(4.91): u_i = e^{r_i t} V_i with V_i the Black-Scholes call
    (time to maturity t), x_i d_x u_i = x_i e^{r_i t} Phi(d1), x_i^2 d_xx u_i = x_i^2 e^{r_i t} phi(d1)/(x_i sqrt(lam_i t))."""
    vol, growth = np.sqrt(lam), np.exp(r * t)
    return {"u": growth * bs_call(x, k, r, vol, t), "x_dx": x * growth * bs_call_delta(x, k, r, vol, t),
            "x2_dxx": x**2 * growth * bs_call_gamma(x, k, r, vol, t)}


def kolmogorov_residual_integrand(kind: str, t: float, x, r, lam, k, z: np.ndarray) -> np.ndarray:
    """Sample-wise d_t integrand (4.63) minus the integrands (4.67) and 1/2 sum_i lam_i x_i^2 (4.68); its mean is
    the residual of (4.61)/(4.69) (zero in expectation, not pointwise).  Shape (m, N)."""
    dxx = integrand_dxx(kind, t, x, r, lam, k, z)
    return (integrand_dt(kind, t, x, r, lam, k, z) - integrand_dx_ax(kind, t, x, r, lam, k, z)
            - 0.5 * np.einsum("i,sij->sj", lam * x**2, dxx))
