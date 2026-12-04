"""Arithmetic basket call on Hilbert-valued assets: finite-N prices (4.105), conditional
one-dimensional Black-Scholes representation (4.107)-(4.109) and sampling of A_infinity (4.110).

Conventions: a_i > 0 coefficients, x_i > 0 initial coordinates, lam_i = c / i^2, common rate r,
tau = T - t, Z_i iid N(0,1) and M_i = exp((r - lam_i/2) tau + sqrt(lam_i tau) Z_i) so that
E[M_i] = exp(r tau).  The payoff is (sum_i a_i x_i M_i - K)^+ and prices are discounted by exp(-r tau).
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import QuantLib as ql
from scipy import integrate
from scipy.stats import gaussian_kde, norm, qmc


def lognormal_factors(lam: np.ndarray, r: float, tau: float, z: np.ndarray) -> np.ndarray:
    """M_i = exp((r - lam_i/2) tau + sqrt(lam_i tau) z_i) for samples z of shape (n, len(lam))."""
    return np.exp((r - 0.5 * lam) * tau + np.sqrt(lam * tau) * z)


def basket_discounted_payoff(z: np.ndarray, a: np.ndarray, x: np.ndarray, lam: np.ndarray, r: float,
                             tau: float, strike: float) -> np.ndarray:
    """exp(-r tau) (sum_{i<=N} a_i x_i M_i - K)^+ per sample, integrand of (4.105); z has N columns."""
    total = lognormal_factors(lam, r, tau, z) @ (a * x)
    return np.exp(-r * tau) * np.maximum(total - strike, 0.0)


def _d1_d2(a: np.ndarray, s1: float, strike: float, r: float, lam1: float, tau: float):
    """d_1(a), d_2(a) of (4.109) for a < K (callers mask the branch a >= K)."""
    gap = np.where(a < strike, strike - a, 1.0)
    sd = np.sqrt(lam1 * tau)
    d1 = (np.log(s1 / gap) + (r + 0.5 * lam1) * tau) / sd
    return d1, d1 - sd


def conditional_gamma(a: np.ndarray, s1: float, strike: float, r: float, lam1: float, tau: float) -> np.ndarray:
    """Gamma(a) of (4.108) with s1 = a_1 x_1: Black-Scholes forward call s1 e^{r tau} Phi(d1) - (K-a) Phi(d2)
    for a < K and s1 e^{r tau} + a - K for a >= K."""
    a = np.asarray(a, dtype=float)
    d1, d2 = _d1_d2(a, s1, strike, r, lam1, tau)
    below = s1 * np.exp(r * tau) * norm.cdf(d1) - (strike - a) * norm.cdf(d2)
    return np.where(a < strike, below, s1 * np.exp(r * tau) + a - strike)


def conditional_gamma_slope(a: np.ndarray, s1: float, strike: float, r: float, lam1: float, tau: float) -> np.ndarray:
    """Gamma'(a) = Phi(d_2(a)) for a < K (the risk-neutral probability that the first asset finishes above the
    conditional strike K - a) and 1 for a >= K; it lies in [0, 1]."""
    a = np.asarray(a, dtype=float)
    _, d2 = _d1_d2(a, s1, strike, r, lam1, tau)
    return np.where(a < strike, norm.cdf(d2), 1.0)


def conditional_gamma_second(a: np.ndarray, s1: float, strike: float, r: float, lam1: float, tau: float) -> np.ndarray:
    """Gamma''(a) = phi(d_2(a)) / ((K - a) sqrt(lam_1 tau)) for a < K (density of the first factor at K - a)."""
    a = np.asarray(a, dtype=float)
    _, d2 = _d1_d2(a, s1, strike, r, lam1, tau)
    gap = np.where(a < strike, strike - a, 1.0)
    return np.where(a < strike, norm.pdf(d2) / (gap * np.sqrt(lam1 * tau)), 0.0)


def basket_discounted_conditional(z_tail: np.ndarray, a: np.ndarray, x: np.ndarray, lam: np.ndarray, r: float,
                                  tau: float, strike: float) -> np.ndarray:
    """exp(-r tau) Gamma(A_N) per sample (4.107); z_tail has N-1 columns for the coordinates i = 2..N."""
    a_n = lognormal_factors(lam[1:], r, tau, z_tail) @ (a[1:] * x[1:])
    return np.exp(-r * tau) * conditional_gamma(a_n, a[0] * x[0], strike, r, lam[0], tau)


def gauss_hermite_standard_normal(n_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Nodes and weights of Gauss-Hermite quadrature for the standard normal law (z = sqrt(2) t, weights / sqrt(pi))."""
    t, w = np.polynomial.hermite.hermgauss(n_nodes)
    return np.sqrt(2.0) * t, w / np.sqrt(np.pi)


def tensor_gauss_hermite(f: Callable[[np.ndarray], np.ndarray], dim: int, n_nodes: int, chunk: int = 200_000) -> float:
    """Integral of f against the standard normal law on R^dim by the full tensor rule, evaluated in chunks of nodes."""
    z, w = gauss_hermite_standard_normal(n_nodes)
    total = n_nodes**dim
    acc = 0.0
    for start in range(0, total, chunk):
        idx = np.unravel_index(np.arange(start, min(start + chunk, total)), (n_nodes,) * dim)
        nodes = np.stack([z[i] for i in idx], axis=1)
        weights = np.prod(np.stack([w[i] for i in idx], axis=1), axis=1)
        acc += float(weights @ f(nodes))
    return acc


def monte_carlo(f: Callable[[np.ndarray], np.ndarray], dim: int, n: int, rng: np.random.Generator,
                chunk: int = 100_000) -> tuple[float, float, float]:
    """Plain Monte Carlo mean, standard error and sample variance of f(Z), Z ~ N(0, I_dim), in chunks."""
    s1 = s2 = 0.0
    for start in range(0, n, chunk):
        v = f(rng.standard_normal((min(chunk, n - start), dim)))
        s1 += float(v.sum())
        s2 += float(v @ v)
    mean = s1 / n
    var = (s2 - n * mean**2) / (n - 1)
    return mean, float(np.sqrt(var / n)), var


def sobol_qmc(f: Callable[[np.ndarray], np.ndarray], dim: int, log2_points: int, n_rep: int,
              seed: int) -> tuple[float, float]:
    """Randomised (scrambled) Sobol quasi-Monte Carlo mean and standard error over n_rep independent scrambles."""
    est = np.empty(n_rep)
    for k in range(n_rep):
        u = qmc.Sobol(d=dim, scramble=True, seed=seed + k).random_base2(log2_points)
        est[k] = float(f(norm.ppf(u)).mean())
    return float(est.mean()), float(est.std(ddof=1) / np.sqrt(n_rep))


def partial_sums(z_tail: np.ndarray, a: np.ndarray, x: np.ndarray, lam: np.ndarray, r: float, tau: float) -> np.ndarray:
    """Cumulative sums A_N = sum_{i=2}^N a_i x_i M_i (4.106); column k holds A_{k+2}. z_tail has len(a)-1 columns."""
    return np.cumsum(lognormal_factors(lam[1:], r, tau, z_tail) * (a[1:] * x[1:]), axis=1)


def tail_l1_norm(a: np.ndarray, x: np.ndarray, r: float, tau: float, n: int) -> float:
    """E|A_inf - A_N| = e^{r tau} sum_{i>N} a_i x_i, exact because all terms are positive and E[M_i] = e^{r tau};
    the sum runs over the stored coefficients (index i corresponds to a[i-1])."""
    return float(np.exp(r * tau) * np.sum(a[n:] * x[n:]))


def discounted_value_path(z_tail: np.ndarray, x: np.ndarray, a: np.ndarray, lam: np.ndarray, r: float, tau: float,
                          strike: float) -> np.ndarray:
    """Pathwise V(t, x) integrand exp(-r tau) Gamma(A_N) for fixed z (alias used by finite differences in t and x)."""
    return basket_discounted_conditional(z_tail, a, x, lam, r, tau, strike)


def pde_residual_samples(z_tail: np.ndarray, x: np.ndarray, a: np.ndarray, lam: np.ndarray, r: float, tau: float,
                         strike: float, rel_step: float) -> dict[str, np.ndarray]:
    """Per-sample terms of the Black-Scholes PDE (2.143)/(4.100) for V = E[exp(-r tau) Gamma(A)], evaluated by
    central differences of the smooth pathwise map (t, x) -> exp(-r tau) Gamma(A) with the same z (common random
    numbers).  Returns dt, drift = r sum_i x_i d_i V, diffusion = 1/2 sum_i lam_i x_i^2 d_ii V, disc = -r V and
    residual = their sum; the coordinates i = 1..len(a) enter the sums (z_tail has len(a)-1 columns)."""
    n = len(a)
    base = discounted_value_path(z_tail, x, a, lam, r, tau, strike)
    h_t = rel_step
    v_up = discounted_value_path(z_tail, x, a, lam, r, tau - h_t, strike)
    v_dn = discounted_value_path(z_tail, x, a, lam, r, tau + h_t, strike)
    dt = (v_up - v_dn) / (2.0 * h_t)  # calendar time t = T - tau: V(t + h) = V(tau - h)
    drift = np.zeros_like(base)
    diffusion = np.zeros_like(base)
    for i in range(n):
        h = rel_step * x[i]
        xp, xm = x.copy(), x.copy()
        xp[i] += h
        xm[i] -= h
        vp = discounted_value_path(z_tail, xp, a, lam, r, tau, strike)
        vm = discounted_value_path(z_tail, xm, a, lam, r, tau, strike)
        drift += r * x[i] * (vp - vm) / (2.0 * h)
        diffusion += 0.5 * lam[i] * x[i] ** 2 * (vp - 2.0 * base + vm) / h**2
    disc = -r * base
    return {"dt": dt, "drift": drift, "diffusion": diffusion, "disc": disc, "residual": dt + drift + diffusion + disc}


def conditional_gamma_s1_greeks(a: np.ndarray, s1: float, strike: float, r: float, lam1: float,
                                tau: float) -> tuple[np.ndarray, np.ndarray]:
    """First and second derivative of Gamma(a; s1) (4.108) with respect to s1 = a_1 x_1: the Black-Scholes delta
    e^{r tau} Phi(d_1) and gamma e^{r tau} phi(d_1) / (s1 sqrt(lam_1 tau)) of the forward call for a < K;
    e^{r tau} and 0 for a >= K."""
    a = np.asarray(a, dtype=float)
    d1, _ = _d1_d2(a, s1, strike, r, lam1, tau)
    growth = np.exp(r * tau)
    delta = np.where(a < strike, growth * norm.cdf(d1), growth)
    gamma = np.where(a < strike, growth * norm.pdf(d1) / (s1 * np.sqrt(lam1 * tau)), 0.0)
    return delta, gamma


def l1_convergence(a: np.ndarray, x: np.ndarray, lam: np.ndarray, r: float, tau: float, strike: float,
                   n_list: list[int], n_paths: int, rng: np.random.Generator, chunk: int) -> list[dict]:
    """Coupled study of E|A_N - A_inf|, E|Gamma(A_N) - Gamma(A_inf)| and V_N for the truncation levels n_list,
    with A_inf replaced by the sum over all len(a) stored coordinates (4.110).  Returns one dict per N with the
    Monte Carlo estimates, the exact L1 tail (4.110) and the standard error of V_N - V_inf."""
    s1 = a[0] * x[0]
    acc = {n: np.zeros(5) for n in n_list}  # sums of |dA|, |dGamma|, dV, dV^2, V_N
    for start in range(0, n_paths, chunk):
        m = min(chunk, n_paths - start)
        cum = partial_sums(rng.standard_normal((m, len(a) - 1)), a, x, lam, r, tau)
        g_inf = conditional_gamma(cum[:, -1], s1, strike, r, lam[0], tau)
        for n in n_list:
            a_n = cum[:, n - 2]
            g_n = conditional_gamma(a_n, s1, strike, r, lam[0], tau)
            dv = np.exp(-r * tau) * (g_n - g_inf)
            acc[n] += [np.abs(cum[:, -1] - a_n).sum(), np.abs(g_n - g_inf).sum(), dv.sum(), (dv**2).sum(),
                       np.exp(-r * tau) * g_n.sum()]
    out = []
    for n in n_list:
        sa, sg, sv, sv2, vn = acc[n]
        var = (sv2 - sv**2 / n_paths) / (n_paths - 1)
        out.append({"N": n, "mc_l1_A": sa / n_paths, "exact_l1_A": tail_l1_norm(a, x, r, tau, n) - tail_l1_norm(a, x, r, tau, len(a)),
                    "mc_l1_gamma": sg / n_paths, "dv_mean": sv / n_paths, "dv_se": float(np.sqrt(var / n_paths)),
                    "v_n": vn / n_paths})
    return out


def kde_price(samples: np.ndarray, s1: float, strike: float, r: float, lam1: float, tau: float) -> dict[str, float]:
    """Semi-closed form (4.111): exp(-r tau) * integral of Gamma against a Gaussian kernel density estimate of the law
    of A_inf, by adaptive quadrature.  Also returns the bandwidth h and the leading smoothing bias
    exp(-r tau) h^2/2 mean Gamma''(A), which is the exact bias of the kernel estimate up to O(h^4)."""
    kde = gaussian_kde(samples)
    h = float(np.sqrt(kde.covariance[0, 0]))
    lo, hi = samples.min() - 8.0 * h, samples.max() + 8.0 * h
    value, err = integrate.quad(lambda t: float(conditional_gamma(np.array(t), s1, strike, r, lam1, tau))
                                * float(kde.evaluate([t])[0]), lo, hi, limit=400, epsabs=1e-11, epsrel=1e-11)
    bias = 0.5 * h**2 * float(np.mean(conditional_gamma_second(samples, s1, strike, r, lam1, tau)))
    disc = np.exp(-r * tau)
    return {"price": disc * value, "quad_err": disc * err, "bandwidth": h, "bias": disc * bias,
            "mass": float(integrate.quad(lambda t: float(kde.evaluate([t])[0]), lo, hi, limit=400)[0])}


def quantlib_forward_call(a: float, s1: float, strike: float, r: float, lam1: float, days: int) -> float:
    """QuantLib analytic European call price (spot s1, strike K - a, rate r, vol sqrt(lam1)) maturing in ``days`` days
    with the Actual365Fixed day counter, i.e. tau = days / 365 exactly; equals exp(-r tau) Gamma(a) for a < K."""
    today = ql.Date(15, 1, 2025)
    ql.Settings.instance().evaluationDate = today
    dc = ql.Actual365Fixed()
    cal = ql.NullCalendar()
    maturity = today + days
    spot = ql.QuoteHandle(ql.SimpleQuote(s1))
    curve = ql.YieldTermStructureHandle(ql.FlatForward(today, r, dc))
    div = ql.YieldTermStructureHandle(ql.FlatForward(today, 0.0, dc))
    vol = ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, cal, float(np.sqrt(lam1)), dc))
    option = ql.VanillaOption(ql.PlainVanillaPayoff(ql.Option.Call, strike - a), ql.EuropeanExercise(maturity))
    option.setPricingEngine(ql.AnalyticEuropeanEngine(ql.BlackScholesMertonProcess(spot, div, curve, vol)))
    return float(option.NPV())
