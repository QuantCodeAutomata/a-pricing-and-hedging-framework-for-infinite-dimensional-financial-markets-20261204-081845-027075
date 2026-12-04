"""Linear-volatility Hilbert-space SDE tools (Section 2): H = R^N, U = R^M.

Model: dX = (A X + F(X)) dt + B(X) dW (2.1) with A = diag(r) bounded, S(t) = exp(tA),
B(x)u = sum_k <x, b_k> Gamma_k u, F(x) = B(x) theta (2.5), and a Q-Wiener process with
dW_j = sqrt(lam_j) dB^j. Operators are plain arrays: ``b`` (K, N), ``gamma`` (K, N, M), ``lam`` (M,),
``r`` (N,). States carry arbitrary leading batch axes; the last axis is the Hilbert-space axis.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import expm as scipy_expm
from scipy.stats import kstwobign, norm


def truncate_market(market: dict[str, np.ndarray], n_assets: int, n_noise: int) -> dict[str, np.ndarray]:
    """Space/noise truncation P_N, P_M of a market dictionary (Karhunen-Loeve and basis truncation)."""
    out = dict(market)
    out["lam"] = market["lam"][:n_noise]
    out["r"] = market["r"][:n_assets]
    out["b"] = market["b"][:, :n_assets]
    out["Gamma"] = market["Gamma"][:, :n_assets, :n_noise]
    for key in ("theta", "eta"):
        out[key] = market[key][:n_noise]
    for key in ("e", "x0"):
        out[key] = market[key][:n_assets]
    return out


def apply_b(x: np.ndarray, u: np.ndarray, b: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    """B(x)u = sum_k <x, b_k> Gamma_k u for batched x (..., N) and u (..., M) (broadcasting allowed)."""
    k, n, m = gamma.shape
    gflat = gamma.transpose(2, 0, 1).reshape(m, k * n)
    gu = (u @ gflat).reshape(u.shape[:-1] + (k, n))
    c = x @ b.T
    return (c[..., :, None] * gu).sum(axis=-2)


def b_matrices(x: np.ndarray, b: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    """B(x) as (..., N, M) matrices acting on U-coordinates."""
    return np.tensordot(x @ b.T, gamma, axes=([-1], [0]))


def hs_norm_sq(x: np.ndarray, b: np.ndarray, gamma: np.ndarray, lam: np.ndarray) -> np.ndarray:
    """||B(x)||^2_{L2(U0,H)} = sum_j lam_j ||B(x) e_j||^2 (Hilbert-Schmidt norm on U0 with ONB f_j = sqrt(lam_j) e_j)."""
    return np.sum(b_matrices(x, b, gamma)**2 * lam, axis=(-2, -1))


def hs_constant(b: np.ndarray, gamma: np.ndarray, lam: np.ndarray) -> float:
    """Smallest C with ||B(x)||^2_{L2(U0,H)} <= C ||x||^2: largest eigenvalue of the quadratic form x -> ||B(x)||_HS^2."""
    gq = gamma * np.sqrt(lam)
    gram = np.einsum("knm,lnm->kl", gq, gq)
    return float(np.linalg.eigvalsh(b.T @ gram @ b)[-1])


def noise_increments(rng: np.random.Generator, n_paths: int, n_steps: int, lam: np.ndarray, dt: float) -> np.ndarray:
    """Increments of the Q-Wiener process, dW_j = sqrt(lam_j dt) Z_j, shape (n_paths, n_steps, M)."""
    return rng.standard_normal((n_paths, n_steps, lam.size)) * np.sqrt(lam * dt)


def coarsen(dw: np.ndarray, n_steps: int) -> np.ndarray:
    """Aggregate fine increments (P, n_fine, M) to n_steps coarse increments on the same Brownian paths."""
    p, n_fine, m = dw.shape
    assert n_fine % n_steps == 0
    return dw.reshape(p, n_steps, n_fine // n_steps, m).sum(axis=2)


def girsanov_log_density(dw: np.ndarray, lam: np.ndarray, eta: np.ndarray, horizon: float) -> np.ndarray:
    """log dQ/dP = -int <theta, dW>_{U0} - 1/2 ||theta||^2_{U0} T (2.6) with <theta, dW>_{U0} = sum_j eta_j dB^j."""
    db = dw.sum(axis=1) / np.sqrt(lam)
    return -db @ eta - 0.5 * float(eta @ eta) * horizon


def integrate(dw: np.ndarray, x0: np.ndarray, r: np.ndarray, b: np.ndarray, gamma: np.ndarray, horizon: float,
              theta: np.ndarray | None = None, scheme: str = "euler", h: np.ndarray | None = None,
              record: tuple[int, ...] = ()) -> dict[str, np.ndarray]:
    """Time-stepping of dX = (A X + B(X) theta) dt + B(X) dW on given increments ``dw`` (P, n, M).

    scheme 'euler': X+ = X + (A X + F(X)) dt + B(X) dW (strong form (2.4));
    scheme 'exp'  : X+ = S(dt)(X + F(X) dt + B(X) dW) (exponential Euler, left-point rule of the mild form (2.2)).
    ``theta=None`` means no drift F (dynamics under Q (2.8) driven by the Q-Wiener increments).
    Returns the final state, the mild reconstruction (2.9)/(2.2) S(T)x + sum S(T - t_n)(F dt + B dW) evaluated
    along the simulated path, the discretised weak-form integrals of (2.3) for the test vectors ``h`` (H, N)
    and the states after the steps listed in ``record``.
    """
    p, n, _ = dw.shape
    dt = horizon / n
    x = np.broadcast_to(x0, (p, x0.size)).copy()
    shift = np.zeros(dw.shape[-1]) if theta is None else theta * dt
    mild = np.zeros_like(x)
    exp_dt = np.exp(r * dt)
    drift_h = stoch_h = None
    if h is not None:
        drift_h, stoch_h = np.zeros((p, h.shape[0])), np.zeros((p, h.shape[0]))
    recorded = {}
    for step in range(n):
        bdw = apply_b(x, dw[:, step, :], b, gamma)
        bf = apply_b(x, shift, b, gamma)
        mild += np.exp(-r * step * dt) * (bf + bdw)
        if h is not None:
            drift_h += dt * (x @ (r[:, None] * h.T)) + bf @ h.T
            stoch_h += bdw @ h.T
        x = x + r * x * dt + bf + bdw if scheme == "euler" else exp_dt * (x + bf + bdw)
        if step + 1 in record:
            recorded[step + 1] = x.copy()
    return {"x": x, "mild": np.exp(r * horizon) * (x0 + mild), "drift_h": drift_h, "stoch_h": stoch_h, "states": recorded}


def flow_matrices(dw: np.ndarray, r: np.ndarray, b: np.ndarray, gamma: np.ndarray, horizon: float,
                  record: tuple[int, ...] = ()) -> dict[int, np.ndarray]:
    """Tangent flow D_x X_t^x under Q (2.120): columns Y^{e_i} of dY = rY dt + B(Y) dW^Q, Y_0 = e_i, after the steps in
    ``record`` and after the last step; arrays (P, N, N) with entry [p, a, i] = (Y^{e_i})_a (Euler scheme on ``dw``).
    Since the SDE is linear, X^x = Y x and D_x X^x = Y for every x."""
    p, n, _ = dw.shape
    dt = horizon / n
    n_assets = r.size
    y = np.broadcast_to(np.eye(n_assets), (p, n_assets, n_assets)).copy()
    out = {}
    for step in range(n):
        y = y + r * y * dt + apply_b(y, dw[:, step, None, :], b, gamma)
        if step + 1 in record or step + 1 == n:
            out[step + 1] = y.transpose(0, 2, 1).copy()
    return out


def flow_matrix(dw: np.ndarray, r: np.ndarray, b: np.ndarray, gamma: np.ndarray, horizon: float) -> np.ndarray:
    """Tangent flow at the final time, shape (P, N, N) (see ``flow_matrices``)."""
    return flow_matrices(dw, r, b, gamma, horizon)[dw.shape[1]]


def pseudo_inverse_shift(bmat: np.ndarray, f: np.ndarray, lam: np.ndarray | None = None) -> np.ndarray:
    """theta_hat = B^+ F (Remark 1). With ``lam`` the pseudo-inverse is taken on U0 (columns scaled by sqrt(lam_j),
    result in U0-coordinates eta); without it on U-coordinates."""
    if lam is not None:
        bmat = bmat * np.sqrt(lam)
    return np.einsum("...mn,...n->...m", np.linalg.pinv(bmat), f)


def weighted_ks(samples: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    """Kolmogorov-Smirnov distance and p-value of the weighted sample (density weights dQ/dP) against N(0,1);
    the p-value uses the effective sample size (sum w)^2 / sum w^2."""
    order = np.argsort(samples)
    w = weights[order] / weights.sum()
    cdf = norm.cdf(samples[order])
    upper = np.cumsum(w)
    stat = float(max(np.max(upper - cdf), np.max(cdf - (upper - w))))
    n_eff = weights.sum()**2 / np.sum(weights**2)
    return stat, float(kstwobign.sf(stat * np.sqrt(n_eff)))


def regression_z_scores(z: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """z-scores of slope - 1 and of the intercept in the regression y = a + c z (heteroscedasticity-robust standard
    errors); both vanish in distribution when E[y | z] = z."""
    zc = z - z.mean()
    c = np.sum(zc * (y - y.mean())) / np.sum(zc**2)
    a = y.mean() - c * z.mean()
    res = y - a - c * z
    se_c = np.sqrt(np.sum((zc * res)**2)) / np.sum(zc**2)
    w = 1.0 / len(z) - z.mean() * zc / np.sum(zc**2)
    se_a = np.sqrt(np.sum((w * res)**2))
    return float((c - 1.0) / se_c), float(a / se_a)


def binned_martingale_z(z: np.ndarray, y: np.ndarray, n_bins: int = 5) -> float:
    """Largest |z-score| of mean(y - z) over quantile bins of the conditioning variable z."""
    edges = np.quantile(z, np.linspace(0.0, 1.0, n_bins + 1))
    idx = np.clip(np.searchsorted(edges, z, side="right") - 1, 0, n_bins - 1)
    out = []
    for k in range(n_bins):
        d = (y - z)[idx == k]
        out.append(abs(d.mean()) / (d.std(ddof=1) / np.sqrt(d.size)))
    return float(max(out))


# ---------------------------------------------------------------------------------------------------
# Real-valued claims with A = rI (Section 2.2): payoffs, exact valuation, PDE terms and hedging.
# ---------------------------------------------------------------------------------------------------

def softplus_claim(x: np.ndarray, a: np.ndarray, strike: np.ndarray, weight: np.ndarray, scale: float):
    """Smooth claim G(x) = sum_c w_c s log(1 + exp((<a_c, x> - K_c)/s)) with its Frechet derivative G'(x) (..., N)
    and the bilinear form G''(x)[., .] given as the pair (sigmoid weights (..., C), curvature (..., C)):
    G'' = sum_c w_c sigma'(z_c)/s a_c a_c^T. G' and G'' are bounded and Lipschitz."""
    z = (x @ a.T - strike) / scale
    value = (weight * scale * np.logaddexp(0.0, z)).sum(axis=-1)
    sig = 0.5 * (1.0 + np.tanh(0.5 * z))
    grad = (weight * sig) @ a
    curv = weight * sig * (1.0 - sig) / scale
    return value, grad, curv


def softplus_hessian_form(curv: np.ndarray, a: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """G''(x)[u, v] = sum_c curv_c <a_c, u><a_c, v> for batched u, v (..., N) and curv (..., C)."""
    return np.sum(curv * (u @ a.T) * (v @ a.T), axis=-1)


def second_moment_generator(b: np.ndarray, gamma: np.ndarray, lam: np.ndarray) -> np.ndarray:
    """N^2 x N^2 matrix L with d/dt vec E[X X^T] = (2 r I + L) vec E[X X^T] for dX = rX dt + B(X) dW
    (row-major vec): L[(a,b),(c,d)] = sum_kl b_k[c] b_l[d] (Gamma_k Q Gamma_l^T)[a,b]."""
    n = b.shape[1]
    s = np.einsum("kam,m,lbm->klab", gamma, lam, gamma)
    return np.einsum("klab,kc,ld->abcd", s, b, b).reshape(n * n, n * n)


def quadratic_value(tau: float, x: np.ndarray, p: np.ndarray, q: np.ndarray, c: float, r: float,
                    gen: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact V, D_xV, D^2_xV of V(t,x) = e^{-r tau} E^Q[G(X^x_tau)] for G(x) = x^T P x / 2 + q.x + c (linear SDE,
    second moments propagate by exp(tau (2 r I + L)))."""
    n = p.shape[0]
    prop = scipy_expm(tau * (2.0 * r * np.eye(n * n) + gen))
    p_tau = (prop.T @ p.reshape(-1)).reshape(n, n)
    p_tau = 0.5 * (p_tau + p_tau.T)
    disc = np.exp(-r * tau)
    value = disc * (0.5 * np.einsum("...i,ij,...j->...", x, p_tau, x) + np.exp(r * tau) * (x @ q) + c)
    return value, disc * (x @ p_tau) + q, disc * p_tau


def trace_term(hess: np.ndarray, x: np.ndarray, b: np.ndarray, gamma: np.ndarray, lam: np.ndarray) -> np.ndarray:
    """Tr_{B(x)} D^2V = sum_k D^2V[B(x) f_k, B(x) f_k] with the ONB f_k = sqrt(lam_k) e_k of U0 (2.14)."""
    bm = b_matrices(x, b, gamma)
    return np.einsum("...ab,...am,m,...bm->...", np.broadcast_to(hess, bm.shape[:-1] + (bm.shape[-2],)), bm, lam, bm)


def gauss_hermite_nodes(dim: int, n_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Tensor-product Gauss-Hermite rule for the standard normal law on R^dim: nodes (n^dim, dim), weights."""
    z, w = np.polynomial.hermite_e.hermegauss(n_nodes)
    w = w / w.sum()
    grids = np.meshgrid(*([z] * dim), indexing="ij")
    wgrids = np.meshgrid(*([w] * dim), indexing="ij")
    return np.stack([g.reshape(-1) for g in grids], axis=1), np.prod([g.reshape(-1) for g in wgrids], axis=0)


def commutative_factors(tau: float, r: float, cmat: np.ndarray, lam: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """Multiplicative factors X^x_tau / x at the quadrature nodes for the commutative market B(x)u = x * (C u):
    X_i = x_i exp((r - sigma_i^2/2) tau + sqrt(tau) (C diag(sqrt lam) z)_i), sigma_i^2 = sum_j C_ij^2 lam_j."""
    sig2 = (cmat**2) @ lam
    return np.exp((r - 0.5 * sig2) * tau + np.sqrt(tau) * nodes @ (cmat * np.sqrt(lam)).T)


def gauss_hermite_value(tau: float, x: np.ndarray, r: float, cmat: np.ndarray, lam: np.ndarray, nodes: np.ndarray,
                        weights: np.ndarray, a: np.ndarray, strike: np.ndarray, weight: np.ndarray, scale: float,
                        hessian: bool = False):
    """V(t,x) = e^{-r tau} E^Q[G(X^x_tau)], D_xV and (optionally) D^2_xV for the softplus claim in the commutative
    market by Gauss-Hermite quadrature of the exactly known law of X_tau; x has shape (P, N)."""
    f = commutative_factors(tau, r, cmat, lam, nodes)
    xn = x[:, None, :] * f[None]
    val, grad, curv = softplus_claim(xn, a, strike, weight, scale)
    disc = np.exp(-r * tau)
    out = [disc * val @ weights, disc * np.einsum("n,pnj,nj->pj", weights, grad, f)]
    if hessian:
        out.append(disc * np.einsum("n,pnc,ci,cj,ni,nj->pij", weights, curv, a, a, f, f, optimize=True))
    return tuple(out)


def commutative_paths(rng: np.random.Generator, n_paths: int, n_steps: int, x0: np.ndarray, r: float,
                      cmat: np.ndarray, lam: np.ndarray, horizon: float) -> np.ndarray:
    """Exact paths (P, n_steps + 1, N) of dX = rX dt + B(X) dW^Q in the commutative market B(x)u = x * (C u)."""
    dt = horizon / n_steps
    dw = noise_increments(rng, n_paths, n_steps, lam, dt)
    sig2 = (cmat**2) @ lam
    log_inc = (r - 0.5 * sig2) * dt + dw @ cmat.T
    logx = np.concatenate([np.zeros((n_paths, 1, x0.size)), np.cumsum(log_inc, axis=1)], axis=1)
    return x0 * np.exp(logx)


def hedge_portfolio(x: np.ndarray, v: np.ndarray, delta: np.ndarray, payoff: np.ndarray, r: float, stride: int,
                    horizon: float) -> dict[str, np.ndarray]:
    """Self-financing replication (Prop. 2.9): phi_t = D_xV(t, X_t), theta_t = (V - <phi, X>)/beta_t (2.136), beta = e^{rt},
    rebalanced every ``stride`` points of the grid of x (P, n+1, N); v (P, n+1) are the prices V(t_i, X_i), ``payoff``
    = G(X_T). Returns the terminal replication error, the increments <phi, dX> + theta d beta - dV (2.139) per rebalancing
    interval (P, n_reb) and the number of rebalancing dates."""
    n = x.shape[1] - 1
    idx = np.arange(0, n + 1, stride)
    t = idx * horizon / n
    beta = np.exp(r * t)
    phi = delta[:, idx[:-1], :]
    theta = (v[:, idx[:-1]] - np.sum(phi * x[:, idx[:-1], :], axis=-1)) / beta[:-1]
    incr = np.sum(phi * np.diff(x[:, idx, :], axis=1), axis=-1) + theta * np.diff(beta)
    d_v = np.diff(v[:, idx], axis=1)
    portfolio_end = v[:, 0] + incr.sum(axis=1)
    return {"pnl": portfolio_end - payoff, "defect": incr - d_v, "n_rebalance": np.array(len(idx) - 1)}


def pde_residual_mc(rng: np.random.Generator, n_paths: int, chunk: int, n_steps: int, horizon: float, r: float,
                    b: np.ndarray, gamma: np.ndarray, lam: np.ndarray, claim: tuple, points: list[tuple[int, np.ndarray]],
                    fd_steps: int) -> list[dict[str, np.ndarray]]:
    """Monte Carlo assembly of the pricing PDE (2.122) with tangent flows and common random numbers.

    ``claim`` = (a, strike, weight, scale) of ``softplus_claim``; ``points`` = (tau_step, x) with tau = tau_step * horizon/n_steps
    (tau_step + fd_steps <= n_steps). Pathwise samples of the four terms
      d_tV   = -(V(tau+h) - V(tau-h))/(2h) (central difference with the same paths),
      r<D_xV, x> = r e^{-r tau} G'(X_tau) . X_tau,
      Tr/2   = e^{-r tau}/2 sum_k G''(X_tau)[Y B(x) f_k, Y B(x) f_k]  (D_x^2 X = 0 for the linear SDE),
      -rV    = -r e^{-r tau} G(X_tau),
    and of V and of D_xV = e^{-r tau} Y^T G'(X_tau). Returns per point the mean and standard error of every sample.
    """
    a, strike, weight, scale = claim
    dt = horizon / n_steps
    names = ["dt_V", "r_Dx_x", "half_trace", "minus_rV", "residual", "V"]
    sums = [np.zeros(len(names)) for _ in points]
    sumsq = [np.zeros(len(names)) for _ in points]
    n_assets = points[0][1].size
    grad_sums = [np.zeros(n_assets) for _ in points]
    grad_sq = [np.zeros(n_assets) for _ in points]
    rvec = np.full(n_assets, r)
    record = tuple(sorted({s + d for s, _ in points for d in (-fd_steps, 0, fd_steps)}))
    bmats = [b_matrices(x, b, gamma) for _, x in points]
    done = 0
    while done < n_paths:
        p = min(chunk, n_paths - done)
        flows = flow_matrices(noise_increments(rng, p, n_steps, lam, dt), rvec, b, gamma, horizon, record)
        for i, (step, x) in enumerate(points):
            tau, h = step * dt, fd_steps * dt
            xt = flows[step] @ x
            val, grad, curv = softplus_claim(xt, a, strike, weight, scale)
            val_p = softplus_claim(flows[step + fd_steps] @ x, a, strike, weight, scale)[0]
            val_m = softplus_claim(flows[step - fd_steps] @ x, a, strike, weight, scale)[0]
            disc = np.exp(-r * tau)
            dt_v = -(np.exp(-r * (tau + h)) * val_p - np.exp(-r * (tau - h)) * val_m) / (2.0 * h)
            rdx = r * disc * np.sum(grad * xt, axis=-1)
            aw = np.einsum("cn,pnm->pcm", a, flows[step] @ bmats[i])
            half_tr = 0.5 * disc * np.einsum("pc,pcm,m->p", curv, aw**2, lam)
            minus_rv = -r * disc * val
            res = dt_v + rdx + half_tr + minus_rv
            samples = np.stack([dt_v, rdx, half_tr, minus_rv, res, disc * val], axis=1)
            sums[i] += samples.sum(axis=0)
            sumsq[i] += (samples**2).sum(axis=0)
            gsamp = disc * np.einsum("pan,pa->pn", flows[step], grad)
            grad_sums[i] += gsamp.sum(axis=0)
            grad_sq[i] += (gsamp**2).sum(axis=0)
        done += p
    out = []
    for i in range(len(points)):
        mean = sums[i] / n_paths
        se = np.sqrt((sumsq[i] / n_paths - mean**2) / (n_paths - 1))
        gmean = grad_sums[i] / n_paths
        gse = np.sqrt((grad_sq[i] / n_paths - gmean**2) / (n_paths - 1))
        out.append({"mean": dict(zip(names, mean)), "se": dict(zip(names, se)), "grad": gmean, "grad_se": gse})
    return out
