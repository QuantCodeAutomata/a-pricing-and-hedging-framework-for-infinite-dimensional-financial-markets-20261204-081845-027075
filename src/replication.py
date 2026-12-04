"""Exact replication with operator-valued strategies for strong solutions (Theorem 2.6, Eqs. (2.77)-(2.92)).

Market: H = R^N, A = diag(r) with non-constant r (Assumption 2.2), S(t) = exp(tA), bank account
B_t = S(t) e with e = (1, ..., 1), so dB_t = A B_t dt. Under Q the assets follow the diagonal market of
Section 4 (Eq. (2.11) with B(x) f_j = sqrt(lam_j) x_j e_j):
    dX^i = r_i X^i dt + sqrt(lam_i) X^i dB^i,
with independent standard Brownian motions B^i and dW_i = sqrt(lam_i) dB^i. The ONB of U0 is f_j = sqrt(lam_j) e_j,
so that the trace (2.14) is Tr_{B(x)} D^2 V = sum_j D^2 V[B(x) f_j, B(x) f_j] = sum_j lam_j x_j^2 d^2 V / dx_j^2
(componentwise in H).

The pricing function V(t, x) = S(t - T) E^Q[G(X_T^{t,x})] (Eq. (2.13)) of an H-valued payoff G is evaluated by
a tensor Gauss-Hermite rule with analytic differentiation of the integrand through the lognormal flow
(delta, trace of the Hessian and time derivative), so no finite difference enters the hedge ratios.
"""
from __future__ import annotations

import numpy as np



def gauss_hermite_grid(n_dims: int, n_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Tensor Gauss-Hermite rule for the standard normal law on R^n_dims: points (Q, n_dims), weights (Q,)."""
    z, w = np.polynomial.hermite_e.hermegauss(n_nodes)
    w = w / np.sqrt(2.0 * np.pi)
    grids = np.meshgrid(*([z] * n_dims), indexing="ij")
    wgrids = np.meshgrid(*([w] * n_dims), indexing="ij")
    pts = np.stack([g.ravel() for g in grids], axis=1)
    wts = np.prod(np.stack([g.ravel() for g in wgrids], axis=1), axis=1)
    return pts, wts


def _tanh_derivs(u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """tanh, its first and second derivative."""
    t = np.tanh(u)
    s2 = 1.0 - t**2
    return t, s2, -2.0 * t * s2


def payoff_value(y: np.ndarray, pay: dict) -> np.ndarray:
    """H-valued payoff G_a(y) = d_a tanh(<c, y> - k) + w_a tanh(h_a y_a - k0_a), shape (..., N)."""
    u = y @ pay["c"] - pay["k"]
    return pay["d"] * np.tanh(u)[..., None] + pay["w"] * np.tanh(pay["h"] * y - pay["k0"])


def payoff_jacobian(y: np.ndarray, pay: dict) -> np.ndarray:
    """D_x G (y), array (..., a, j) with entries d_a c_j sech^2(u) + delta_aj w_a h_a sech^2(v_a)."""
    _, s2u, _ = _tanh_derivs(y @ pay["c"] - pay["k"])
    _, s2v, _ = _tanh_derivs(pay["h"] * y - pay["k0"])
    jac = s2u[..., None, None] * np.outer(pay["d"], pay["c"])
    idx = np.arange(y.shape[-1])
    jac[..., idx, idx] += pay["w"] * pay["h"] * s2v
    return jac


def payoff_hessian_diag(y: np.ndarray, pay: dict) -> np.ndarray:
    """Diagonal second derivatives d^2 G_a / dy_j^2, array (..., a, j)."""
    _, _, s3u = _tanh_derivs(y @ pay["c"] - pay["k"])
    _, _, s3v = _tanh_derivs(pay["h"] * y - pay["k0"])
    hess = s3u[..., None, None] * np.outer(pay["d"], pay["c"] ** 2)
    idx = np.arange(y.shape[-1])
    hess[..., idx, idx] += pay["w"] * pay["h"] ** 2 * s3v
    return hess


def payoff_hessian(y: np.ndarray, pay: dict) -> np.ndarray:
    """Full second derivatives d^2 G_a / dy_j dy_l, array (..., a, j, l)."""
    _, _, s3u = _tanh_derivs(y @ pay["c"] - pay["k"])
    _, _, s3v = _tanh_derivs(pay["h"] * y - pay["k0"])
    cc = np.outer(pay["c"], pay["c"])
    hess = s3u[..., None, None, None] * pay["d"][:, None, None] * cc
    idx = np.arange(y.shape[-1])
    hess[..., idx, idx, idx] += pay["w"] * pay["h"] ** 2 * s3v
    return hess


def price_and_greeks(x: np.ndarray, tau: float, mkt: dict, pay: dict, grid: tuple[np.ndarray, np.ndarray],
                     full_hessian: bool = False) -> dict[str, np.ndarray]:
    """V, D_xV, Tr_{B(x)} D^2_xV and d_tV at states x (B, N) with time to maturity tau = T - t (Eq. (2.13)).

    The flow is Y_i = x_i exp((r_i - lam_i/2) tau + sqrt(lam_i tau) z_i); dY_i/dx_j = delta_ij Y_i / x_i and
    dY_i/dtau = Y_i (r_i - lam_i/2 + sqrt(lam_i) z_i / (2 sqrt(tau))), differentiated analytically.
    Returns V (B, N), DV (B, a, j) = dV_a/dx_j, trace (B, N) and dtV (B, N); with ``full_hessian`` also D2V (B, a, j, l).
    """
    x = np.atleast_2d(np.asarray(x, dtype=float))
    lam, r = mkt["lam"], mkt["r"]
    z, w = grid
    if tau <= 0.0:
        out = {"V": payoff_value(x, pay), "DV": payoff_jacobian(x, pay)}
        hd = payoff_hessian_diag(x, pay)
        out["trace"] = np.einsum("j,bj,baj->ba", lam, x**2, hd)
        out["dtV"] = np.full_like(out["V"], np.nan)
        if full_hessian:
            out["D2V"] = payoff_hessian(x, pay)
        return out
    disc = np.exp(-r * tau)
    y = x[:, None, :] * np.exp((r - 0.5 * lam) * tau + np.sqrt(lam * tau) * z[None])
    wy = w[None, :, None] * y
    v = disc * np.einsum("q,bqa->ba", w, payoff_value(y, pay))
    jac = payoff_jacobian(y, pay)
    dv = disc[None, :, None] * np.einsum("bqaj,bqj->baj", jac, wy) / x[:, None, :]
    hd = payoff_hessian_diag(y, pay)
    trace = disc * np.einsum("j,bqaj,bqj->ba", lam, hd, y * wy)
    drift = r - 0.5 * lam + np.sqrt(lam) * z[None] / (2.0 * np.sqrt(tau))
    dtau = -r * v + disc * np.einsum("bqaj,bqj->ba", jac, wy * drift)
    out = {"V": v, "DV": dv, "trace": trace, "dtV": -dtau}
    if full_hessian:
        hf = payoff_hessian(y, pay)
        out["D2V"] = disc[None, :, None, None] * np.einsum("bqajl,bqj,bql->bajl", hf, wy, y) \
            / (x[:, None, :, None] * x[:, None, None, :])
    return out


def pde_residual(x: np.ndarray, tau: float, mkt: dict, g: dict) -> np.ndarray:
    """Residual of the pricing PDE (2.21): d_tV + D_xV [A x] + 1/2 Tr_{B(x)} D^2_xV - A V, shape (B, N)."""
    r = mkt["r"]
    return g["dtV"] + np.einsum("baj,bj->ba", g["DV"], x * r) + 0.5 * g["trace"] - r * g["V"]


def fd_greeks(x: np.ndarray, tau: float, mkt: dict, pay: dict, grid: tuple[np.ndarray, np.ndarray],
              rel_step: float) -> dict[str, np.ndarray]:
    """Central finite-difference counterparts of D_xV, D^2_xV (full) and d_tV built from V only."""
    x = np.atleast_2d(np.asarray(x, dtype=float))
    n = x.shape[1]

    def val(xx: np.ndarray, tt: float) -> np.ndarray:
        return price_and_greeks(xx, tt, mkt, pay, grid)["V"]

    v0 = val(x, tau)
    dv = np.zeros(x.shape[:1] + (n, n))
    d2v = np.zeros(x.shape[:1] + (n, n, n))
    hs = rel_step * x
    for j in range(n):
        ej = np.zeros(n)
        ej[j] = 1.0
        xp, xm = x + hs[:, [j]] * ej, x - hs[:, [j]] * ej
        dv[:, :, j] = (val(xp, tau) - val(xm, tau)) / (2.0 * hs[:, [j]])
        d2v[:, :, j, j] = (val(xp, tau) - 2.0 * v0 + val(xm, tau)) / hs[:, [j]] ** 2
        for l in range(j + 1, n):
            el = np.zeros(n)
            el[l] = 1.0
            pp = val(x + hs[:, [j]] * ej + hs[:, [l]] * el, tau)
            pm = val(x + hs[:, [j]] * ej - hs[:, [l]] * el, tau)
            mp = val(x - hs[:, [j]] * ej + hs[:, [l]] * el, tau)
            mm = val(x - hs[:, [j]] * ej - hs[:, [l]] * el, tau)
            d2v[:, :, j, l] = d2v[:, :, l, j] = (pp - pm - mp + mm) / (4.0 * hs[:, [j]] * hs[:, [l]])
    ht = 1e-4
    dtv = -(val(x, tau + ht) - val(x, tau - ht)) / (2.0 * ht)
    return {"DV": dv, "D2V": d2v, "dtV": dtv}


def trace_from_hessian(x: np.ndarray, d2v: np.ndarray, lam: np.ndarray) -> np.ndarray:
    """Tr_{B(x)} D^2 V = sum_j D^2V[B f_j, B f_j] = sum_j lam_j x_j^2 d^2V_a/dx_j^2 (Eq. (2.14))."""
    return np.einsum("j,bj,bajj->ba", lam, x**2, d2v)


def bank_account(t: float, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """B_t = S(t) e and A B_t for e = (1, ..., 1) and S(t) = diag(exp(r_i t)) (dB_t = A B_t dt)."""
    b = np.exp(r * t)
    return b, r * b


def gram_determinant(b: np.ndarray, ab: np.ndarray) -> np.ndarray:
    """Gram determinant of (B_t, A B_t); positive iff the two vectors are linearly independent (M_t is 2-dimensional)."""
    bb, ba, aa = np.sum(b * b, -1), np.sum(b * ab, -1), np.sum(ab * ab, -1)
    return bb * aa - ba**2


def theta_projection(b: np.ndarray, ab: np.ndarray, rr: np.ndarray, qq: np.ndarray) -> np.ndarray:
    """theta(t) = theta~(t) P_{M_t} (Eqs. (2.85)-(2.86)) with P_{M_t} the orthogonal projection onto span{B_t, A B_t}.

    Gram-Schmidt basis u1 = B/|B|, u2 = (AB - <AB,u1>u1)/|.|; linearity of theta~ gives theta u1 = R/|B| and
    theta u2 = (Q - <AB,u1> R/|B|)/|.|, hence theta = (theta u1) u1^T + (theta u2) u2^T. Batched over leading axes:
    b, ab, rr, qq have shape (..., N); the result has shape (..., N, N).
    """
    nb = np.linalg.norm(b, axis=-1, keepdims=True)
    u1 = b / nb
    c = np.sum(ab * u1, axis=-1, keepdims=True)
    w2 = ab - c * u1
    n2 = np.linalg.norm(w2, axis=-1, keepdims=True)
    u2 = w2 / n2
    t1 = rr / nb
    t2 = (qq - c * t1) / n2
    return t1[..., :, None] * u1[..., None, :] + t2[..., :, None] * u2[..., None, :]


def theta_min_frobenius(b: np.ndarray, ab: np.ndarray, rr: np.ndarray, qq: np.ndarray) -> np.ndarray:
    """Minimum-Frobenius-norm solution of theta B_t = R_t, theta A B_t = Q_t (N^2 unknowns) for one state (N,)."""
    n = b.shape[0]
    m = np.stack([b, ab], axis=1)
    system = np.kron(np.eye(n), m.T)
    rhs = np.stack([rr, qq], axis=1).ravel()
    sol, *_ = np.linalg.lstsq(system, rhs, rcond=None)
    return sol.reshape(n, n)


def hedge_ratios(g: dict, x: np.ndarray, t: float, mkt: dict) -> dict[str, np.ndarray]:
    """phi = D_xV, R = V - D_xV x (2.83), Q = d_tV + 1/2 Tr_{B(x)} D^2_xV (2.84), theta (2.86) at states x (B, N)."""
    phi = g["DV"]
    rr = g["V"] - np.einsum("baj,bj->ba", phi, x)
    qq = g["dtV"] + 0.5 * g["trace"]
    b, ab = bank_account(t, mkt["r"])
    bb = np.broadcast_to(b, x.shape)
    abb = np.broadcast_to(ab, x.shape)
    return {"phi": phi, "R": rr, "Q": qq, "theta": theta_projection(bb, abb, rr, qq), "B": b, "AB": ab}


def identity_residuals(g: dict, h: dict, x: np.ndarray, mkt: dict) -> dict[str, float]:
    """Largest absolute violation of (2.86) (theta B = R, theta A B = Q), of V = phi x + theta B (2.87) and of the
    admissibility condition (2.79) phi A x + theta A B = A V over a batch of states."""
    r = mkt["r"]
    thb = np.einsum("bak,k->ba", h["theta"], h["B"])
    thab = np.einsum("bak,k->ba", h["theta"], h["AB"])
    phix = np.einsum("baj,bj->ba", h["phi"], x)
    return {
        "theta_B_minus_R": float(np.abs(thb - h["R"]).max()),
        "theta_AB_minus_Q": float(np.abs(thab - h["Q"]).max()),
        "portfolio_2_87": float(np.abs(g["V"] - phix - thb).max()),
        "admissibility_2_79": float(np.abs(np.einsum("baj,bj->ba", h["phi"], r * x) + thab - r * g["V"]).max()),
    }


def terminal_replication_error(x: np.ndarray, mkt: dict, pay: dict, maturity: float) -> float:
    """max |phi_T X_T + theta_T B_T - G(X_T)| (Eq. (2.91)); at t = T, V = G, phi_T = DG, R_T = G - DG x and
    Q_T = A G - DG A x from the pricing PDE (2.21) (d_tV is not defined by the payoff alone)."""
    r = mkt["r"]
    gx, dg = payoff_value(x, pay), payoff_jacobian(x, pay)
    rr = gx - np.einsum("baj,bj->ba", dg, x)
    qq = r * gx - np.einsum("baj,bj->ba", dg, r * x)
    b, ab = bank_account(maturity, r)
    theta = theta_projection(np.broadcast_to(b, x.shape), np.broadcast_to(ab, x.shape), rr, qq)
    pf = np.einsum("baj,bj->ba", dg, x) + np.einsum("bak,k->ba", theta, b)
    return float(np.abs(pf - gx).max())


def simulate_hedge(x0: np.ndarray, mkt: dict, pay: dict, grid: tuple[np.ndarray, np.ndarray], steps: int,
                   n_paths: int, rng: np.random.Generator, maturity: float, batch: int,
                   record_steps: tuple[int, ...] = ()) -> dict:
    """Discrete self-financing portfolio V_0 + sum_k phi_k (X_{k+1} - X_k) + theta_k (B_{k+1} - B_k) (Eq. (2.90))
    along exact lognormal paths, compared with V(t_k, X_k) at every date.

    Returns the terminal replication error (n_paths, N), the root-mean-square H-norm error at each date
    (steps + 1,), the running maxima of the identity residuals and the martingale samples
    S(-t_k) V(t_k, X_k) (n_paths, N) for the dates in ``record_steps`` (step index == steps denotes t = T).
    """
    lam, r = mkt["lam"], mkt["r"]
    dt = maturity / steps
    n = x0.shape[0]
    v0 = price_and_greeks(x0[None], maturity, mkt, pay, grid)["V"][0]
    terminal = np.empty((n_paths, n))
    sumsq = np.zeros(steps + 1)
    resid: dict[str, float] = {}
    rec = {k: np.empty((n_paths, n)) for k in record_steps}
    for lo in range(0, n_paths, batch):
        nb = min(batch, n_paths - lo)
        x = np.tile(x0, (nb, 1))
        pf = np.tile(v0, (nb, 1))
        for k in range(steps):
            t = k * dt
            g = price_and_greeks(x, maturity - t, mkt, pay, grid)
            h = hedge_ratios(g, x, t, mkt)
            sumsq[k] += np.sum((pf - g["V"]) ** 2)
            for key, val in identity_residuals(g, h, x, mkt).items():
                resid[key] = max(resid.get(key, 0.0), val)
            if k in rec:
                rec[k][lo:lo + nb] = np.exp(-r * t) * g["V"]
            db = rng.standard_normal((nb, n)) * np.sqrt(dt)
            x_new = x * np.exp((r - 0.5 * lam) * dt + np.sqrt(lam) * db)
            dbank = np.exp(r * (t + dt)) - np.exp(r * t)
            pf = pf + np.einsum("baj,bj->ba", h["phi"], x_new - x) + np.einsum("bak,k->ba", h["theta"], dbank)
            x = x_new
        gt = payoff_value(x, pay)
        terminal[lo:lo + nb] = pf - gt
        sumsq[steps] += np.sum(terminal[lo:lo + nb] ** 2)
        if steps in rec:
            rec[steps][lo:lo + nb] = np.exp(-r * maturity) * gt
    return {"terminal_error": terminal, "rms_by_step": np.sqrt(sumsq / n_paths), "residuals": resid,
            "martingale": rec, "v0": v0}
