"""Mild replication via the Hilbert-valued Clark-Ocone formula in the diagonal market (Theorem 2.7, Eqs. (2.93)-(2.107)).

Conventions. H = R^N, S(t) = diag(exp(r_i t)), B_t = S(t) e. Under Q, dX^i = r_i X^i dt + sqrt(lam_i) X^i dB^i with
independent standard Brownian motions B^i and W = sum_j B^j f_j, f_j = sqrt(lam_j) e_j the ONB of U0. Hence
B(x) f_j = sqrt(lam_j) x_j e_j and, for u = f_j, the Malliavin derivative is
    D_s X^i_t(f_j) = delta_ij sqrt(lam_j) X^j_t  (0 <= s <= t),
the solution of the mild equation (2.101) (equivalently (2.102): the equation restarted at s from B(X_s) f_j).

Payoffs are G(x) = sum_i g_i(x_i) e_i with g_i a call (x - K_i)^+ or a smooth bounded function a_i tanh(gain (x - K_i)).
Then V_i(t, x) = exp(-r_i tau) E[g_i(X^i_T) | X^i_t = x_i] depends on x_i only, phi_t = D_xV(t, X_t) is diagonal and
    Z_s f_j = sqrt(lam_j) E[g_j'(X^j_T) X^j_T | F_s] e_j       (Clark-Ocone integrand, Eq. (2.96)),
so that the key identity (2.98) reads phi_jj sqrt(lam_j) x_j = exp(-r_j tau) z_j with z_j = sqrt(lam_j) E[g_j' X_T^j | F_s].
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

from src.black_scholes import bs_call, bs_call_delta


def gh_nodes(n_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Probabilists' Gauss-Hermite rule for the standard normal law."""
    z, w = np.polynomial.hermite_e.hermegauss(n_nodes)
    return z, w / np.sqrt(2.0 * np.pi)


def payoff(x: np.ndarray, pay: dict) -> np.ndarray:
    """Coordinatewise payoff g_i(x_i): call (x - K)^+ or smooth a tanh(gain (x - K)); shape (..., N)."""
    smooth = pay["amp"] * np.tanh(pay["gain"] * (x - pay["strike"]))
    return np.where(pay["is_call"], np.maximum(x - pay["strike"], 0.0), smooth)


def payoff_derivative(x: np.ndarray, pay: dict) -> np.ndarray:
    """g_i'(x_i): indicator 1{x > K} for calls (a.e.), a gain sech^2 for the smooth coordinates."""
    smooth = pay["amp"] * pay["gain"] * (1.0 - np.tanh(pay["gain"] * (x - pay["strike"])) ** 2)
    return np.where(pay["is_call"], (x > pay["strike"]).astype(float), smooth)


def _terminal_points(x: np.ndarray, tau: float, mkt: dict, nodes: np.ndarray) -> np.ndarray:
    """Lognormal flow points Y_i = x_i exp((r_i - lam_i/2) tau + sqrt(lam_i tau) z_q), shape (..., Q, N)."""
    lam, r = mkt["lam"], mkt["r"]
    return x[..., None, :] * np.exp((r - 0.5 * lam) * tau + np.sqrt(lam * tau) * nodes[:, None])


def price(x: np.ndarray, tau: float, mkt: dict, pay: dict, n_nodes: int = 48) -> np.ndarray:
    """V_i(t, x) = exp(-r_i tau) E[g_i(X^i_T)] (Eq. (2.94)): Black-Scholes for calls, Gauss-Hermite otherwise."""
    z, w = gh_nodes(n_nodes)
    smooth = np.exp(-mkt["r"] * tau) * np.einsum("q,...qn->...n", w, payoff(_terminal_points(x, tau, mkt, z), pay))
    call = bs_call(x, pay["strike"], mkt["r"], np.sqrt(mkt["lam"]), tau)
    return np.where(pay["is_call"], call, smooth)


def delta(x: np.ndarray, tau: float, mkt: dict, pay: dict, n_nodes: int = 48) -> np.ndarray:
    """Diagonal entries phi_ii = dV_i/dx_i. Calls: Phi(d1) (Eq. (4.91)); smooth g_i: the likelihood-ratio form
    exp(-r tau) E[g_i(Y) z] / (x sqrt(lam tau)), which does not differentiate the payoff."""
    z, w = gh_nodes(n_nodes)
    lam, r = mkt["lam"], mkt["r"]
    g = payoff(_terminal_points(x, tau, mkt, z), pay)
    smooth = np.exp(-r * tau) * np.einsum("q,q,...qn->...n", w, z, g) / (x * np.sqrt(lam * tau))
    call = bs_call_delta(x, pay["strike"], r, np.sqrt(lam), tau)
    return np.where(pay["is_call"], call, smooth)


def delta_pathwise(x: np.ndarray, tau: float, mkt: dict, pay: dict, n_nodes: int = 48) -> np.ndarray:
    """dV_i/dx_i = exp(-r tau) E[g_i'(Y) Y / x] (differentiating the payoff; coincides with ``delta`` by Gaussian
    integration by parts)."""
    z, w = gh_nodes(n_nodes)
    y = _terminal_points(x, tau, mkt, z)
    return np.exp(-mkt["r"] * tau) * np.einsum("q,...qn->...n", w, payoff_derivative(y, pay) * y) / x


def z_integrand(x: np.ndarray, tau: float, mkt: dict, pay: dict, n_nodes: int = 48) -> np.ndarray:
    """z_j(s, x) = sqrt(lam_j) E[g_j'(X^j_T) X^j_T | X_s = x]: Z_s f_j = z_j e_j (Eq. (2.96)).

    Calls: E[X_T 1{X_T > K}] = x exp(r tau) Phi(d1) (lognormal partial moment, d1 computed here from the law of X_T)."""
    z, w = gh_nodes(n_nodes)
    lam, r = mkt["lam"], mkt["r"]
    y = _terminal_points(x, tau, mkt, z)
    smooth = np.einsum("q,...qn->...n", w, payoff_derivative(y, pay) * y)
    sd = np.sqrt(lam * tau)
    d1 = (np.log(x / pay["strike"]) + (r + 0.5 * lam) * tau) / sd
    call = x * np.exp(r * tau) * norm.cdf(d1)
    return np.sqrt(lam) * np.where(pay["is_call"], call, smooth)


def key_identity_residual(x: np.ndarray, tau: float, mkt: dict, pay: dict) -> np.ndarray:
    """phi_s B(X_s) f_j - S(s - T) Z_s f_j (Eq. (2.98)) for every ONB direction j: array (..., j, i) of the i-th
    component; phi is diagonal, so B f_j = sqrt(lam_j) x_j e_j gives phi B f_j = phi_jj sqrt(lam_j) x_j e_j."""
    lhs = delta(x, tau, mkt, pay) * np.sqrt(mkt["lam"]) * x
    rhs = np.exp(-mkt["r"] * tau) * z_integrand(x, tau, mkt, pay)
    return lhs - rhs


def bank_account_position(h: np.ndarray, t: float, mkt: dict, v: np.ndarray, phi_x: np.ndarray) -> np.ndarray:
    """theta_t h = <h, B_t> / |B_t|^2 (V_t - phi_t X_t) (Eq. (2.106)); h: (N,), v and phi_x: (..., N)."""
    b = np.exp(mkt["r"] * t) * mkt["e"]
    return (h @ b) / (b @ b) * (v - phi_x)


def simulate_terminal(db: np.ndarray, x0: np.ndarray, mkt: dict, dt: float, scheme: str) -> np.ndarray:
    """X_T from Brownian increments db (P, m, N): 'exact' lognormal step, 'euler' exponential Euler
    X <- S(dt)(X + B(X) dW) or 'milstein' (adds the Ito correction lam (dB^2 - dt)/2)."""
    return restart_flow(db, np.broadcast_to(x0, db.shape[:1] + db.shape[2:]), mkt, dt, scheme)


def restart_flow(db: np.ndarray, y0: np.ndarray, mkt: dict, dt: float, scheme: str) -> np.ndarray:
    """Solution at T of the mild equation (2.99) restarted at s from y0 (P, N) with the increments db (P, m, N).
    The equation is linear and diagonal, so component j of the solution started from B(X_s) f_j = sqrt(lam_j) X^j_s e_j
    only involves the noise B^j; the other components remain zero."""
    lam, r = mkt["lam"], mkt["r"]
    sig = np.sqrt(lam)
    y = np.array(y0, dtype=float)
    for k in range(db.shape[1]):
        d = db[:, k, :]
        if scheme == "exact":
            y = y * np.exp((r - 0.5 * lam) * dt + sig * d)
        elif scheme == "euler":
            y = np.exp(r * dt) * y * (1.0 + sig * d)
        elif scheme == "milstein":
            y = np.exp(r * dt) * y * (1.0 + sig * d + 0.5 * lam * (d**2 - dt))
        else:
            raise ValueError(scheme)
    return y


def flow_identity_error(x_s: np.ndarray, db: np.ndarray, mkt: dict, dt: float, scheme: str) -> float:
    """Relative L2(Omega;H) error of the flow identity (2.102): restart from B(X_s) f_j versus the closed form
    D_s X_T(f_j) = sqrt(lam_j) X^j_T e_j (X_T from the exact lognormal flow on the same increments)."""
    sig = np.sqrt(mkt["lam"])
    closed = sig * simulate_terminal(db, x_s, mkt, dt, "exact")
    restart = restart_flow(db, sig * x_s, mkt, dt, scheme)
    return float(np.sqrt(np.mean((restart - closed) ** 2) / np.mean(closed**2)))


def cameron_martin_error(x_s: np.ndarray, db: np.ndarray, mkt: dict, dt: float, window: int, eps: float) -> float:
    """Relative error of the pathwise derivative of X_T along the Cameron-Martin shift eps u 1_[s, s+h], h = window dt,
    u = f_j (all j at once): (X_T(+eps) - X_T(-eps)) / (2 eps h) versus D_s X_T(f_j) = sqrt(lam_j) X^j_T."""
    out = []
    for sign in (1.0, -1.0):
        shifted = db.copy()
        shifted[:, :window, :] += sign * eps * dt
        out.append(simulate_terminal(shifted, x_s, mkt, dt, "exact"))
    fd = (out[0] - out[1]) / (2.0 * eps * window * dt)
    closed = np.sqrt(mkt["lam"]) * simulate_terminal(db, x_s, mkt, dt, "exact")
    return float(np.sqrt(np.mean((fd - closed) ** 2) / np.mean(closed**2)))


def regress_z(s: float, j: int, mkt: dict, pay: dict, n_paths: int, steps: int, rng: np.random.Generator,
              maturity: float, degree: int = 5, n_test: int = 15) -> dict:
    """Monte Carlo estimate of Z_s f_j (component j) by regressing the pathwise Malliavin derivative
    D_s G(X_T)(f_j) = g_j'(X^j_T) Y^j_T on a polynomial in X^j_s, where Y is the restarted mild solution (2.102)
    (exponential Milstein scheme); compared with the closed form ``z_integrand``.
    Returns the largest z-score of fit - closed form over test points, the relative L2 error and the test grid
    with the fitted and closed-form values."""
    sig = np.sqrt(mkt["lam"][j])
    dt = (maturity - s) / steps
    x_s = mkt["x0"][j] * np.exp((mkt["r"][j] - 0.5 * mkt["lam"][j]) * s + sig * np.sqrt(s) * rng.standard_normal(n_paths))
    db = np.sqrt(dt) * rng.standard_normal((n_paths, steps, 1))
    sub = {"lam": mkt["lam"][j:j + 1], "r": mkt["r"][j:j + 1], "x0": mkt["x0"][j:j + 1]}
    xt = restart_flow(db, x_s[:, None], sub, dt, "exact")[:, 0]
    yt = restart_flow(db, sig * x_s[:, None], sub, dt, "milstein")[:, 0]
    sub_pay = {k: v[j:j + 1] for k, v in pay.items()}
    pathwise = payoff_derivative(xt[:, None], sub_pay)[:, 0] * yt
    mu, sd = x_s.mean(), x_s.std()
    basis = np.vander((x_s - mu) / sd, degree + 1)
    coef, *_ = np.linalg.lstsq(basis, pathwise, rcond=None)
    resid = pathwise - basis @ coef
    cov = np.linalg.inv(basis.T @ basis) * resid.var(ddof=degree + 1)
    grid = np.quantile(x_s, np.linspace(0.05, 0.95, n_test))
    bt = np.vander((grid - mu) / sd, degree + 1)
    fit = bt @ coef
    se = np.sqrt(np.einsum("ij,jk,ik->i", bt, cov, bt))
    full = np.tile(mkt["x0"], (n_test, 1))
    full[:, j] = grid
    closed = z_integrand(full, maturity - s, mkt, pay)[:, j]
    return {"max_z": float(np.max(np.abs(fit - closed) / se)),
            "rel_l2": float(np.sqrt(np.mean((fit - closed) ** 2) / np.mean(closed**2))),
            "grid": grid, "fit": fit, "closed": closed}


def simulate_mild(mkt: dict, pay: dict, steps: int, n_paths: int, rng: np.random.Generator, maturity: float,
                  batch: int, record_steps: tuple[int, ...] = ()) -> dict:
    """Discrete mild portfolio (2.105): P_{k+1} = S(dt) (P_k + phi_k B(X_k) dW_k), P_0 = V_0, with phi_k = D_xV(t_k, X_k)
    (diagonal) and exact lognormal paths, compared with V(t_k, X_k) at every date.

    Returns the terminal error P_T - G(X_T) (n_paths, N), the root-mean-square H-norm error per date, the running
    maximum of |V - phi X - theta B| for the bank-account position (2.106), the martingale samples
    S(-t_k) V(t_k, X_k) for ``record_steps`` (index == steps means t = T) and V_0.
    """
    lam, r, e = mkt["lam"], mkt["r"], mkt["e"]
    sig = np.sqrt(lam)
    dt = maturity / steps
    n = lam.size
    v0 = price(mkt["x0"], maturity, mkt, pay)
    terminal = np.empty((n_paths, n))
    sumsq = np.zeros(steps + 1)
    res_theta = 0.0
    rec = {k: np.empty((n_paths, n)) for k in record_steps}
    for lo in range(0, n_paths, batch):
        nb = min(batch, n_paths - lo)
        x = np.tile(mkt["x0"], (nb, 1))
        pf = np.tile(v0, (nb, 1))
        for k in range(steps):
            t = k * dt
            v = price(x, maturity - t, mkt, pay)
            phi = delta(x, maturity - t, mkt, pay)
            sumsq[k] += np.sum((pf - v) ** 2)
            b_t = np.exp(r * t) * e
            theta_b = bank_account_position(b_t, t, mkt, v, phi * x)
            res_theta = max(res_theta, float(np.abs(v - phi * x - theta_b).max()))
            if k in rec:
                rec[k][lo:lo + nb] = np.exp(-r * t) * v
            db = np.sqrt(dt) * rng.standard_normal((nb, n))
            pf = np.exp(r * dt) * (pf + phi * x * sig * db)
            x = x * np.exp((r - 0.5 * lam) * dt + sig * db)
        gt = payoff(x, pay)
        terminal[lo:lo + nb] = pf - gt
        sumsq[steps] += np.sum(terminal[lo:lo + nb] ** 2)
        if steps in rec:
            rec[steps][lo:lo + nb] = np.exp(-r * maturity) * gt
    return {"terminal_error": terminal, "rms_by_step": np.sqrt(sumsq / n_paths), "theta_residual": res_theta,
            "martingale": rec, "v0": v0}
