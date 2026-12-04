"""Segmented markets in H = R^2: pricing and replication of two-market claims (Section 4.3, Eqs. (4.112)-(4.131)).

H = H_1 + H_2 with ONB {e_1, e_2}; A e_i = r_i e_i, S(t) = exp(tA), bank accounts B^i_t = exp(r_i t) and
B_t = S(t)(e_1 + e_2) (4.112). Under Q (4.113): dX^i = r_i X^i dt + sigma_i X^i dW^i with independent Brownian motions,
so B(x) u = diag(sigma_1 x_1, sigma_2 x_2) u for U0 = R^2 and
    Tr_{B(x)} D^2 V = sum_k sigma_k^2 x_k^2 d^2V/dx_k^2   (componentwise in e_1, e_2), cf. (2.14), (4.125).

A claim is G(x) = G_1(x) e_1 + G_2(x) e_2 (4.117); each component is a sum of terms coef * psi_eps(a1 x_1 + a2 x_2 - k) with the
smoothed call psi_eps(y) = eps log(1 + exp(y / eps)) (eps -> 0: the call (y)^+). The smoothing makes V of class C^{1,2}
up to maturity, which the replication construction needs; eps = 0 is used for exact price comparisons only.
V_i(t, x) = exp(-r_i (T - t)) E^Q[G_i(X_T) | X_t = x] (4.122) is evaluated by a 2-D tensor Gauss-Hermite rule; since
X_T^i = x_i L_i is linear in x_i, delta, Hessian and time derivative follow from the analytic derivative of the integrand.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import QuantLib as ql
import sympy as sp
from scipy.stats import norm

from src.black_scholes import bs_call, bs_call_delta, bs_call_gamma, bs_call_theta
from src.replication import bank_account, theta_projection


def smooth_call(y: np.ndarray, eps: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """psi_eps(y), psi_eps'(y) (logistic) and psi_eps''(y); eps = 0 gives (y)^+ with derivatives set to NaN."""
    if eps == 0.0:
        return np.maximum(y, 0.0), np.full_like(y, np.nan), np.full_like(y, np.nan)
    u = y / eps
    s = 0.5 * (1.0 + np.tanh(0.5 * u))
    return eps * np.logaddexp(0.0, u), s, s * (1.0 - s) / eps


def claim_terms(claim: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Terms (coef (2,K), direction (2,K,2), shift (2,K)) of G_1 = (x1-K1)^+ + c (x2-K2)^+ and G_2 = (x1-x2-K3)^+ (4.117)."""
    coef = np.array([[1.0, claim["c"]], [1.0, 0.0]])
    direction = np.array([[[1.0, 0.0], [0.0, 1.0]], [[1.0, -1.0], [0.0, 0.0]]])
    shift = np.array([[claim["k1"], claim["k2"]], [claim["k3"], 0.0]])
    return coef, direction, shift


def gh_grid(n_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Tensor probabilists' Gauss-Hermite rule on R^2: points (n^2, 2) and weights (n^2,) for the standard normal law."""
    z, w = np.polynomial.hermite_e.hermegauss(n_nodes)
    w = w / np.sqrt(2.0 * np.pi)
    z1, z2 = np.meshgrid(z, z, indexing="ij")
    return np.stack([z1.ravel(), z2.ravel()], axis=1), np.outer(w, w).ravel()


def _flow(x: np.ndarray, tau: float, mkt: dict, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lognormal factors L (Q, 2) and terminal points y = x L, shape (P, Q, 2), of the exact flow of (4.113)."""
    r, s = mkt["r"], mkt["sigma"]
    lf = np.exp((r - 0.5 * s**2) * tau + s * np.sqrt(tau) * z)
    return lf, x[:, None, :] * lf[None]


def price_value(x: np.ndarray, tau: float, mkt: dict, claim: dict, grid: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """V(t, x) (P, 2) of (4.122) by Gauss-Hermite quadrature (works for eps = 0 as well)."""
    z, w = grid
    coef, direction, shift = claim_terms(claim)
    _, y = _flow(x, tau, mkt, z)
    u = np.einsum("akj,pqj->paqk", direction, y) - shift[None, :, None, :]
    g = np.sum(coef[None, :, None, :] * smooth_call(u, claim["eps"])[0], axis=-1)
    return np.exp(-mkt["r"] * tau) * np.einsum("q,paq->pa", w, g)


def price_and_greeks(x: np.ndarray, tau: float, mkt: dict, claim: dict, grid: tuple[np.ndarray, np.ndarray],
                     chunk: int = 400) -> dict[str, np.ndarray]:
    """V (P,2), D_xV (P,2,2) = (4.124), D^2_xV (P,2,2,2), d_tV (P,2) and Tr_{B(x)} D^2_xV (P,2) at time to maturity tau > 0.

    Derivatives differentiate the integrand: dG/dy_j = sum_k coef psi' a_kj, d^2G/dy_j dy_l = sum_k coef psi'' a_kj a_kl,
    dy_j/dx_j = L_j, dy_j/dtau = y_j (r_j - sigma_j^2/2 + sigma_j z_j / (2 sqrt(tau))), d_tV = -dV/dtau.
    """
    z, w = grid
    coef, direction, shift = claim_terms(claim)
    r, s = mkt["r"], mkt["sigma"]
    disc = np.exp(-r * tau)
    out = {k: [] for k in ("V", "DV", "D2V", "dtV")}
    for lo in range(0, x.shape[0], chunk):
        lf, y = _flow(x[lo:lo + chunk], tau, mkt, z)
        u = np.einsum("akj,pqj->paqk", direction, y) - shift[None, :, None, :]
        val, d1, d2 = smooth_call(u, claim["eps"])
        cg = coef[None, :, None, :]
        gv = np.sum(cg * val, axis=-1)
        dg = np.einsum("paqk,akj->paqj", cg * d1, direction)
        ddg = np.einsum("paqk,akj,akl->paqjl", cg * d2, direction, direction)
        v = disc * np.einsum("q,paq->pa", w, gv)
        dy_dtau = y * ((r - 0.5 * s**2) + s * z / (2.0 * np.sqrt(tau)))
        out["V"].append(v)
        out["DV"].append(disc[None, :, None] * np.einsum("q,paqj,qj->paj", w, dg, lf))
        out["D2V"].append(disc[None, :, None, None] * np.einsum("q,paqjl,qj,ql->pajl", w, ddg, lf, lf))
        out["dtV"].append(r * v - disc * np.einsum("q,paqj,pqj->pa", w, dg, dy_dtau))
    res = {k: np.concatenate(v) for k, v in out.items()}
    res["trace"] = np.einsum("k,pakk->pa", s**2, res["D2V"] * (x[:, None, :, None] * x[:, None, None, :]))
    return res


def pde_residual(x: np.ndarray, mkt: dict, g: dict) -> np.ndarray:
    """d_tV + D_xV [A x] + 1/2 Tr_{B(x)} D^2_xV - A V (pricing equation (2.21), (4.125)-(4.128)), shape (P, 2)."""
    r = mkt["r"]
    return g["dtV"] + np.einsum("paj,pj->pa", g["DV"], r * x) + 0.5 * g["trace"] - r * g["V"]


def risk_terms(x: np.ndarray, g: dict) -> tuple[np.ndarray, np.ndarray]:
    """R_t = V - D_xV X and Q_t = d_tV + 1/2 Tr_{B(X_t)} D^2_xV (4.125)."""
    return g["V"] - np.einsum("paj,pj->pa", g["DV"], x), g["dtV"] + 0.5 * g["trace"]


def psi_matrix(rr: np.ndarray, qq: np.ndarray, t: float, r: np.ndarray) -> np.ndarray:
    """Bank-account operator Psi_t (4.127), shape (P, 2, 2), copied entrywise from the closed form for r_1 != r_2."""
    b1, b2 = np.exp(r[0] * t), np.exp(r[1] * t)
    d = r[0] - r[1]
    psi = np.empty(rr.shape[:1] + (2, 2))
    psi[:, :, 0] = (qq - r[1] * rr) / (d * b1)
    psi[:, :, 1] = (r[0] * rr - qq) / (d * b2)
    return psi


def market_positions(x: np.ndarray, t: float, mkt: dict, g: dict) -> dict[str, np.ndarray]:
    """Phi, Psi and the per-market bank-account units beta^1, beta^2 (4.129)-(4.130), both as psi_ii + cross terms and as
    the simplified (V_i - X^i d_{x_i} V_i) / B^i."""
    r = mkt["r"]
    rr, qq = risk_terms(x, g)
    psi = psi_matrix(rr, qq, t, r)
    phi, b = g["DV"], np.exp(r * t)
    beta_cross = np.stack([psi[:, 0, 0] + (phi[:, 0, 1] * x[:, 1] + psi[:, 0, 1] * b[1]) / b[0],
                           psi[:, 1, 1] + (phi[:, 1, 0] * x[:, 0] + psi[:, 1, 0] * b[0]) / b[1]], axis=1)
    beta_simple = np.stack([(g["V"][:, 0] - x[:, 0] * phi[:, 0, 0]) / b[0], (g["V"][:, 1] - x[:, 1] * phi[:, 1, 1]) / b[1]], axis=1)
    return {"R": rr, "Q": qq, "Psi": psi, "Phi": phi, "beta_cross": beta_cross, "beta_simple": beta_simple}


def account_vectors(t: float, mkt: dict) -> tuple[np.ndarray, np.ndarray]:
    """B_t = (exp(r_1 t), exp(r_2 t)) and A B_t."""
    return bank_account(t, mkt["r"])


def closed_form_hard_price(x: np.ndarray, tau: float, mkt: dict, claim: dict) -> np.ndarray:
    """Exact V(t, x) of the call claim (eps = 0) with k3 = 0: V_1 from two Black-Scholes legs (the second leg priced with
    r_2 and re-discounted with r_1), V_2 from the exchange-option (Margrabe-type) formula for independent BMs."""
    assert claim["k3"] == 0.0
    r, s = mkt["r"], mkt["sigma"]
    leg1 = bs_call(x[:, 0], claim["k1"], r[0], s[0], tau)
    leg2 = np.exp((r[1] - r[0]) * tau) * bs_call(x[:, 1], claim["k2"], r[1], s[1], tau)
    total = np.sqrt(np.sum(s**2) * tau)
    d_plus = (np.log(x[:, 0] * np.exp(r[0] * tau) / (x[:, 1] * np.exp(r[1] * tau))) + 0.5 * total**2) / total
    exchange = np.exp((r[0] - r[1]) * tau) * x[:, 0] * norm.cdf(d_plus) - x[:, 1] * norm.cdf(d_plus - total)
    return np.stack([leg1 + claim["c"] * leg2, exchange], axis=1)


def monte_carlo_price(x: np.ndarray, tau: float, mkt: dict, claim: dict, n_paths: int,
                      rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard error of exp(-r_i tau) G_i(X_T) conditionally on X_t = x (single state x of shape (2,))."""
    coef, direction, shift = claim_terms(claim)
    r, s = mkt["r"], mkt["sigma"]
    z = rng.standard_normal((n_paths, 2))
    y = x * np.exp((r - 0.5 * s**2) * tau + s * np.sqrt(tau) * z)
    u = np.einsum("akj,pj->pak", direction, y) - shift[None]
    g = np.exp(-r * tau) * np.sum(coef[None] * smooth_call(u, claim["eps"])[0], axis=-1)
    return g.mean(axis=0), g.std(axis=0, ddof=1) / np.sqrt(n_paths)


def fd_greeks(value: Callable[[np.ndarray, float], np.ndarray], x: np.ndarray, tau: float,
              rel: float = 1e-4) -> dict[str, np.ndarray]:
    """Central finite differences of a pricing function value(x, tau) -> (P, 2): D_xV (P,2,2), diagonal of D^2_xV
    (P,2,2) indexed (state, component, coordinate) and d_tV (P,2) = -dV/dtau."""
    p = x.shape[0]
    dv, d2 = np.empty((p, 2, 2)), np.empty((p, 2, 2))
    v0 = value(x, tau)
    for j in range(2):
        h = rel * x[:, j]
        up, dn = x.copy(), x.copy()
        up[:, j] += h
        dn[:, j] -= h
        vu, vd = value(up, tau), value(dn, tau)
        dv[:, :, j] = (vu - vd) / (2.0 * h[:, None])
        d2[:, :, j] = (vu - 2.0 * v0 + vd) / (h[:, None] ** 2)
    ht = rel * tau
    return {"DV": dv, "D2V_diag": d2, "dtV": -(value(x, tau + ht) - value(x, tau - ht)) / (2.0 * ht)}


def closed_form_greeks(x: np.ndarray, tau: float, mkt: dict, claim: dict) -> dict[str, np.ndarray]:
    """V, D_xV, D^2_xV, d_tV and Tr_{B(x)} D^2_xV of the call claim (eps = 0, k3 = 0) from Black-Scholes legs and the
    exchange-option formula: for V_2 = a x_1 Phi(d+) - x_2 Phi(d-), a = exp((r_1 - r_2) tau), s^2 = sigma_1^2 + sigma_2^2,
    S = s sqrt(tau): d_{x1} V_2 = a Phi(d+), d_{x2} V_2 = -Phi(d-), d_{x1x1} = a phi(d+)/(x_1 S), d_{x1x2} = -a phi(d+)/(x_2 S),
    d_{x2x2} = a x_1 phi(d+)/(x_2^2 S) and dV_2/dtau = (r_1 - r_2) a x_1 Phi(d+) + x_2 phi(d-) s^2/(2 S)."""
    r, sg = mkt["r"], mkt["sigma"]
    x1, x2 = x[:, 0], x[:, 1]
    k1, k2, c = claim["k1"], claim["k2"], claim["c"]
    a2 = np.exp((r[1] - r[0]) * tau)
    bs2 = bs_call(x2, k2, r[1], sg[1], tau)
    p = x.shape[0]
    dv, d2, v = np.zeros((p, 2, 2)), np.zeros((p, 2, 2, 2)), closed_form_hard_price(x, tau, mkt, claim)
    dv[:, 0, 0] = bs_call_delta(x1, k1, r[0], sg[0], tau)
    dv[:, 0, 1] = c * a2 * bs_call_delta(x2, k2, r[1], sg[1], tau)
    d2[:, 0, 0, 0] = bs_call_gamma(x1, k1, r[0], sg[0], tau)
    d2[:, 0, 1, 1] = c * a2 * bs_call_gamma(x2, k2, r[1], sg[1], tau)
    dt_v1 = bs_call_theta(x1, k1, r[0], sg[0], tau) + c * a2 * (bs_call_theta(x2, k2, r[1], sg[1], tau) - (r[1] - r[0]) * bs2)
    a, s2 = np.exp((r[0] - r[1]) * tau), np.sum(sg**2)
    total = np.sqrt(s2 * tau)
    d_plus = (np.log(a * x1 / x2) + 0.5 * total**2) / total
    d_minus = d_plus - total
    dv[:, 1, 0], dv[:, 1, 1] = a * norm.cdf(d_plus), -norm.cdf(d_minus)
    pdf = a * norm.pdf(d_plus)
    d2[:, 1, 0, 0], d2[:, 1, 0, 1] = pdf / (x1 * total), -pdf / (x2 * total)
    d2[:, 1, 1, 0], d2[:, 1, 1, 1] = d2[:, 1, 0, 1], pdf * x1 / (x2**2 * total)
    dtau_v2 = (r[0] - r[1]) * a * x1 * norm.cdf(d_plus) + x2 * norm.pdf(d_minus) * s2 / (2.0 * total)
    dt_v = np.stack([dt_v1, -dtau_v2], axis=1)
    trace = np.einsum("k,pakk->pa", sg**2, d2 * (x[:, None, :, None] * x[:, None, None, :]))
    return {"V": v, "DV": dv, "D2V": d2, "dtV": dt_v, "trace": trace}


def simulate_hedges(mkt: dict, claim: dict, steps: int, n_paths: int, maturity: float, rng: np.random.Generator,
                    batch: int, record_steps: tuple[int, ...] = ()) -> dict:
    """Discrete rebalancing along exact lognormal paths of (4.113) with the closed-form pricing function.

    Full two-market operator portfolio (4.128): P_{k+1} = P_k + Phi_k (X_{k+1} - X_k) + Psi_k (B_{k+1} - B_k), P_0 = V(0, x0).
    Market-1-only hedge of G_1: units d_{x1}V_1 of asset 1 and the bank account of market 1,
    P^1_{k+1} = exp(r_1 dt)(P^1_k - delta_k X^1_k) + delta_k X^1_{k+1}, P^1_0 = V_1(0, x0).
    Also returns per path the quadrature int_0^T exp(2 r_1 (T - s)) (d_{x2}V_1 sigma_2 X^2_s)^2 ds (left Riemann sum) and the
    largest pathwise violations of Psi B = R, Psi A B = Q, V = Phi X + Psi B, (4.129)-(4.131), (2.79) and the pricing equation.
    """
    r, sg, dt = mkt["r"], mkt["sigma"], maturity / steps
    err_full, err_one, quad_one = (np.empty((n_paths, 2)), np.empty(n_paths), np.empty(n_paths))
    sumsq = np.zeros(steps + 1)
    worst = {k: 0.0 for k in ("psi_b", "psi_ab", "portfolio", "beta_simplification", "market_decomposition", "admissibility",
                              "pde", "psi_vs_generic")}
    rec = {k: np.empty((n_paths, 2)) for k in record_steps}
    v0 = closed_form_greeks(mkt["x0"][None], maturity, mkt, claim)["V"][0]
    for lo in range(0, n_paths, batch):
        nb = min(batch, n_paths - lo)
        x = np.tile(mkt["x0"], (nb, 1))
        pf, pf1, integral = np.tile(v0, (nb, 1)), np.full(nb, v0[0]), np.zeros(nb)
        for k in range(steps):
            t = k * dt
            g = closed_form_greeks(x, maturity - t, mkt, claim)
            pos = market_positions(x, t, mkt, g)
            _update_residuals(worst, x, t, mkt, g, pos)
            sumsq[k] += np.sum((pf - g["V"]) ** 2)
            if k in rec:
                rec[k][lo:lo + nb] = np.exp(-r * t) * g["V"]
            phi, psi = pos["Phi"], pos["Psi"]
            integral += np.exp(2.0 * r[0] * (maturity - t)) * (g["DV"][:, 0, 1] * sg[1] * x[:, 1]) ** 2 * dt
            delta = g["DV"][:, 0, 0]
            z = rng.standard_normal((nb, 2))
            x_new = x * np.exp((r - 0.5 * sg**2) * dt + sg * np.sqrt(dt) * z)
            db = np.exp(r * (t + dt)) - np.exp(r * t)
            pf = pf + np.einsum("paj,pj->pa", phi, x_new - x) + np.einsum("paj,j->pa", psi, db)
            pf1 = np.exp(r[0] * dt) * (pf1 - delta * x[:, 0]) + delta * x_new[:, 0]
            x = x_new
        gt = _terminal_payoff(x, claim)
        err_full[lo:lo + nb], err_one[lo:lo + nb], quad_one[lo:lo + nb] = pf - gt, pf1 - gt[:, 0], integral
        sumsq[steps] += np.sum((pf - gt) ** 2)
        if steps in rec:
            rec[steps][lo:lo + nb] = np.exp(-r * maturity) * gt
    return {"error_full": err_full, "error_single": err_one, "quadrature": quad_one, "martingale": rec, "v0": v0,
            "rms_by_step": np.sqrt(sumsq / n_paths), "worst": worst}


def _terminal_payoff(x: np.ndarray, claim: dict) -> np.ndarray:
    """G(x) = ((x_1 - k1)^+ + c (x_2 - k2)^+) e_1 + (x_1 - x_2 - k3)^+ e_2 (4.117)."""
    return np.stack([np.maximum(x[:, 0] - claim["k1"], 0.0) + claim["c"] * np.maximum(x[:, 1] - claim["k2"], 0.0),
                     np.maximum(x[:, 0] - x[:, 1] - claim["k3"], 0.0)], axis=1)


def _update_residuals(worst: dict, x: np.ndarray, t: float, mkt: dict, g: dict, pos: dict) -> None:
    """Running maxima of the exact-identity residuals at the states x of time t."""
    r = mkt["r"]
    b, ab = account_vectors(t, mkt)
    psi, phi, rr, qq = pos["Psi"], pos["Phi"], pos["R"], pos["Q"]
    worst["psi_b"] = max(worst["psi_b"], float(np.abs(psi @ b - rr).max()))
    worst["psi_ab"] = max(worst["psi_ab"], float(np.abs(psi @ ab - qq).max()))
    worst["portfolio"] = max(worst["portfolio"], float(np.abs(np.einsum("paj,pj->pa", phi, x) + psi @ b - g["V"]).max()))
    worst["beta_simplification"] = max(worst["beta_simplification"], float(np.abs(pos["beta_cross"] - pos["beta_simple"]).max()))
    own = np.stack([phi[:, 0, 0] * x[:, 0] + pos["beta_simple"][:, 0] * b[0], phi[:, 1, 1] * x[:, 1] + pos["beta_simple"][:, 1] * b[1]], axis=1)
    worst["market_decomposition"] = max(worst["market_decomposition"], float(np.abs(own - g["V"]).max()))
    adm = np.einsum("paj,pj->pa", phi, r * x) + psi @ ab - r * g["V"]
    worst["admissibility"] = max(worst["admissibility"], float(np.abs(adm).max()))
    worst["pde"] = max(worst["pde"], float(np.abs(pde_residual(x, mkt, g)).max()))
    generic = theta_projection(b, ab, rr, qq)
    worst["psi_vs_generic"] = max(worst["psi_vs_generic"], float(np.abs(generic - psi).max()))


def quantlib_call(spot: float, strike: float, rate: float, vol: float, tau: float) -> float:
    """Price of the European call (spot - strike)^+ in the Black-Scholes model by QuantLib's AnalyticEuropeanEngine
    (Actual365Fixed, maturity tau years)."""
    today = ql.Date(15, 6, 2025)
    ql.Settings.instance().evaluationDate = today
    maturity = today + int(round(tau * 365))
    day_count = ql.Actual365Fixed()
    process = ql.BlackScholesProcess(
        ql.QuoteHandle(ql.SimpleQuote(spot)),
        ql.YieldTermStructureHandle(ql.FlatForward(today, rate, day_count)),
        ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, ql.NullCalendar(), vol, day_count)))
    option = ql.VanillaOption(ql.PlainVanillaPayoff(ql.Option.Call, strike), ql.EuropeanExercise(maturity))
    option.setPricingEngine(ql.AnalyticEuropeanEngine(process))
    return float(option.NPV())


def symbolic_psi_defect() -> int:
    """Number of entries of the symbolic solution of Psi B = R, Psi A B = Q (r_1 != r_2) that differ from the closed form
    (4.127); 0 means the formula is reproduced exactly."""
    r1, r2, b1, b2 = sp.symbols("r1 r2 B1 B2", positive=True)
    r_1, r_2, q_1, q_2 = sp.symbols("R1 R2 Q1 Q2")
    psi = sp.Matrix(2, 2, sp.symbols("p11 p12 p21 p22"))
    b, ab = sp.Matrix([b1, b2]), sp.Matrix([r1 * b1, r2 * b2])
    eqs = list(psi * b - sp.Matrix([r_1, r_2])) + list(psi * ab - sp.Matrix([q_1, q_2]))
    sol = sp.solve(eqs, list(psi), dict=True)[0]
    paper = sp.Matrix([[(q_1 - r2 * r_1) / ((r1 - r2) * b1), (r1 * r_1 - q_1) / ((r1 - r2) * b2)],
                       [(q_2 - r2 * r_2) / ((r1 - r2) * b1), (r1 * r_2 - q_2) / ((r1 - r2) * b2)]])
    return sum(int(sp.simplify(sol[s] - paper[i // 2, i % 2]) != 0) for i, s in enumerate(psi))
