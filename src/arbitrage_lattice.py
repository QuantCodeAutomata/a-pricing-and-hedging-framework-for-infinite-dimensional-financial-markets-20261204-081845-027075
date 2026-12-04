"""No-arbitrage in the Hilbert-lattice order (Section 3.1, Proposition 3.1, Corollary 3.2, (3.1), (3.6), Q-order (4.83)).

H = R^N with the orthonormal basis {e_i}; ``x <= y`` iff ``<x, e_i> <= <y, e_i>`` for all i (Q-order (4.83)); the positive
cone is H_+ = {x : x_i >= 0 for all i}.  Arrays carry the coordinate axis last.

Market under Q: ``X^i_t = x_i exp((r_i - lam_i/2) t + sqrt(lam_i) B^i_t)``, bank account ``B_t = S(t) e`` with
``S(t) = exp(tA)``, ``A = diag(r)``.  A self-financing portfolio (operator-valued position ``phi_t`` in X and bank position
``theta_t``) has ``V_t = phi_t X_t + theta_t B_t``, ``dV = phi dX + theta dB`` and, for ``phi_t`` commuting with A,
the discounted value ``S(-t) V_t = int_0^t phi_s dY_s`` with ``Y = S(-t) X`` a Q-martingale.  The discrete portfolios use
left-point positions and the exact lognormal increments of ``Y``: ``S(-t_n) V_{t_n} = sum_{k<n} phi_{t_k} (Y_{t_{k+1}} - Y_{t_k})``
is an exact discrete martingale transform, hence ``E[V_T] = 0`` holds exactly in expectation (3.6).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.stats import beta, norm

from src import config
from src.black_scholes import bs_call_delta


# ------------------------------------------------------------------ order structure
def leq(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Q-order (4.83): x <= y iff x_i <= y_i for all coordinates i."""
    return np.all(np.asarray(x) <= np.asarray(y), axis=-1)


def lattice_sup(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least upper bound x v y of the lattice H, taken coordinatewise."""
    return np.maximum(x, y)


def lattice_inf(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Greatest lower bound x ^ y of the lattice H, taken coordinatewise."""
    return np.minimum(x, y)


def in_cone(v: np.ndarray) -> np.ndarray:
    """Membership in the positive cone H_+ = {v >= 0} (all coordinates nonnegative)."""
    return np.all(np.asarray(v) >= 0.0, axis=-1)


def in_cone_nonzero(v: np.ndarray) -> np.ndarray:
    """Membership in H_+ \\ {0}: all coordinates >= 0 and at least one coordinate > 0."""
    v = np.asarray(v)
    return np.all(v >= 0.0, axis=-1) & np.any(v > 0.0, axis=-1)


def arbitrage_event(v0: np.ndarray, vt: np.ndarray) -> np.ndarray:
    """Indicator of the event {V_T in H_+ \\ {0}} on the paths of a portfolio with V_0 = 0 (3.1)."""
    return np.all(np.asarray(v0) == 0.0) & in_cone_nonzero(vt)


def clopper_pearson(k: int, n: int, z: float = config.MC_Z) -> tuple[float, float]:
    """Two-sided Clopper-Pearson interval of a binomial proportion with k successes in n trials; the level is
    that of a ``z``-standard-error band of a normal statistic."""
    alpha = 2.0 * norm.sf(z)
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


# ------------------------------------------------------------------ portfolios
def make_portfolio(rng: np.random.Generator, kind: str, n: int, n_steps: int, dense: bool) -> dict:
    """Random bounded operator-valued position of the given ``kind``; ``dense=False`` restricts the position to
    diagonal operators (the commutant of a non-constant diagonal A)."""
    def mat(scale: float = 1.0) -> np.ndarray:
        m = rng.normal(0.0, scale, size=(n, n))
        return m if dense else np.diag(np.diag(m))

    if kind == "zero":
        return {"kind": kind}
    if kind == "buy_hold":
        return {"kind": kind, "mat": mat()}
    if kind == "tanh_col":
        return {"kind": kind, "mat": mat(), "gain": rng.uniform(0.5, 3.0, n), "centre": rng.uniform(0.7, 1.3, n)}
    if kind == "tanh_row":
        return {"kind": kind, "mat": mat(), "weights": rng.normal(0.0, 1.0, (n, n)) / np.sqrt(n), "centre": rng.normal(0.0, 1.0, n)}
    if kind == "piecewise":
        cuts = np.sort(rng.choice(np.arange(1, n_steps), size=min(3, n_steps - 1), replace=False))
        pieces = [mat() for _ in range(cuts.size + 1)]
        return {"kind": kind, "mats": np.stack([pieces[int(np.searchsorted(cuts, k, side="right"))] for k in range(n_steps)])}
    if kind == "delta":
        return {"kind": kind, "amp": rng.normal(0.0, 1.0, n), "moneyness": rng.uniform(0.8, 1.2, n)}
    raise ValueError(f"unknown portfolio kind: {kind}")


def phi_matrix(spec: dict, step: int, x: np.ndarray, x0: np.ndarray, r: np.ndarray, vol: np.ndarray, horizon: float,
               n_steps: int) -> np.ndarray:
    """Position operator phi_{t_k}(X_{t_k}) as (paths, N, N) matrices (reference implementation of ``gain_increment``)."""
    paths, n = x.shape
    kind = spec["kind"]
    if kind == "zero":
        return np.zeros((paths, n, n))
    if kind == "buy_hold":
        return np.broadcast_to(spec["mat"], (paths, n, n)).copy()
    if kind == "tanh_col":
        return spec["mat"][None] * np.tanh(spec["gain"] * (x - spec["centre"]))[:, None, :]
    if kind == "tanh_row":
        return spec["mat"][None] * np.tanh(x @ spec["weights"].T + spec["centre"])[:, :, None]
    if kind == "piecewise":
        return np.broadcast_to(spec["mats"][step], (paths, n, n)).copy()
    tau = horizon * (1.0 - step / n_steps)
    delta = spec["amp"] * bs_call_delta(x, spec["moneyness"] * x0, r, vol, tau)
    return delta[:, :, None] * np.eye(n)[None]


def gain_increment(spec: dict, step: int, x: np.ndarray, dy: np.ndarray, x0: np.ndarray, r: np.ndarray, vol: np.ndarray,
                   horizon: float, n_steps: int) -> np.ndarray:
    """phi_{t_k}(X_{t_k}) (Y_{t_{k+1}} - Y_{t_k}) for all paths, without forming the (paths, N, N) matrices."""
    kind = spec["kind"]
    if kind == "zero":
        return np.zeros_like(dy)
    if kind == "buy_hold":
        return dy @ spec["mat"].T
    if kind == "tanh_col":
        return (np.tanh(spec["gain"] * (x - spec["centre"])) * dy) @ spec["mat"].T
    if kind == "tanh_row":
        return np.tanh(x @ spec["weights"].T + spec["centre"]) * (dy @ spec["mat"].T)
    if kind == "piecewise":
        return dy @ spec["mats"][step].T
    tau = horizon * (1.0 - step / n_steps)
    return spec["amp"] * bs_call_delta(x, spec["moneyness"] * x0, r, vol, tau) * dy


def initial_bank_value(spec: dict, x0: np.ndarray, r: np.ndarray, vol: np.ndarray, horizon: float, n_steps: int) -> np.ndarray:
    """theta_0 B_0 = V_0 - phi_0 X_0 = -phi_0 X_0 (V_0 = 0): the self-financing initial bank holding."""
    phi0 = phi_matrix(spec, 0, x0[None], x0, r, vol, horizon, n_steps)[0]
    return -phi0 @ x0


def discounted_state(rng: np.random.Generator, n_paths: int, n_steps: int, horizon: float, x0: np.ndarray,
                     lam: np.ndarray) -> np.ndarray:
    """Exact samples of Y_t = S(-t) X_t = x exp(-lam t/2 + sqrt(lam) B_t) (Q-martingale) on a regular grid,
    shape (paths, n_steps + 1, N)."""
    dt = horizon / n_steps
    b = np.zeros((n_paths, n_steps + 1, x0.size))
    b[:, 1:, :] = np.cumsum(rng.standard_normal((n_paths, n_steps, x0.size)) * np.sqrt(dt), axis=1)
    t = np.linspace(0.0, horizon, n_steps + 1)[None, :, None]
    return x0 * np.exp(-0.5 * lam * t + np.sqrt(lam) * b)


def terminal_values(spec: dict, y: np.ndarray, x0: np.ndarray, r: np.ndarray, lam: np.ndarray, horizon: float,
                    strata: tuple[int, int] | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    """V_T = S(T) sum_k phi_{t_k} (Y_{t_{k+1}} - Y_{t_k}) on the paths ``y`` (paths, steps + 1, N).

    With ``strata = (s, t)`` (grid indices, s < t) also returns S(-t)V_t - S(-s)V_s = sum_{s <= k < t} phi_{t_k} dY_k."""
    n_steps, vol = y.shape[1] - 1, np.sqrt(lam)
    t_grid = np.linspace(0.0, horizon, n_steps + 1)
    total = np.zeros((y.shape[0], y.shape[2]))
    inc = None if strata is None else np.zeros_like(total)
    for k in range(n_steps):
        x = y[:, k, :] * np.exp(r * t_grid[k])
        g = gain_increment(spec, k, x, y[:, k + 1, :] - y[:, k, :], x0, r, vol, horizon, n_steps)
        total += g
        if strata is not None and strata[0] <= k < strata[1]:
            inc += g
    return np.exp(r * horizon) * total, inc


def evaluate_family(rng: np.random.Generator, market: dict[str, np.ndarray], specs: list[dict], n_paths: int,
                    n_steps: int, horizon: float, chunk: int, n_strata: int) -> dict[str, np.ndarray]:
    """Terminal statistics of the portfolios ``specs`` on shared Q-paths, accumulated chunk by chunk.

    Per portfolio: path count, sum and sum of squares of V_T (per coordinate), counts of the events {V_T in H_+} and
    {V_T in H_+ \\ {0}}, sums of the positive and negative parts, and, for the first ``n_strata`` portfolios, the
    discounted increment S(-T)V_T - S(-T/2)V_{T/2} with the conditioning features Y^1_{T/2}, Y^N_{T/2}
    (arrays ``strata_inc`` (n_strata, paths, N) and ``strata_feature`` (paths, 2))."""
    lam, r, x0 = market["lam"], market["r"], market["x0"]
    n, p = x0.size, len(specs)
    out = {"n": 0, "sum": np.zeros((p, n)), "sumsq": np.zeros((p, n)), "n_cone": np.zeros(p, dtype=int),
           "n_cone_nonzero": np.zeros(p, dtype=int), "sum_pos": np.zeros((p, n)), "sum_neg": np.zeros((p, n))}
    inc_store: list[list[np.ndarray]] = [[] for _ in range(n_strata)]
    feature_store: list[np.ndarray] = []
    window = (n_steps // 2, n_steps)
    for start in range(0, n_paths, chunk):
        size = min(chunk, n_paths - start)
        y = discounted_state(rng, size, n_steps, horizon, x0, lam)
        out["n"] += size
        feature_store.append(y[:, window[0], [0, -1]])
        for j, spec in enumerate(specs):
            v, inc = terminal_values(spec, y, x0, r, lam, horizon, window if j < n_strata else None)
            out["sum"][j] += v.sum(axis=0)
            out["sumsq"][j] += (v**2).sum(axis=0)
            out["n_cone"][j] += int(in_cone(v).sum())
            out["n_cone_nonzero"][j] += int(in_cone_nonzero(v).sum())
            out["sum_pos"][j] += np.maximum(v, 0.0).sum(axis=0)
            out["sum_neg"][j] += np.maximum(-v, 0.0).sum(axis=0)
            if j < n_strata:
                inc_store[j].append(inc)
    out["strata_inc"] = np.stack([np.concatenate(s) for s in inc_store]) if n_strata else np.zeros((0, 0, n))
    out["strata_feature"] = np.concatenate(feature_store)
    return out


# ------------------------------------------------------------------ mechanism: drift outside the range of B(x)
def noise_matrix(x: np.ndarray, b: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    """B(x) = sum_k <x, b_k> Gamma_k as (paths, N, M) matrices for the states ``x`` (paths, N)."""
    return np.einsum("pk,kij->pij", x @ b.T, gamma)


def kernel_projector(bmat: np.ndarray, rtol: float = 1e-10) -> np.ndarray:
    """Orthogonal projector onto ker B(x)^* = range(B(x))^perp, I - U_r U_r^T with the left singular vectors U_r of the
    nonzero singular values (SVD), for a batch of (N, M) matrices."""
    u, s, _ = np.linalg.svd(bmat, full_matrices=False)
    keep = s > rtol * s.max(axis=-1, keepdims=True)
    u = u * keep[:, None, :]
    return np.eye(bmat.shape[1])[None] - u @ np.swapaxes(u, 1, 2)


def mechanism_paths(rng: np.random.Generator, market: dict[str, np.ndarray], force, n_paths: int, n_steps: int,
                    horizon: float) -> dict[str, np.ndarray]:
    """Euler scheme of dX = (A X + F(X)) dt + B(X) dW and the discounted gain of phi_t = S(t) P_t F(X_t), where P_t is the
    projector onto ker B(X_t)^*: the functional phi_t acts on H through the inner product.
    Returns per path the drift part sum <phi_k, S(-t_k) F_k> dt, the stochastic part sum <phi_k, S(-t_k) B_k dW_k>
    (both discounted gains), the total gain sum <phi_k, Y_{t_{k+1}} - Y_{t_k}> from the discounted states Y = S(-t) X and
    the mean fraction ||P F|| / ||F||."""
    lam, r, x0 = market["lam"], market["r"], market["x0"]
    dt = horizon / n_steps
    x = np.tile(x0, (n_paths, 1))
    drift = np.zeros(n_paths)
    stoch = np.zeros(n_paths)
    frac = np.zeros(n_paths)
    gain = np.zeros(n_paths)
    for k in range(n_steps):
        t = k * dt
        bmat = noise_matrix(x, market["b"], market["Gamma"])
        f = force(x)
        pf = np.einsum("pij,pj->pi", kernel_projector(bmat), f)
        phi = np.exp(r * t) * pf
        dw = rng.standard_normal((n_paths, lam.size)) * np.sqrt(lam * dt)
        bdw = np.einsum("pij,pj->pi", bmat, dw)
        drift += np.sum(phi * np.exp(-r * t) * f, axis=1) * dt
        stoch += np.sum(phi * np.exp(-r * t) * bdw, axis=1)
        frac += np.linalg.norm(pf, axis=1) / np.maximum(np.linalg.norm(f, axis=1), 1e-300) / n_steps
        x_new = x + (r * x + f) * dt + bdw
        gain += np.sum(phi * (np.exp(-r * (t + dt)) * x_new - np.exp(-r * t) * x), axis=1)
        x = x_new
    return {"drift": drift, "stoch": stoch, "gain": gain, "fraction": frac}


def force_outside_range(x: np.ndarray, weights: np.ndarray, eps: float) -> np.ndarray:
    """F(x) = eps diag(w) x, a drift perturbation with a generic component outside range B(x) when M < N."""
    return eps * weights * x


def force_in_range(x: np.ndarray, b: np.ndarray, gamma: np.ndarray, v: np.ndarray) -> np.ndarray:
    """F(x) = B(x) v with v in U: a drift perturbation inside range B(x) (removable by a Girsanov shift)."""
    return np.einsum("pij,j->pi", noise_matrix(x, b, gamma), v)


# ------------------------------------------------------------------ range subtlety for compact volatility
def shift_norm_truncated(c: np.ndarray, s: np.ndarray, n_list: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Solutions theta^n = (c_i / s_i)_{i <= n} of the truncated equations B_n theta = F_n and, for each n, the
    pair (||theta^n||, residual ||B_n theta^n - F_n||)."""
    norms, res = [], []
    for n in n_list:
        theta = c[:n] / s[:n]
        norms.append(np.linalg.norm(theta))
        res.append(np.linalg.norm(s[:n] * theta - c[:n]))
    return np.array(norms), np.array(res)


def bounded_shift_residual(c: np.ndarray, s: np.ndarray, bound: float) -> float:
    """min ||diag(s) theta - c|| over ||theta|| <= bound (exact, via the Lagrange multiplier nu of the constraint:
    theta_i = s_i c_i / (s_i^2 + nu), residual_i = nu c_i / (s_i^2 + nu))."""
    if np.linalg.norm(c / s) <= bound:
        return 0.0
    g = lambda lognu: np.linalg.norm(s * c / (s**2 + np.exp(lognu))) - bound
    nu = np.exp(brentq(g, -60.0, 60.0, xtol=1e-14))
    return float(np.linalg.norm(nu * c / (s**2 + nu)))


def tail_floor(c: np.ndarray, s: np.ndarray, bound: float) -> tuple[int, float]:
    """(n_C, sqrt(sum_{i > n_C} c_i^2)) with n_C the largest n such that ||(c_i/s_i)_{i<=n}|| <= bound."""
    cum = np.cumsum((c / s)**2)
    n_c = int(np.searchsorted(cum, bound**2, side="right"))
    return n_c, float(np.sqrt(np.sum(c[n_c:]**2)))
