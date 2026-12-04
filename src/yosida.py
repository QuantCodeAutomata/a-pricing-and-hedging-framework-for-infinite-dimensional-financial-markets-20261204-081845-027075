"""Yosida approximations of the translation group on L2(0, 2*pi) and the mild equation of Section 2.1.

H is the real Hilbert space L2(0, 2*pi).  A field f = sum_{k in Z} f_k e_k, e_k = exp(i k xi)/sqrt(2 pi), with
f_{-k} = conj(f_k) is stored through its coefficients ``f[..., k]``, k = 0..M (the last axis).  Then
<f, g> = Re sum_k w_k f_k conj(g_k) with w_0 = 1 and w_k = 2.  A = d/d xi has the multiplier i k, the group
S(t) the multiplier exp(i k t), the resolvent R(n, A) = (n - A)^-1 the multiplier (n - i k)^-1 and the Yosida
approximation A_n = n A R(n, A) = n^2 R(n, A) - n the multiplier n i k / (n - i k) (Lemma 2.1).

The noise W is the Q-Wiener process of U = H with Q = diag(lam_k), lam_k = c (1+k^2)^-2.  An orthonormal basis of
the real space H is {1/sqrt(2 pi), cos(k xi)/sqrt(pi), sin(k xi)/sqrt(pi)}; f_j = sqrt(lam_k) E_j is an
orthonormal basis of U0 = Q^(1/2) U.  The volatility is B(x)u = <x, b> Gamma(u) with the Fourier multiplier
Gamma = (1+|k|)^-p.
"""
from __future__ import annotations

from typing import Iterator

import numpy as np

Array = np.ndarray


def mode_numbers(n_modes: int) -> Array:
    """Mode numbers k = 0..n_modes."""
    return np.arange(n_modes + 1)


def weights(n_modes: int) -> Array:
    """Weights w_k of the real inner product (1 for k = 0, 2 otherwise)."""
    return np.where(mode_numbers(n_modes) == 0, 1.0, 2.0)


def inner(f: Array, g: Array) -> Array:
    """Real inner product <f, g> over the last axis (broadcasting over leading axes)."""
    return np.real(np.sum(weights(f.shape[-1] - 1) * f * np.conj(g), axis=-1))


def norm(f: Array) -> Array:
    """L2 norm of a field over the last axis."""
    return np.sqrt(inner(f, f))


def group_multiplier(t: float | Array, n_modes: int) -> Array:
    """Multiplier exp(i k t) of the translation group S(t) f(xi) = f(xi + t); t may be an array (appended axis)."""
    return np.exp(1j * np.multiply.outer(np.asarray(t, dtype=float), mode_numbers(n_modes)))


def generator_multiplier(n_modes: int) -> Array:
    """Multiplier i k of A = d/d xi."""
    return 1j * mode_numbers(n_modes)


def yosida_multiplier(n: float, n_modes: int) -> Array:
    """Multiplier n i k / (n - i k) of A_n = n A R(n, A)."""
    k = mode_numbers(n_modes)
    return n * 1j * k / (n - 1j * k)


def yosida_group_multiplier(n: float, t: float | Array, n_modes: int) -> Array:
    """Multiplier exp(t n i k / (n - i k)) of S_n(t) = exp(t A_n)."""
    return np.exp(np.multiply.outer(np.asarray(t, dtype=float), yosida_multiplier(n, n_modes)))


def yosida_error_bound(n: float, t: float, f: Array) -> float:
    """Spectral bound t (sum_k w_k |f_k|^2 k^4 / (n^2 + k^2))^(1/2) of ||(S_n(t) - S(t)) f||.

    Both multipliers have modulus <= 1, hence |exp(a) - exp(b)| <= |a - b| with
    |t n i k/(n - i k) - t i k| = t k^2 / sqrt(n^2 + k^2) (Lemma 2.1)."""
    k = mode_numbers(f.shape[-1] - 1)
    return float(t * np.sqrt(np.sum(weights(f.shape[-1] - 1) * np.abs(f) ** 2 * k**4 / (n**2 + k**2))))


def noise_eigenvalues(n_modes: int, scale: float) -> Array:
    """Eigenvalues lam_k = scale (1+k^2)^-2 of Q."""
    return scale * (1.0 + mode_numbers(n_modes) ** 2.0) ** -2.0


def smoothing_multiplier(n_modes: int, power: float) -> Array:
    """Multiplier (1+|k|)^-power of Gamma."""
    return (1.0 + mode_numbers(n_modes)) ** -power


def real_basis(n_modes: int) -> Array:
    """Orthonormal basis (rows) of the real space H, as coefficient vectors of shape (2 n_modes + 1, n_modes + 1):
    e_0, then cos and sin of every mode k >= 1 (coefficient 1/sqrt(2) and -i/sqrt(2) at e_k)."""
    rows = [np.eye(1, n_modes + 1, 0, dtype=complex)[0]]
    for k in range(1, n_modes + 1):
        cos_k = np.zeros(n_modes + 1, dtype=complex)
        cos_k[k] = 1.0 / np.sqrt(2.0)
        rows += [cos_k, -1j * cos_k]
    return np.array(rows)


def u0_basis(n_modes: int, lam: Array) -> Array:
    """Orthonormal basis f_j = sqrt(lam_k) E_j of U0 = Q^(1/2) U as coefficient vectors, shape (2 n_modes + 1, n_modes + 1)."""
    basis = real_basis(n_modes)
    k = np.concatenate([[0], np.repeat(np.arange(1, n_modes + 1), 2)])
    return np.sqrt(lam[k])[:, None] * basis


def sample_wiener_increments(rng: np.random.Generator, shape: tuple[int, ...], dt: float, lam: Array) -> Array:
    """Increments of the Q-Wiener process: coefficient sqrt(lam_0 dt) z_0 at k = 0 and
    sqrt(lam_k dt / 2)(z_c - i z_s) at k >= 1 (real cos/sin components with variance lam_k dt)."""
    n_modes = lam.shape[0] - 1
    zc, zs = rng.standard_normal((2, *shape, n_modes + 1))
    out = np.sqrt(lam * dt / 2.0) * (zc - 1j * zs)
    out[..., 0] = np.sqrt(lam[0] * dt) * zc[..., 0]
    return out


def apply_volatility(x: Array, u: Array, b: Array, gamma: Array) -> Array:
    """B(x) u = <x, b> Gamma(u); x and u broadcast over leading axes."""
    return inner(x, b)[..., None] * gamma * u


def hilbert_schmidt_sq(multiplier: Array, vec: Array, lam: Array, gamma: Array) -> Array:
    """Squared pairing sum_j <multiplier * Gamma f_j, vec>^2 over an orthonormal basis f_j of U0 (leading axes of
    ``multiplier`` broadcast); equals ||(multiplier Gamma)^* vec||^2 in U0."""
    basis = u0_basis(lam.shape[0] - 1, lam)
    images = multiplier[..., None, :] * gamma * basis
    return np.sum(inner(images, vec) ** 2, axis=-1)


def hilbert_schmidt_norm_sq(multiplier: Array, lam: Array, gamma: Array) -> Array:
    """sum_j ||multiplier * Gamma f_j||^2 over an orthonormal basis f_j of U0: the squared Hilbert-Schmidt norm
    of the operator u -> multiplier * Gamma u from U0 to H."""
    basis = u0_basis(lam.shape[0] - 1, lam)
    return np.sum(inner(multiplier[..., None, :] * gamma * basis, multiplier[..., None, :] * gamma * basis), axis=-1)


def scheme_paths(x0: Array, b: Array, gamma: Array, lam: Array, dt: float, n_steps: int, n_paths: int,
                 rng: np.random.Generator, antithetic: bool = True) -> Iterator[tuple[int, Array, Array, Array]]:
    """Exponential scheme X_{j+1} = S(dt)(X_j + B(X_j) dW_j) for several flows with common noise.

    The mild solution X_t = S(t) x + int_0^t S(t-s) B(X_s) dW_s equals S(t) y_t with
    y_t = x + int_0^t S(-s) B(X_s) dW_s (paper Eq. (2.25)); freezing the integrand at the left end point,
    y_{j+1} = y_j + S(-t_j) B(X_j) dW_j, and applying S(t_{j+1}) gives the scheme.  It uses only the bounded
    operators S(dt), so the unbounded A is never discretised.  ``x0`` has shape (flows, modes); with
    ``antithetic`` the second half of the paths uses -dW.  Yields (j, X_j, dW_j, X_{j+1}) with X of shape
    (paths, flows, modes) and dW of shape (paths, modes)."""
    n_modes = x0.shape[-1] - 1
    shift = group_multiplier(dt, n_modes)
    state = np.broadcast_to(x0, (n_paths, *x0.shape)).astype(complex).copy()
    half = n_paths // 2
    for j in range(n_steps):
        if antithetic:
            base = sample_wiener_increments(rng, (half,), dt, lam)
            dw = np.concatenate([base, -base])
        else:
            dw = sample_wiener_increments(rng, (n_paths,), dt, lam)
        noise = apply_volatility(state, dw[:, None, :], b, gamma)
        new = shift * (state + noise)
        yield j, state, dw, new
        state = new


def volatility_constants(b: Array, c: Array, gamma: Array, lam: Array) -> tuple[float, float, float]:
    """kappa_b = sum_j <Gamma f_j, b>^2, kappa_c = sum_j <Gamma f_j, c>^2 and the trace sum_j ||Gamma f_j||^2.

    Since S(t) is unitary and commutes with Gamma and Q, these are also the pairings of S(-t)b, S(-t)c."""
    n_modes = b.shape[-1] - 1
    basis = u0_basis(n_modes, lam)
    images = gamma * basis
    return (float(np.sum(inner(images, b) ** 2)), float(np.sum(inner(images, c) ** 2)),
            float(np.sum(inner(images, images))))


def quadratic_form(t: float, x: Array, y: Array, b: Array, c: Array, kappa_b: float, kappa_c: float,
                   n_nodes: int = 256) -> Array:
    """Bilinear form Q_t(x, y) with E<X_t^x, c><X_t^y, c> = Q_t(x, y) for the mild solution with
    B(x)u = <x, b> Gamma u.

    The covariance C_t = E[y_t (x) y_t] of y_t = S(-t) X_t solves C_t = x (x) x + G(t) Gamma Q Gamma with
    G' = <x_s, b>^2 + kappa_b G (x_s = S(s) x), hence
    Q_t(x, y) = <S(t)x, c><S(t)y, c> + kappa_c int_0^t exp(kappa_b (t - r)) <S(r)x, b><S(r)y, b> dr."""
    n_modes = b.shape[-1] - 1
    nodes, wts = np.polynomial.legendre.leggauss(n_nodes)
    r = 0.5 * t * (nodes + 1.0)
    shift = group_multiplier(r, n_modes)
    kernel = 0.5 * t * wts * np.exp(kappa_b * (t - r))
    ib = inner(shift * x[..., None, :], b) * inner(shift * y[..., None, :], b)
    first = inner(group_multiplier(t, n_modes) * x, c) * inner(group_multiplier(t, n_modes) * y, c)
    return first + kappa_c * np.sum(kernel * ib, axis=-1)


def scheme_second_moments(x: Array, b: Array, kappa_b: float, trace: float, dt: float, n_steps: int) -> tuple[Array, Array]:
    """Exact second moments of the exponential scheme: E||X_j||^2 and E<X_j, b>^2 for j = 0..n_steps.

    E[X_{j+1} (x) X_{j+1}] = S C_j S^* + dt <C_j b, b> Gamma Q Gamma gives C_j = S^j x (x) S^j x + G_j Gamma Q Gamma with
    G_{j+1} = (1 + dt kappa_b) G_j + dt <S^j x, b>^2 (exact recursion, no sampling)."""
    n_modes = x.shape[-1] - 1
    pj = inner(group_multiplier(dt * np.arange(n_steps + 1), n_modes) * x, b) ** 2
    g = np.zeros(n_steps + 1)
    for j in range(n_steps):
        g[j + 1] = (1.0 + dt * kappa_b) * g[j] + dt * pj[j]
    return inner(x, x) + g * trace, pj + g * kappa_b


def continuous_second_moments(x: Array, b: Array, kappa_b: float, trace: float, times: Array,
                              n_nodes: int = 256) -> tuple[Array, Array]:
    """E||X_t||^2 = ||x||^2 + G(t) tr and E<X_t, b>^2 = <S(t)x, b>^2 + kappa_b G(t) of the continuous-time solution."""
    gts = np.array([quadratic_form(t, x, x, b, b, kappa_b, 1.0, n_nodes) - inner(group_multiplier(t, x.shape[-1] - 1) * x, b) ** 2
                    for t in times])
    return inner(x, x) + gts * trace, np.array([quadratic_form(t, x, x, b, b, kappa_b, kappa_b, n_nodes) for t in times])


def chunk_sizes(n_paths: int, chunk: int) -> list[int]:
    """Even chunk sizes (antithetic pairs) summing to n_paths."""
    sizes = [chunk] * (n_paths // chunk)
    if n_paths % chunk:
        sizes.append(n_paths % chunk)
    return sizes


def flow_projections(x0: Array, b: Array, c: Array, gamma: Array, lam: Array, dt: float, n_steps: int,
                     n_paths: int, rng: np.random.Generator, save_steps: list[int], chunk: int) -> dict[str, Array]:
    """Simulate all flows of ``x0`` (flows, modes) with common noise and return, at the steps ``save_steps``,

    ``proj`` (saved, paths, flows): <X_t^f, c>; ``m2``: <X_t^{flow 0}, b>^2; ``nrm2``: ||X_t^{flow 0}||^2;
    ``y_cv``: sin<X_t, c> - sin<x, c> - M_t for flow 0, where M_t = sum_j cos<X_j, c> <S(dt) B(X_j) dW_j, c> is a
    discrete martingale with mean zero (control variate; E y_cv + sin<x, c> = E sin<X_t, c>)."""
    cols: dict[str, list[Array]] = {"proj": [], "m2": [], "nrm2": [], "y_cv": []}
    shift = group_multiplier(dt, x0.shape[-1] - 1)
    s0 = np.sin(inner(x0[0], c))
    save = set(save_steps)
    for size in chunk_sizes(n_paths, chunk):
        out: dict[int, tuple[Array, Array, Array, Array]] = {}
        mart = np.zeros(size)

        def record(j: int, state: Array) -> None:
            if j in save:
                out[j] = (inner(state, c), inner(state[:, 0], b) ** 2, inner(state[:, 0], state[:, 0]),
                          np.sin(inner(state[:, 0], c)) - s0 - mart)

        for j, state, dw, new in scheme_paths(x0, b, gamma, lam, dt, n_steps, size, rng):
            record(j, state)
            inc = shift * apply_volatility(state[:, 0], dw, b, gamma)
            mart = mart + np.cos(inner(state[:, 0], c)) * inner(inc, c)
        record(n_steps, new)
        for key, idx in zip(("proj", "m2", "nrm2", "y_cv"), range(4)):
            cols[key].append(np.stack([out[s][idx] for s in save_steps]))
    return {key: np.concatenate(val, axis=1) for key, val in cols.items()}


def yosida_functional_samples(x: Array, b: Array, c: Array, gamma: Array, lam: Array, dt: float, n_steps: int,
                              n_paths: int, rng: np.random.Generator, yosida_n: list[float], save_steps: list[int],
                              chunk: int) -> dict[str, Array]:
    """Pathwise samples for u_n(t, x) = E sin<S_n(t) y_t^x, c> (n = inf stands for S_n = S, i.e. u itself).

    Z^n_t = S_n(t) S(-t) X_t.  Returns at ``save_steps``: ``y_cv`` (n's, saved, paths): sin<Z^n_t,c> - sin<x,c> - M^n_t
    with the control-variate martingale increments cos<Z^n_j,c> <S_n(t_{j+1}) S(-t_j) B(X_j) dW_j, c>, and ``rhs``:
    the integrand of (2.51), cos<Z,c><A_n Z,c> - 1/2 sin<Z,c> <X_t,b>^2 theta_n(t), where
    theta_n(t) = sum_j <Gamma^n_t f_j, c>^2 / <X_t,b>^2 comes from Tr_{Gamma^n_t}(G'') (Gamma^n_t = S_n(t) S(-t) B(X_t));
    plus ``m2`` = <X_t, b>^2 (paths) and ``hs_sq`` (n's, saved) = sum_j ||(S_n(t)-S(t)) S(-t) Gamma f_j||^2."""
    n_modes = x.shape[-1] - 1
    times = dt * np.arange(n_steps + 1)
    grp = group_multiplier(times, n_modes)
    ns = [np.inf if n is None else n for n in yosida_n]
    sn = [grp if np.isinf(n) else yosida_group_multiplier(n, times, n_modes) for n in ns]
    lmult = [np.ones_like(grp) if np.isinf(n) else sn_i * np.conj(grp) for n, sn_i in zip(ns, sn)]
    gen = [generator_multiplier(n_modes) if np.isinf(n) else yosida_multiplier(n, n_modes) for n in ns]
    mmult = [np.exp(1j * np.multiply.outer(dt * np.ones(n_steps), mode_numbers(n_modes))) if np.isinf(n)
             else sn_i[1:] * np.conj(grp[:-1]) for n, sn_i in zip(ns, sn)]
    theta = np.array([[float(hilbert_schmidt_sq(lm[s], c, lam, gamma)) for s in save_steps] for lm in lmult])
    hs_sq = np.array([[float(hilbert_schmidt_norm_sq(lm[s] - 1.0, lam, gamma)) for s in save_steps] for lm in lmult])
    s0 = np.sin(inner(x, c))
    save = set(save_steps)
    cols: dict[str, list[Array]] = {"y_cv": [], "rhs": [], "m2": []}
    for size in chunk_sizes(n_paths, chunk):
        mart = np.zeros((len(ns), size))
        out: dict[int, tuple[Array, Array, Array]] = {}

        def record(j: int, state: Array) -> None:
            if j in save:
                zs = [lmult[i][j] * state[:, 0] for i in range(len(ns))]
                m2 = inner(state[:, 0], b) ** 2
                s_arg = np.array([inner(z, c) for z in zs])
                rhs = np.array([np.cos(s_arg[i]) * inner(gen[i] * zs[i], c)
                                - 0.5 * np.sin(s_arg[i]) * m2 * theta[i][save_steps.index(j)] for i in range(len(ns))])
                out[j] = (np.sin(s_arg) - s0 - mart, rhs, m2)

        for j, state, dw, new in scheme_paths(x[None, :], b, gamma, lam, dt, n_steps, size, rng):
            record(j, state)
            noise = apply_volatility(state[:, 0], dw, b, gamma)
            for i in range(len(ns)):
                z = lmult[i][j] * state[:, 0]
                mart[i] += np.cos(inner(z, c)) * inner(mmult[i][j] * noise, c)
        record(n_steps, new)
        for key, idx in zip(("y_cv", "rhs", "m2"), range(3)):
            cols[key].append(np.stack([out[s][idx] for s in save_steps], axis=1 if idx < 2 else 0))
    return {"y_cv": np.concatenate(cols["y_cv"], axis=2), "rhs": np.concatenate(cols["rhs"], axis=2),
            "m2": np.concatenate(cols["m2"], axis=1), "theta": theta, "hs_sq": hs_sq}


def kolmogorov_residual_quadratic(t: float, x: Array, b: Array, c: Array, gamma: Array, lam: Array, step: float = 1e-4) -> float:
    """Residual of the Kolmogorov equation (2.47) for the payoff G(x) = <x, c>^2 d with u(t, x) = Q_t(x, x) d:

    d_t Q_t(x, x) - 2 Q_t(x, A x) - sum_j Q_t(B(x) f_j, B(x) f_j) with the trace taken over an orthonormal basis of U0
    (u is a quadratic form in x, so D^2 u[h] k = 2 Q_t(h, k) exactly).  d_t is a central difference of the closed form.
    Requires x in D(A)."""
    kb, kc, _ = volatility_constants(b, c, gamma, lam)
    q = lambda s, h, k: quadratic_form(s, h, k, b, c, kb, kc)
    dt_term = (q(t + step, x, x) - q(t - step, x, x)) / (2.0 * step)
    ax = generator_multiplier(x.shape[-1] - 1) * x
    bx = inner(x, b)[..., None] * gamma * u0_basis(x.shape[-1] - 1, lam)
    trace = sum(q(t, h, h) for h in bx)
    return float(dt_term - 2.0 * q(t, x, ax) - trace)


def scheme_strong_errors(x: Array, b: Array, gamma: Array, lam: Array, dt_fine: float, n_fine: int, factors: list[int],
                         n_paths: int, rng: np.random.Generator, chunk: int) -> Array:
    """Mean-square distance E||X_T^{r dt} - X_T^{dt}||^2 between the scheme with step r*dt_fine (r in ``factors``)
    and the finest scheme, driven by the same Wiener path (coarse increments are sums of fine increments).
    ``n_fine`` must be a multiple of max(factors), and every factor must divide max(factors)."""
    n_modes = x.shape[-1] - 1
    block = max(factors)
    out = np.zeros(len(factors))
    for size in chunk_sizes(n_paths, chunk):
        fine = np.broadcast_to(x, (size, n_modes + 1)).astype(complex)
        coarse = [fine.copy() for _ in factors]
        for _ in range(n_fine // block):
            incs = sample_wiener_increments(rng, (block, size), dt_fine, lam)
            for j in range(block):
                fine = group_multiplier(dt_fine, n_modes) * (fine + apply_volatility(fine, incs[j], b, gamma))
            for i, r in enumerate(factors):
                for j in range(block // r):
                    coarse[i] = group_multiplier(r * dt_fine, n_modes) * (
                        coarse[i] + apply_volatility(coarse[i], incs[j * r:(j + 1) * r].sum(axis=0), b, gamma))
        for i in range(len(factors)):
            out[i] += float(np.sum(inner(coarse[i] - fine, coarse[i] - fine)))
    return out / n_paths


def scheme_quadratic_form(x: Array, y: Array, b: Array, c: Array, kappa_b: float, kappa_c: float, dt: float,
                          n_steps: int) -> Array:
    """E<X_j^x, c><X_j^y, c> for j = 0..n_steps under the exponential scheme with common noise (exact recursion):
    <S^j x, c><S^j y, c> + kappa_c G_j, G_{j+1} = (1 + dt kappa_b) G_j + dt <S^j x, b><S^j y, b> (cf. quadratic_form)."""
    n_modes = x.shape[-1] - 1
    shifts = group_multiplier(dt * np.arange(n_steps + 1), n_modes)
    pb = inner(shifts * x, b) * inner(shifts * y, b)
    g = np.zeros(n_steps + 1)
    for j in range(n_steps):
        g[j + 1] = (1.0 + dt * kappa_b) * g[j] + dt * pb[j]
    return inner(shifts * x, c) * inner(shifts * y, c) + kappa_c * g
