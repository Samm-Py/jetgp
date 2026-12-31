"""
Best directions for directional-derivative observations, under IMSE or MSE.

A directional derivative of order k along a unit vector v is a linear combination of the
order-k partial derivatives, D_v^k f = a(v)^T p with p the partials and a(v)_alpha =
k!/alpha! v^alpha. With g(r) = Cov_n(f(r), p) and H = Cov_n(p) (both conditioned on any
observations given first), its IMSE reduction is

    a^T A a / (a^T H a + noise(a)),   A = sum_r w_r g(r) g(r)^T,

and its MSE score is a^T H a / s_k. The default noise is the model's, c (v^T S v)^k
(c = nugget sigma_y^2, S = diag(1 / sigma_x^2)). At first order a = v, the noise is v^T (c S) v,
and the IMSE problem is a generalized Rayleigh quotient whose maximizer is the top generalized
eigenvector of (A, H + c S); MSE's is the top eigenvector of H.
Higher orders are maximized numerically on the unit sphere; a finite set of allowed directions
is scored directly.
"""
import math
from itertools import combinations_with_replacement

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize

from jetgp.active_learning.observations import Observations, _axis_factors, _partial_label


def order_alphas(d, k):
    """The multi-indices of order k in d inputs, in combinations-with-replacement order."""
    out = []
    for dims in combinations_with_replacement(range(d), k):
        alpha = [0] * d
        for j in dims:
            alpha[j] += 1
        out.append(tuple(alpha))
    return out


def direction_coefficients(V, alphas, k):
    """a[i, m] = k!/alpha_m! * V[i]^alpha_m: D_v^k f in terms of the order-k partials."""
    V = np.atleast_2d(np.asarray(V, dtype=float))
    A = np.empty((len(V), len(alphas)))
    for m, alpha in enumerate(alphas):
        coef = math.factorial(k) / math.prod(math.factorial(p) for p in alpha)
        A[:, m] = coef * np.prod(V ** np.asarray(alpha), axis=1)
    return A


def partials_at(x, alphas):
    """``Observations`` of the partial derivatives ``alphas`` at the single point x (1, d)."""
    n = len(alphas)
    return Observations(np.repeat(x, n, axis=0), [{a: 1.0} for a in alphas],
                        [_partial_label(a) for a in alphas], np.full(n, np.nan),
                        [_axis_factors(a, len(a)) for a in alphas])


# Observations whose posterior variance plus noise is below KNOWN times their prior variance are
# known: nothing is left to learn from them, and dividing by that variance would only amplify
# round-off (a value at a training point once training has driven the noise to its floor).
KNOWN = 1e-10


def _root(S, prior):
    """
    T with T T^T = S^+ for S = Cov(Z, Z) + noise, symmetric positive semidefinite, with the known
    directions of Z dropped (columns of zeros). S and ``prior`` can be stacks: many Z at once.

    ``prior`` holds the prior variances of Z's observations. S is scaled to unit prior variance
    (one scale per observation, so values and derivatives mix in any units) and its
    eigendirections below ``KNOWN`` are dropped: a pseudo-inverse on what Z can still teach.
    """
    prior = np.asarray(prior, dtype=float)
    if not (np.isfinite(S).all() and np.isfinite(prior).all()):          # numpy's eigh does not look
        raise ValueError("the covariances of these observations are not finite: a point or a direction is too large")
    s = np.where(prior > 0, 1.0 / np.sqrt(np.where(prior > 0, prior, 1.0)), 0.0)
    w, U = np.linalg.eigh(S * (s[..., :, None] * s[..., None, :]))
    keep = w > KNOWN
    return U * s[..., :, None] * np.where(keep, 1.0 / np.sqrt(np.where(keep, w, 1.0)), 0.0)[..., None, :]


def _solve(S, B, prior):
    """S^+ B, see ``_root``."""
    T = _root(S, prior)
    return T @ (T.T @ B)


def condition(C_rZ, S_ZZ, noise_Z, n_given, prior_Z):
    """
    Condition the trailing observations of a bundle on its first ``n_given`` (with noise).

    C_rZ is Cov(f(refs), Z) (rows may be empty), S_ZZ = Cov(Z, Z), noise_Z the noise
    variances, prior_Z the prior variances (given observations already known condition
    nothing; see ``_solve``; unused when ``n_given`` is 0). Returns Cov(f(refs), P | G) and
    Cov(P, P | G) for the trailing block P.
    """
    g = n_given
    if g == 0:
        return C_rZ, S_ZZ
    S_gg = S_ZZ[:g, :g] + np.diag(noise_Z[:g])
    S_gp = S_ZZ[:g, g:]
    Y = _solve(S_gg, S_gp, prior_Z[:g])
    return C_rZ[:, g:] - C_rZ[:, :g] @ Y, S_ZZ[g:, g:] - S_gp.T @ Y


def _generalized_top(A, B, floor=0.0):
    """
    Top generalized eigenvector of (A, B), B symmetric positive semidefinite: the maximizer of
    a^T A a / a^T B a over the directions where a^T B a > floor, as a unit vector.

    Below the floor a derivative is known (posterior variance plus noise negligible against its
    prior variance); its true gain is of the order of its noise, and A there is round-off, so the
    ratio would only amplify round-off. B can then be singular or, from round-off, slightly
    indefinite (a training point whose gradient is in the data). With no direction above the
    floor, any unit vector is returned.
    """
    B = (B + B.T) / 2
    w, U = eigh(B)
    keep = w > max(floor, max(w.max(), 0.0) * 1e-12)
    if not np.any(keep):
        v = np.zeros(len(B))
        v[0] = 1.0
        return v
    T = U[:, keep] / np.sqrt(w[keep])                       # B-whitening of its range
    Ar = T.T @ A @ T
    _, Y = eigh((Ar + Ar.T) / 2)
    v = T @ Y[:, -1]
    return v / np.linalg.norm(v)


def best_direction(score_terms, order, alphas, allowed=None, numerical=False,
                   n_random=None, seed=0):
    """
    Maximize score(v) = num(a(v)) / den(a(v)) over unit v, or over the rows of ``allowed``.

    Parameters
    ----------
    score_terms : dict
        ``"num"``: (p, p) matrix of the numerator a^T num a; ``"den"``: (p, p) matrix of the
        denominator a^T den a (noise included when it is a^T N a); ``"den_v"``: optional list of
        ``(S, c)``, each adding c (v^T diag(S) v)^k to the denominator (the model's noise of
        D_v^k f, S = 1 / sigma_x^2 for v in original units); ``"den_const"``: float added to the denominator (a fixed noise
        variance; 0 by default); ``"scale"``: float dividing the score (MSE's s_k; 1 by
        default).
    order : int
    alphas : list of tuple
        The order-k multi-indices (``order_alphas``).
    allowed : ndarray of shape (m, d), optional
    numerical : bool, default=False
        Use the numerical search at first order too (for tests).

    Returns
    -------
    v : ndarray of shape (d,)
        A unit vector, or the chosen row of ``allowed`` as given.
    score : float
    """
    num, den = score_terms["num"], score_terms["den"]
    const, scale = score_terms.get("den_const", 0.0), score_terms.get("scale", 1.0)
    floor = score_terms.get("floor", 0.0)
    den_v = [(np.asarray(S, dtype=float), c) for S, c in score_terms.get("den_v", ())]
    d = len(alphas[0])
    if order == 1:                                # c v^T S v: a matrix term, closed form stays
        den = den + sum(c * np.diag(S) for S, c in den_v)
        den_v = []

    def score(V):
        a = direction_coefficients(V, alphas, order)
        top = np.einsum('im,mn,in->i', a, num, a)
        bottom = np.einsum('im,mn,in->i', a, den, a) + const
        for S, c in den_v:
            bottom = bottom + c * (np.atleast_2d(V) ** 2 @ S) ** order
        known = bottom <= floor * np.einsum('im,im->i', a, a)    # nothing measurable to gain
        return np.where(known, 0.0, top / np.where(known, 1.0, bottom)) / scale

    if allowed is not None:
        allowed = np.atleast_2d(np.asarray(allowed, dtype=float))
        if allowed.shape[1] != d:
            raise ValueError(f"allowed directions must have {d} columns; got {allowed.shape}")
        s = score(allowed)
        i = int(np.argmax(s))
        return allowed[i].copy(), float(s[i])

    if order == 1 and not numerical:
        if const:
            v = _generalized_top(num, den + const * np.eye(d), floor)
        else:
            v = _generalized_top(num, den, floor)
        v = v / np.linalg.norm(v)
        gain = float(score(v[None])[0])
        return v, gain if np.isfinite(gain) else 0.0        # 0 / 0: nothing left to gain

    # Numerical: multistart BFGS on the sphere (v = u / |u|), from the coordinate axes and
    # random directions.
    rng = np.random.default_rng(seed)
    n_random = 2 * d if n_random is None else n_random
    starts = np.vstack([np.eye(d), rng.standard_normal((n_random, d))])

    # Scores can be tiny in absolute terms (IMSE reductions of 1e-6): scale the objective to
    # order one so the gradient tolerance acts relative to the score.
    s_ref = float(np.max(np.abs(score(starts / np.linalg.norm(starts, axis=1, keepdims=True)))))
    s_ref = s_ref if s_ref > 0 else 1.0

    def objective(u):
        nrm = np.linalg.norm(u)
        if nrm == 0:
            return 0.0
        return -score((u / nrm)[None])[0] / s_ref

    best_v, best_s = None, -np.inf
    for u0 in starts:
        res = minimize(objective, u0, method="BFGS", options={"gtol": 1e-10})
        v = res.x / np.linalg.norm(res.x)
        s = float(score(v[None])[0])
        if s > best_s:
            best_v, best_s = v, s
    return best_v, best_s
