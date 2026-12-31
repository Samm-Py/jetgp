"""
Greedy choice of which observations to train on.

A tool run returns a bundle (a value, a gradient, a Hessian, ...), but every component the GP
trains on enlarges it. ``Reference.select_greedy`` picks components one at a time by the IMSE
reduction each adds after those already picked, until a fraction of the whole bundle's reduction
is reached (or a count, or a minimum gain per pick). It works on one joint covariance of the
candidates with rank-1 updates per pick (a pivoted Cholesky factorization with an IMSE pivot rule),
so no prediction is repeated.
"""
import numpy as np

from jetgp.active_learning.observations import Observations


class Selection:
    """
    What ``Reference.select_greedy`` returns.

    Attributes
    ----------
    indices : ndarray of int
        The chosen candidates, in the order picked.
    observations : Observations
        The chosen observations, in that order.
    gains : ndarray
        The IMSE reduction each pick added after the earlier ones.
    cumulative : ndarray
        The running total: the reduction of the first i + 1 picks together.
    total : float
        The reduction of the whole candidate bundle.
    stopped_by : str
        'fraction', 'k', 'min_gain' or 'exhausted' (no eligible candidate with a gain left).
    """

    def __init__(self, candidates, indices, gains, total, stopped_by):
        self.indices = np.asarray(indices, dtype=int)
        self.observations = candidates[self.indices] if len(indices) else candidates[[]]
        self.gains = np.asarray(gains, dtype=float)
        self.cumulative = np.cumsum(self.gains)
        self.total = float(total)
        self.stopped_by = stopped_by

    @property
    def fraction(self):
        """Share of the whole bundle's reduction the picks reach."""
        if not len(self.gains) or self.total <= 0:
            return 0.0
        return float(self.cumulative[-1] / self.total)

    def __repr__(self):
        return (f"Selection({len(self.indices)} of the candidates, {self.fraction:.4f} of the "
                f"bundle's IMSE reduction, stopped by {self.stopped_by})")


def _parents(candidates):
    """For each candidate that is a single partial derivative, the candidates that are its
    lower-order parents at the same point (alpha - e_j); empty for other functionals."""
    where = {}
    for i, (x, f) in enumerate(zip(candidates.points, candidates.functionals)):
        if len(f) == 1:
            where[(tuple(x), next(iter(f)))] = i
    out = []
    for x, f in zip(candidates.points, candidates.functionals):
        parents = []
        if len(f) == 1:
            alpha = next(iter(f))
            for j, p in enumerate(alpha):
                if p > 0:
                    beta = alpha[:j] + (p - 1,) + alpha[j + 1:]
                    if (tuple(x), beta) in where:
                        parents.append(where[(tuple(x), beta)])
        out.append(parents)
    return out


def select_greedy(reference, candidates, fraction=0.99, k=None, min_gain=None, closure=False,
                  allowed=None):
    """``Reference.select_greedy``: see its docstring."""
    from jetgp.active_learning.directions import KNOWN
    from jetgp.active_learning.posterior import _quadratic_form_sum
    if not isinstance(candidates, Observations):
        raise TypeError("candidates must be Observations")
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    if k is not None and k < 1:
        raise ValueError("k must be at least 1")
    m = len(candidates)
    if m == 0:
        return Selection(candidates, [], [], 0.0, "exhausted")
    adapter = reference.posterior._adapter
    w = reference.weights
    cross, within = adapter.cross_values(reference.X_ref, [candidates])
    C = np.array(cross[0], dtype=float, order="C")            # Cov(f(refs), candidates)
    S = np.array(within[0], dtype=float) + np.diag(adapter.noise(candidates))
    S = (S + S.T) / 2
    prior = reference.posterior._prior_variances(candidates)
    total = _quadratic_form_sum(C, S, w, prior)
    floor = KNOWN * prior                                     # a known candidate: nothing to gain
    parents = _parents(candidates) if closure else [[] for _ in range(m)]
    chosen, gains, remaining = [], [], np.ones(m, dtype=bool)
    d, updates = np.diag(S).copy(), np.empty((min(m, 64), m))   # what conditioning took off S: updates^T updates
    stopped_by = "exhausted"
    while remaining.any():
        g = np.where(d > floor, np.einsum('r,rj,rj->j', w, C, C) / np.where(d > floor, d, 1.0),
                     0.0)
        eligible = remaining.copy()
        if closure:
            picked = set(chosen)
            eligible &= np.array([all(p in picked for p in parents[i]) for i in range(m)])
        if allowed is not None:
            so_far = candidates[chosen] if chosen else candidates[[]]
            for i in np.flatnonzero(eligible):
                eligible[i] = bool(allowed(so_far, candidates[[i]]))
        if not eligible.any():
            break
        j = int(np.flatnonzero(eligible)[np.argmax(g[eligible])])
        if g[j] <= 0:
            break
        if min_gain is not None and g[j] < min_gain:
            stopped_by = "min_gain"
            break
        chosen.append(j)
        gains.append(float(g[j]))
        remaining[j] = False
        n = len(chosen) - 1                                         # condition on candidate j
        if n == len(updates):
            updates = np.vstack([updates, np.empty((min(n, m - n), m))])
        updates[n] = (S[j] - updates[:n, j] @ updates[:n]) / np.sqrt(d[j])
        C -= np.outer(C[:, j] / np.sqrt(d[j]), updates[n])
        d -= updates[n] ** 2
        if sum(gains) >= fraction * total:
            stopped_by = "fraction"
            break
        if k is not None and len(chosen) >= k:
            stopped_by = "k"
            break
    return Selection(candidates, chosen, gains, total, stopped_by)
