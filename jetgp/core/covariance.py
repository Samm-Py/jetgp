"""
Observations of any kind, and the covariance matrix between them.

An observation is a point and a list of directions: no direction for a value, one for a slope, two for a second derivative (the same direction twice for a
pure one), and so on. DEGP's directions are the coordinate axes, DDEGP's are shared by all points, GDDEGP's differ from point to point; here they are the
same thing.
"""
import os

import numpy as np

from jetgp.threads import share_with_blas, team_threads

try:
    from jetgp.core import _core
except ImportError as error:
    raise ImportError("The compiled part of jetgp.core is missing or does not load. Build it with: python -m jetgp.core.build") from error

MAX_ORDER = _core.max_order
share_with_blas()


def _start():
    """
    Start Kokkos at the first use, not at the import: a process forked in between can still use jetgp.core (one forked later cannot, and is told so).
    With as many threads as the linear algebra gets (jetgp.threads.team_threads), unless the user chose a number.
    """
    _core.initialize(0 if os.environ.get("OMP_NUM_THREADS") else team_threads() or 0)


class Observations:
    """
    A list of observations, in blocks that share their number of directions.

    Parameters
    ----------
    X : ndarray, shape (n, d)
        The points.
    blocks : sequence of (points, directions)
        ``points`` are row numbers of ``X``, one per observation; ``directions`` is a list with one entry per order of the derivative, each an array of
        shape (d,), the same for all of the block's points, or (len(points), d), one row per point. The matrix has the blocks in this order.
        Default: the values at every point.

    Examples
    --------
    Values everywhere, the slope along the first input at points 0 and 2, and a mixed second derivative at point 1::

        Observations(X, [(range(n), []), ([0, 2], [e1]), ([1], [e1, e2])])
    """

    def __init__(self, X, blocks=None):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError(f"X needs shape (points, inputs), not {X.shape}")
        n, d = X.shape
        blocks = [(range(n), [])] if blocks is None else blocks
        point, count, scale = [], [], []
        table, place, size = [], [], 0                 # every direction given, one after the other; for each observation, where its own are
        for number, (points, directions) in enumerate(blocks):
            points = np.asarray(points, dtype=int).ravel()
            if points.size and (points.min() < 0 or points.max() >= n):
                raise ValueError(f"block {number} names a point outside 0 to {n - 1}")
            if len(directions) > MAX_ORDER:
                raise ValueError(f"block {number} has order {len(directions)}; the highest order is {MAX_ORDER}")
            where, noise = np.empty((len(points), len(directions)), dtype=int), np.ones(len(points))
            for k, v in enumerate(directions):
                v = np.asarray(v, dtype=float)
                if v.shape not in ((d,), (len(points), d)):
                    raise ValueError(f"block {number}: a direction needs shape ({d},) or ({len(points)}, {d}), not {v.shape}")
                rows = v.reshape(-1, d)
                where[:, k] = size + (0 if v.ndim == 1 else np.arange(len(points)))
                noise = noise * (rows ** 2).sum(axis=1)
                table.append(rows)
                size += len(rows)
            point.append(points)
            count.append(np.full(len(points), len(directions)))
            scale.append(noise)
            place.append(where.ravel())
        used = np.concatenate(table) if table else np.zeros((0, d))
        if not (np.isfinite(X).all() and np.isfinite(used).all()):
            raise ValueError("the points and the directions must be finite")
        if used.size:
            unique, which = np.unique(used + 0.0, axis=0, return_inverse=True)   # + 0.0: -0.0 and 0.0 are one direction
            which = which.ravel()[np.concatenate(place)]
        else:
            unique, which = np.zeros((0, d)), np.zeros(0, dtype=int)
        self.X = X
        self.point = np.concatenate(point) if point else np.zeros(0, dtype=int)
        self.order = np.concatenate(count) if count else np.zeros(0, dtype=int)
        # What the fitted noise variance is multiplied by: 1 for a value, the product of |direction|^2 for a derivative, so that it scales as the derivative does.
        self.noise_scale = np.concatenate(scale) if scale else np.zeros(0)
        self._core = _core.Observations(X, unique, self.point, np.r_[0, np.cumsum(self.order)], which.ravel())

    def __len__(self):
        return self._core.rows


def covariance(a, b=None, *, theta, signal_variance=1.0, kernel="SE", smoothness=None, out=None):
    """
    The prior covariance between the observations ``a`` (rows) and ``b`` (columns; default: ``a`` itself).

    Parameters
    ----------
    a, b : Observations
    theta : array_like, shape (d,)
        One factor per input: the kernel sees ``theta * (x - x')`` (as in JetGP's models, whose length-scale hyperparameters are ``log10(theta)``).
    signal_variance : float
    kernel : {"SE", "Matern"}
    smoothness : int, optional
        Matern's p, with nu = p + 1/2; at least the highest derivative order (default: that order, and at least 1).
    out : ndarray, optional
        A C-ordered array to fill and return, instead of a new one. Reuse one when calling repeatedly: from about 2,000 rows, getting fresh memory from
        the system takes longer than computing the matrix. Threads that call at the same time each need their own.
    """
    if smoothness is None:
        smoothness = max(1, a._core.order, b._core.order if b is not None else 0)
    _start()
    return _core.covariance(a._core, None if b is None else b._core, kernel, int(smoothness), np.asarray(theta, dtype=float), float(signal_variance), out)
