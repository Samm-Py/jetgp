"""
Active learning on a GP of the new core (:class:`jetgp.core.GP`): its posterior covariances, and adding observations to it.
"""
from copy import copy

import numpy as np
from scipy.linalg import cho_factor, solve_triangular
from scipy.sparse import csr_matrix

from jetgp import nugget as _nugget
from jetgp.active_learning.adapters import PredictAdapter, _FastScoring
from jetgp.active_learning.observations import Observations


class GPAdapter(_FastScoring, PredictAdapter):
    """
    Scores from the covariance matrices of ``jetgp.core`` (see ``_FastScoring``): the Cholesky factor of the training data once per posterior, and per
    candidate only its covariances with the data, the reference points and itself. Any directions in the data, SE and Matern.

    It works with the GP as it is now: training or changing that GP later does not change these scores.
    """

    _CHUNK = 4096                                       # observations at once

    def __init__(self, model):
        self.model = copy(model)
        settings = self.model._trained()                # one object: another thread may be training the user's GP
        self.params, self.data = settings.x.copy(), settings.data
        self.d = len(self.data.x_spread)
        kernel = self.model._options
        self._kernel = dict(theta=np.broadcast_to(10 ** self.params[:-2], (self.d,)), signal_variance=10 ** (2 * self.params[-2]), kernel=kernel["kernel"],
                            smoothness=kernel["smoothness"])
        self._init_fast()

    # ------------------------------------------------------------------ blocks of covariances, for normalized data
    def _covariance(self, a, b=None):
        from jetgp.core.covariance import covariance
        return covariance(a, b, **self._kernel)

    def _rows(self, obs):
        """obs for the core, one row per observation along its own directions (coefficients alone: one per partial), and the map from these rows to obs in the units of the data."""
        from jetgp.core.covariance import Observations as Rows
        axes, orders = np.eye(self.d), {}
        for r, (functional, factors) in enumerate(zip(obs.functionals, obs.factors)):
            if factors is not None:
                along = [v for v, times in factors for _ in range(times)]
                orders.setdefault(len(along), []).append((r, 1.0, along))
                continue
            for alpha, coefficient in functional.items():
                orders.setdefault(sum(alpha), []).append((r, coefficient, [axes[j] for j, k in enumerate(alpha) for _ in range(k)]))
        smoothness = self._kernel["smoothness"]
        if self._kernel["kernel"] == "Matern" and max(orders, default=0) > smoothness:
            raise ValueError(f"a Matern kernel with smoothness {smoothness} has no derivatives of order {max(orders)}: build the GP with smoothness={max(orders)} or more")
        blocks, where, scale = [], [], []
        for order, rows in orders.items():
            at, coefficients, along = zip(*rows)
            blocks.append((at, [np.array([v[k] for v in along]) / self.data.x_spread for k in range(order)]))
            where += at
            scale += coefficients
        W = csr_matrix((np.array(scale) * self.data.y_spread, (where, np.arange(len(where)))), (len(obs), len(where)))
        return Rows(self._normalized_points(obs.points), blocks), W

    def _train_factor(self):
        """As the core's likelihood builds the matrix: nugget, fitted noise, known noise."""
        if self._factor is None:
            train = self.data.observations
            K = self._covariance(train)
            K[np.diag_indices(len(K))] += _nugget.EPS * np.diag(K) + 10 ** (2 * self.params[-1]) * train.noise_scale + self.data.known_noise ** 2
            self._factor = cho_factor(K, lower=True)
        return self._factor

    def _normalized_points(self, X):
        return self.data.points(np.asarray(X, dtype=float))

    def _value_scale(self):
        return float(self.data.y_spread)

    def _train_vs_values(self, Xn):
        from jetgp.core.covariance import Observations as Rows
        return self._covariance(self.data.observations, Rows(Xn))

    def _reduced(self, z, W):
        """L^-1 Cov(D, obs) for the rows of obs."""
        L, low = self._train_factor()
        return (W @ solve_triangular(L, self._covariance(self.data.observations, z), lower=low).T).T

    # ------------------------------------------------------------------ what cross_values asks for (see _FastScoring)
    def _chunks(self, obs_groups, size=None):
        size = self._CHUNK if size is None else size
        stops = np.cumsum([len(g) for g in obs_groups])
        start = 0
        while start < len(obs_groups):
            stop = max(start + 1, int(np.searchsorted(stops, stops[start] - len(obs_groups[start]) + size, side="right")))
            yield obs_groups[start:stop]
            start = stop

    def _features(self, obs, Xn_ref):
        from jetgp.core.covariance import Observations as Rows
        z, W = self._rows(obs)
        return self._reduced(z, W), (W @ self._covariance(z, Rows(Xn_ref))).T * self._value_scale()

    def _priors(self, groups):
        if all((g.points == g.points[:1]).all() for g in groups):
            return super()._priors(groups)
        out = []
        for some in self._chunks(groups, 512):          # more than their own blocks, but in few calls
            z, stop = Observations._joined(some), 0
            K = self.cov(z, z, prior=True)
            for g in some:
                start, stop = stop, stop + len(g)
                out.append(K[start:stop, start:stop])
        return out

    # ------------------------------------------------------------------ the rest of what a Posterior asks for
    def cov(self, a, b, prior=False):
        z, W = self._rows(a)
        z_b, W_b = (z, W) if b is a else self._rows(b)
        C = W @ (W_b @ self._covariance(z, None if b is a else z_b).T).T
        if not prior:
            V = self._reduced(z, W)
            C -= V.T @ (V if b is a else self._reduced(z_b, W_b))
        return C

    def var(self, a, prior=False):
        out = self.prior_variances(a)
        for start in range(0, 0 if prior else len(a), self._CHUNK):
            out[start:start + self._CHUNK] -= (self._reduced(*self._rows(a[start:start + self._CHUNK])) ** 2).sum(axis=0)
        return out

    def value_variance(self, X):
        return self.model.predict(X, variance=True).variance

    def input_scales(self):
        return self.data.x_spread.copy()

    def noise_rule(self):
        return 10 ** (2 * self.params[-1]) * self.data.y_spread ** 2, 1.0 / self.data.x_spread ** 2


def add_to_gp(model, obs, values):
    """``model.add`` for observations: one ``Data`` per order of derivative, each observation along its own directions."""
    from jetgp.core import Data
    points, where, orders = [], {}, {}
    for r, (x, factors) in enumerate(zip(obs.points, obs.factors)):
        if factors is None:
            raise ValueError(f"observation {r} ({obs.labels[r]}) was built from coefficients alone; a GP takes values and derivatives along directions, such as "
                             "Observations.directional(X, V)")
        if x.tobytes() not in where:
            where[x.tobytes()] = len(points)
            points.append(x)
        along = [v for v, times in factors for _ in range(times)]
        orders.setdefault(len(along), []).append((r, where[x.tobytes()], along))
    noise = np.sqrt(np.nan_to_num(obs.noise))
    lines = []
    for order, rows in sorted(orders.items()):
        r = [row[0] for row in rows]
        lines.append(Data(values[r], along=[np.array([row[2][k] for row in rows]) for k in range(order)], at=[row[1] for row in rows], noise=noise[r]))
    return model.add(np.array(points), lines)
