"""
Active learning on a GP of the new core (:class:`jetgp.core.GP`): its posterior covariances, and adding observations to it.
"""
from copy import copy

import numpy as np
from scipy.linalg import cho_factor, solve_triangular

from jetgp import nugget as _nugget
from jetgp.active_learning.adapters import PredictAdapter, _FastScoring


class GPAdapter(_FastScoring, PredictAdapter):
    """
    Scores from the covariance matrices of ``jetgp.core`` (see ``_FastScoring``): the Cholesky factor of the training data once per posterior, and per
    candidate only its covariances with the data, the reference points and itself. Any directions in the data, SE and Matern.

    It works with the GP as it is now: training or changing that GP later does not change these scores.
    """

    _CHUNK = 2048                                       # outputs (points x derivatives asked for) at once; ``copies`` counts them per point

    def __init__(self, model):
        self.model = copy(model)
        settings = self.model._trained()                # one object: another thread may be training the user's GP
        self.params, self.data = settings.x.copy(), settings.data
        self.d = len(self.data.x_spread)
        kernel = self.model._options
        self._kernel = dict(theta=np.broadcast_to(10 ** self.params[:-2], (self.d,)), signal_variance=10 ** (2 * self.params[-2]), kernel=kernel["kernel"],
                            smoothness=kernel["smoothness"])
        self._init_fast()

    def copies(self, alphas):
        return 1 + len(alphas)

    def points_per_call(self, alphas):
        return 2 * self._CHUNK

    # ------------------------------------------------------------------ blocks of covariances, for normalized data
    def _covariance(self, a, b=None):
        from jetgp.core.covariance import covariance
        return covariance(a, b, **self._kernel)

    def _outputs(self, Xn, alphas=()):
        """f at every point of Xn, then each partial derivative at every point, and what turns them into the units of the data."""
        from jetgp.core.covariance import Observations
        order, smoothness = max([sum(a) for a in alphas], default=0), self._kernel["smoothness"]
        if self._kernel["kernel"] == "Matern" and order > smoothness:
            raise ValueError(f"a Matern kernel with smoothness {smoothness} has no derivatives of order {order}: build the GP with smoothness={order} or more")
        axes, every, spread = np.eye(self.d), range(len(Xn)), self.data.x_spread
        blocks = [(every, [])] + [(every, [axes[j] for j, k in enumerate(a) for _ in range(k)]) for a in alphas]
        scale = [self.data.y_spread] + [self.data.y_spread / np.prod(spread ** np.asarray(a)) for a in alphas]
        return Observations(Xn, blocks), np.repeat(scale, len(Xn))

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
        return self._covariance(self.data.observations, self._outputs(Xn)[0])

    def _chunk(self, P, alphas, Xn_ref):
        z, scale = self._outputs(self._normalized_points(P), alphas)
        return self._covariance(self.data.observations, z), self._covariance(self._outputs(Xn_ref)[0], z), self._covariance(z), scale, None

    def _joint(self, points, alphas, prior=False, n_value_only=0):
        z, scale = self._outputs(self._normalized_points(points), alphas)
        C = self._covariance(z)
        if not prior:
            L, low = self._train_factor()
            V = solve_triangular(L, self._covariance(self.data.observations, z), lower=low)
            C = C - V.T @ V
        return C * np.outer(scale, scale)

    # ------------------------------------------------------------------ the rest of what a Posterior asks for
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
