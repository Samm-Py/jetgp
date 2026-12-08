"""
Adapters: posterior covariances of observations from a JetGP model.

``PredictAdapter`` is the reference adapter for the DEGP family (DEGP, and SDEGP with
``submodel_type='degp'`` through its full prediction model). It asks the model's own
``predict(..., return_full_cov=True)`` for the joint posterior covariance of values and partial
derivatives at a set of points, and combines rows linearly for directional derivatives. It is
exact and supports any derivative order the model can predict (``predict`` raises its OTI order
as needed), but slow: every call predicts every requested derivative at every point in it.
Faster adapters will follow per model; this one is the reference they are tested against.
"""
import math

import numpy as np

import jetgp.utils as utils
from jetgp.active_learning.observations import spec_from_alpha

# Noise standard deviation (log10, normalized units) that makes the training data irrelevant:
# with K + 1e16 I, the data term K_s^T (K + 1e16 I)^-1 K_s is ~1e-16 of the prior, so predict
# returns the prior covariance for any kernel (a far-away probe point fails for periodic ones).
_PRIOR_LOG10_NOISE = 8.0


def adapter_for(model, params):
    """The adapter for ``model``; raises NotImplementedError for models not supported yet."""
    from jetgp.full_degp.degp import degp
    from jetgp.sdegp.sdegp import sdegp

    if isinstance(model, degp):
        return PredictAdapter(model, params)
    if isinstance(model, sdegp) and model.submodel_type == 'degp':
        if model._full_predict_model is None:
            model._full_predict_model = model._build_full_predict_model()
        return PredictAdapter(model._full_predict_model, params)
    raise NotImplementedError(
        f"jetgp.active_learning does not support {type(model).__module__}."
        f"{type(model).__name__} yet (supported: DEGP, and SDEGP with submodel_type='degp'). "
        "GDDEGP, DDEGP and WDEGP adapters are planned.")


class PredictAdapter:
    """
    Posterior covariances through ``predict(..., return_full_cov=True)`` (DEGP family).

    Parameters
    ----------
    model : jetgp.full_degp.degp.degp
    params : ndarray
        The model's log10 hyperparameters (as passed to ``predict``).
    """

    def __init__(self, model, params):
        self.model = model
        self.params = np.asarray(params, dtype=float)
        self.d = model.n_bases
        self._prior_params = self.params.copy()
        self._prior_params[-1] = _PRIOR_LOG10_NOISE

    # ------------------------------------------------------------------ predict calls
    def _joint(self, points, alphas, prior=False):
        """
        Joint covariance (posterior, or prior) of [f, d^alpha f for alpha in alphas] at points.

        Returns a matrix ordered output-major: row o * n + p is output o (0 = f, 1 + i =
        alphas[i]) at points[p], in original units.
        """
        params = self._prior_params if prior else self.params
        if alphas:
            out = self.model.predict(points, params, calc_cov=True, return_deriv=True,
                                     derivs_to_predict=[spec_from_alpha(a) for a in alphas],
                                     return_full_cov=True)
        else:
            out = self.model.predict(points, params, calc_cov=True, return_full_cov=True)
        return np.asarray(out[2])

    def points_per_call(self, alphas):
        """Test points per predict call so its arrays stay within utils.PREDICT_MEMORY_BYTES."""
        order = max([sum(a) for a in alphas] + [0])
        predict_order = max(order, self.model.n_order)
        n_coef = utils.n_oti_coefficients(self.d, 2 * predict_order)
        n_out = 1 + len(alphas)
        t_square = utils.diag_block_size(n_coef, self.d, n_out)          # t x t test arrays
        n_train = self.model.x_train.shape[0]
        per_point = 8 * (n_train * n_coef * (self.d + 5) + 2 * np.size(self.model.y_train) * n_out)
        t_train = utils.PREDICT_MEMORY_BYTES // per_point                # train x t arrays
        return int(max(2, min(t_square, t_train)))

    @staticmethod
    def _weights(functionals, local_points, alphas, n_points):
        """Rows mapping each functional (at its local point) onto the joint covariance."""
        column = {a: 1 + i for i, a in enumerate(alphas)}
        W = np.zeros((len(functionals), (1 + len(alphas)) * n_points))
        for r, (functional, p) in enumerate(zip(functionals, local_points)):
            for alpha, coef in functional.items():
                o = column.get(alpha, 0) if any(alpha) else 0
                W[r, o * n_points + p] += coef
        return W

    @staticmethod
    def _alphas(functionals):
        return sorted({a for f in functionals for a in f if any(a)})

    # ------------------------------------------------------------------ covariances
    def cov(self, a, b, prior=False):
        """Covariance between observation lists a and b (posterior unless prior=True)."""
        P, inverse = np.unique(np.vstack([a.points, b.points]), axis=0, return_inverse=True)
        inverse = np.ravel(inverse)
        ia, ib = inverse[:len(a)], inverse[len(a):]
        alphas = self._alphas(a.functionals + b.functionals)
        half = max(1, self.points_per_call(alphas) // 2)
        blocks = np.array_split(np.arange(len(P)), math.ceil(len(P) / half))
        block_of = np.empty(len(P), dtype=int)
        for i, blk in enumerate(blocks):
            block_of[blk] = i
        out = np.zeros((len(a), len(b)))
        for i in range(len(blocks)):
            for j in range(i, len(blocks)):
                pts = blocks[i] if i == j else np.concatenate([blocks[i], blocks[j]])
                local = {int(p): k for k, p in enumerate(pts)}
                rows = [r for r in range(len(a)) if block_of[ia[r]] in (i, j)]
                cols = [c for c in range(len(b)) if block_of[ib[c]] in (i, j)]
                if not rows or not cols:
                    continue
                C = self._joint(P[pts], alphas, prior)
                Wa = self._weights([a.functionals[r] for r in rows],
                                   [local[int(ia[r])] for r in rows], alphas, len(pts))
                Wb = self._weights([b.functionals[c] for c in cols],
                                   [local[int(ib[c])] for c in cols], alphas, len(pts))
                out[np.ix_(rows, cols)] = Wa @ C @ Wb.T
        return out

    def var(self, a, prior=False):
        """Variance of each observation in a (posterior unless prior=True)."""
        P, inverse = np.unique(a.points, axis=0, return_inverse=True)
        inverse = np.ravel(inverse)
        alphas = self._alphas(a.functionals)
        size = self.points_per_call(alphas)
        out = np.empty(len(a))
        for start in range(0, len(P), size):
            pts = np.arange(start, min(start + size, len(P)))
            rows = np.flatnonzero((inverse >= pts[0]) & (inverse <= pts[-1]))
            C = self._joint(P[pts], alphas, prior)
            W = self._weights([a.functionals[r] for r in rows], inverse[rows] - start,
                              alphas, len(pts))
            out[rows] = np.einsum('ij,jk,ik->i', W, C, W)
        return out

    def input_scales(self):
        """
        Spread of each input in the training data: the model's sigmas_x when it normalizes,
        else the standard deviation of its training inputs (1 where an input is constant).
        Lengths measured in these units do not change when an input's units change.
        """
        if getattr(self.model, 'normalize', False):
            return np.ravel(self.model.sigmas_x).astype(float)
        s = np.std(np.asarray(self.model.x_train, dtype=float), axis=0)
        return np.where(s > 0, s, 1.0)

    def value_variance(self, X):
        """Posterior variance of f at the points X (predict's fast diagonal path)."""
        return np.ravel(self.model.predict(X, self.params, calc_cov=True)[1])

    def cross_values(self, X, obs_groups):
        """
        Cov(f(X), z) for every observation list in obs_groups, and Cov(z, z) within each.

        Returns two lists: (n_X x len(z)) cross-covariances and (len(z) x len(z)) covariances.
        Candidates are grouped so each predict call holds a block of X plus a group of
        candidate points.
        """
        cross = [None] * len(obs_groups)
        within = [None] * len(obs_groups)
        start = 0
        while start < len(obs_groups):
            # grow a group of candidates while their points fit in half a call
            stop, pts_set, alphas = start, set(), set()
            while stop < len(obs_groups):
                g = obs_groups[stop]
                new_pts = pts_set | {tuple(x) for x in g.points}
                new_alphas = alphas | set(self._alphas(g.functionals))
                if stop > start and len(new_pts) > self.points_per_call(sorted(new_alphas)) // 2:
                    break
                pts_set, alphas, stop = new_pts, new_alphas, stop + 1
            alphas = sorted(alphas)
            group = obs_groups[start:stop]
            P = np.array(sorted(pts_set))
            local = {tuple(x): k for k, x in enumerate(P)}
            ref_block = max(1, self.points_per_call(alphas) - len(P))
            blocks = []
            for r0 in range(0, len(X), ref_block):
                R = X[r0:r0 + ref_block]
                C = self._joint(np.vstack([R, P]), alphas)
                n_all = len(R) + len(P)
                Wr = self._weights([{(0,) * self.d: 1.0}] * len(R), range(len(R)), alphas, n_all)
                Wz = [self._weights(g.functionals, [len(R) + local[tuple(x)] for x in g.points],
                                    alphas, n_all) for g in group]
                blocks.append([Wr @ C @ W.T for W in Wz])
                if r0 == 0:
                    for k, W in enumerate(Wz):
                        within[start + k] = W @ C @ W.T
            for k in range(len(group)):
                cross[start + k] = np.vstack([b[k] for b in blocks])
            start = stop
        return cross, within

    def noise(self, a):
        """
        Noise variance of each observation in original units: the given one, or the model's
        noise hyperparameter (normalized units) scaled like the observation.
        """
        nugget = (10.0 ** self.params[-1]) ** 2
        normalize = getattr(self.model, 'normalize', False)
        out = np.array(a.noise, dtype=float)
        for r, functional in enumerate(a.functionals):
            if not np.isnan(out[r]):
                continue
            total = 0.0
            for alpha, coef in functional.items():
                scale = 1.0
                if normalize:
                    scale = float(np.ravel(self.model.sigma_y)[0])
                    sigmas_x = np.ravel(self.model.sigmas_x)
                    for j, p in enumerate(alpha):
                        scale /= float(sigmas_x[j]) ** p
                total += coef ** 2 * scale ** 2
            out[r] = nugget * total
        return out
