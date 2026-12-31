"""
Adapters: posterior covariances of observations from a JetGP model.

The reference adapters ask the model's own ``predict(..., return_full_cov=True)`` for the joint
posterior covariance of values and partial derivatives at a set of points, and combine rows
linearly for directional derivatives. They are exact and support any derivative order the model
can predict (``predict`` raises its OTI order as needed), but slow: every call predicts every
requested derivative at every point in it. Faster adapters will follow per model; these are the
references they are tested against.

- ``PredictAdapter``: the DEGP family (DEGP, and SDEGP with ``submodel_type='degp'`` through its
  full prediction model), which predicts partial derivatives directly.
- ``GDDEGPAdapter``: GDDEGP (and SDEGP with ``submodel_type='gddegp'``), which predicts
  directional derivatives along a ray given at each test point. It gets every order-k partial
  from one ray slot by polarization: each point is repeated once per direction of a unisolvent
  set, and the partials are solved from the directional derivatives.
"""
import math

import numpy as np
from scipy.linalg import cho_factor, solve_triangular
from scipy.sparse import csr_matrix

from jetgp.active_learning.directions import direction_coefficients, order_alphas
from jetgp.active_learning.observations import Observations, spec_from_alpha
from jetgp import nugget as _nugget

# Noise standard deviation (log10, normalized units) that makes the training data irrelevant:
# with K + 1e16 I, the data term K_s^T (K + 1e16 I)^-1 K_s is ~1e-16 of the prior, so predict
# returns the prior covariance for any kernel (a far-away probe point fails for periodic ones).
_PRIOR_LOG10_NOISE = 8.0


def adapter_for(model, params):
    """The adapter for ``model``; raises NotImplementedError for models not supported yet."""
    if type(model).__module__ == "jetgp.core.gp":       # by name: the core may not be built
        from jetgp.active_learning.gp_adapter import GPAdapter
        return GPAdapter(model)
    from jetgp.full_degp.degp import degp
    from jetgp.full_gddegp.gddegp import gddegp
    from jetgp.sdegp.sdegp import sdegp

    if isinstance(model, degp):
        return FastDEGPAdapter(model, params)
    if isinstance(model, gddegp):
        return FastGDDEGPAdapter(model, params)
    if isinstance(model, sdegp) and model.submodel_type in ('degp', 'gddegp'):
        if model._full_predict_model is None:
            model._full_predict_model = model._build_full_predict_model()
        return adapter_for(model._full_predict_model, params)
    raise NotImplementedError(
        f"jetgp.active_learning does not support {type(model).__module__}."
        f"{type(model).__name__} yet (supported: jetgp.core's GP, DEGP, GDDEGP, and SDEGP with "
        "submodel_type='degp' or 'gddegp'). DDEGP and WDEGP adapters are planned.")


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
    def copies(self, alphas):
        """Test points a predict call spends on each point whose partials ``alphas`` are needed."""
        return 1

    def _joint(self, points, alphas, prior=False, n_value_only=0):
        """
        Joint covariance (posterior, or prior) of [f, d^alpha f for alpha in alphas] at points.

        Returns a matrix ordered output-major: row o * n + p is output o (0 = f, 1 + i =
        alphas[i]) at points[p], in original units. Only f is needed at the first
        ``n_value_only`` points: adapters may leave their derivative rows zero.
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
        from jetgp import utils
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
        """Rows mapping each functional (at its local point) onto the joint covariance (sparse)."""
        column = {a: 1 + i for i, a in enumerate(alphas)}
        rows, cols, coefs = [], [], []
        for r, (functional, p) in enumerate(zip(functionals, local_points)):
            for alpha, coef in functional.items():
                rows.append(r)
                cols.append(column.get(alpha, 0) * n_points + int(p))
                coefs.append(coef)
        return csr_matrix((coefs, (rows, cols)), (len(functionals), (1 + len(alphas)) * n_points))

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
        half = max(1, self.points_per_call(alphas) // (2 * self.copies(alphas)))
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
        size = max(1, self.points_per_call(alphas) // self.copies(alphas))
        out = np.empty(len(a))
        for start in range(0, len(P), size):
            pts = np.arange(start, min(start + size, len(P)))
            rows = np.flatnonzero((inverse >= pts[0]) & (inverse <= pts[-1]))
            C = self._joint(P[pts], alphas, prior)
            W = self._weights([a.functionals[r] for r in rows], inverse[rows] - start,
                              alphas, len(pts))
            out[rows] = np.ravel(W.multiply(W @ C).sum(axis=1))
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
                new_alphas = sorted(alphas | set(self._alphas(g.functionals)))
                slots = len(new_pts) * self.copies(new_alphas)
                if stop > start and slots > self.points_per_call(new_alphas) // 2:
                    break
                new_alphas = set(new_alphas)
                pts_set, alphas, stop = new_pts, new_alphas, stop + 1
            alphas = sorted(alphas)
            group = obs_groups[start:stop]
            P = np.array(sorted(pts_set))
            local = {tuple(x): k for k, x in enumerate(P)}
            ref_block = max(1, self.points_per_call(alphas) - len(P) * self.copies(alphas))
            blocks = []
            for r0 in range(0, len(X), ref_block):
                R = X[r0:r0 + ref_block]
                C = self._joint(np.vstack([R, P]), alphas, n_value_only=len(R))
                n_all = len(R) + len(P)
                Wz = [self._weights(g.functionals, [len(R) + local[tuple(x)] for x in g.points],
                                    alphas, n_all) for g in group]
                C_R = C[:len(R)]                  # f at the reference points: output 0 rows
                blocks.append([C_R @ W.T for W in Wz])
                if r0 == 0:
                    for k, W in enumerate(Wz):
                        within[start + k] = (W @ C) @ W.T
            for k in range(len(group)):
                cross[start + k] = np.vstack([b[k] for b in blocks])
            start = stop
        return cross, within

    def prior_variances(self, a):
        """
        Prior variance of each observation in a (original units, noise excluded): c^T K_0 c
        for its coefficients c over the partials, K_0 their prior covariance at one point.
        """
        C, K0 = self._at_one_point(a)
        return ((C @ K0) * C).sum(axis=1)

    def _at_one_point(self, a):
        """Coefficients of each observation in a over the partials in a, and the partials' prior
        covariance at one point (stationary kernels: the same at every point; cached)."""
        alphas = sorted({al for functional in a.functionals for al in functional})
        cache = self.__dict__.setdefault('_prior_partials_cache', {})
        key = tuple(alphas)
        if key not in cache:
            x = np.zeros((1, self.d))
            P = Observations(np.repeat(x, len(alphas), axis=0), [{al: 1.0} for al in alphas],
                             [str(al) for al in alphas], np.full(len(alphas), np.nan))
            cache[key] = self.cov(P, P, prior=True)
        index = {al: j for j, al in enumerate(alphas)}
        C = np.zeros((len(a), len(alphas)))
        for r, functional in enumerate(a.functionals):
            for al, c in functional.items():
                C[r, index[al]] += c
        return C, cache[key]

    def noise_rule(self):
        """(c, S): the model's noise of ``prod_t D_{v_t}^{a_t} f`` is
        ``c * prod_t (v_t^T diag(S) v_t)^{a_t}`` in original units (c = nugget sigma_y^2,
        S = 1 / sigma_x^2 with normalize=True; c = nugget, S = 1 otherwise)."""
        nugget = (10.0 ** self.params[-1]) ** 2
        if getattr(self.model, 'normalize', False):
            return (nugget * float(np.ravel(self.model.sigma_y)[0]) ** 2,
                    1.0 / np.ravel(self.model.sigmas_x).astype(float) ** 2)
        return nugget, np.ones(self.d)

    def noise(self, a):
        """
        Noise variance of each observation in original units: the model's noise hyperparameter
        scaled like the observation, plus the observation's known noise if given (as the models
        add ``sigma_data``). With known directions (``a.factors``), the models' rule: a
        derivative along v_t of orders a_t gets ``nugget sigma_y^2 prod_t |v_t / sigma_x|^(2 a_t)``
        (DEGP's own for partials, GDDEGP's own for directional derivatives). Without, each
        partial's noise combined like the observation.
        """
        c, S = self.noise_rule()
        known = np.array(a.noise, dtype=float)
        out = np.where(np.isnan(known), 0.0, known)
        if _nugget.EPS:
            # DEGP and GDDEGP store each observation as one row of K (a partial, or a
            # derivative along rays, times a constant), and K + EPS diag(K) gives that row EPS
            # x its prior variance: in any units, EPS x the observation's prior variance.
            # Observations a model cannot store (DEGP: directional derivatives) get the same,
            # as one row would, so condition and best_direction agree.
            out += _nugget.EPS * self.prior_variances(a)
        along = [(r, v, p) for r, factors in enumerate(a.factors) for v, p in factors or ()]
        rule = np.ones(len(a))
        if along:
            r, V, p = (np.array(column) for column in zip(*along))
            np.multiply.at(rule, r, (V ** 2 @ S) ** p)
        for r, factors in enumerate(a.factors):
            if factors is None:
                rule[r] = sum(coef ** 2 * float(np.prod(S ** np.asarray(alpha)))
                              for alpha, coef in a.functionals[r].items())
        return out + c * rule


class GDDEGPAdapter(PredictAdapter):
    """
    Posterior covariances through GDDEGP's ``predict(..., return_full_cov=True)``.

    GDDEGP predicts directional derivatives D_u^k f along a ray u given at each test point. The
    adapter gets every order-k partial from one ray slot by polarization: each point is repeated
    once per direction u_c of the simplex lattice ``{beta : |beta| = K}`` (normalized; K the highest
    order needed), and since

        D_u^k f = sum_alpha k!/alpha! u^alpha d^alpha f,

    the partials of every order k <= K follow from the D_{u_c}^k f by a linear solve (exact for
    k = K, least squares for k < K: the lattice is unisolvent for forms of degree K, hence for
    lower degrees). The directions are taken in the model's scaled inputs (each input divided by
    its spread), where the solve is well conditioned (condition number below 70 up to d = 8,
    K = 4). A point therefore costs C(d + K - 1, K) test points: d at first order.

    The model needs at least one ray slot (``n_bases >= 2``) to score derivatives. A model
    trained on values only has none unless built with ``n_bases=2``.

    Noise of new observations: as for every model (``Posterior.noise``), the models' rule by
    the observation's directions, plus any known noise: GDDEGP's own noise for directional
    derivatives of every order.

    Parameters
    ----------
    model : jetgp.full_gddegp.gddegp.gddegp
    params : ndarray
        The model's log10 hyperparameters (as passed to ``predict``).
    """

    def __init__(self, model, params):
        super().__init__(model, params)
        self.d = model.dim
        self._lattice = {}

    def directions(self, K):
        """Unit lattice directions ``{beta / |beta| : |beta| = K}`` in scaled inputs, (m, d)."""
        if K not in self._lattice:
            U = np.array(order_alphas(self.d, K), dtype=float)
            self._lattice[K] = U / np.linalg.norm(U, axis=1, keepdims=True)
        return self._lattice[K]

    def copies(self, alphas):
        order = max([sum(a) for a in alphas] + [0])
        return math.comb(self.d + order - 1, order) if order else 1

    def points_per_call(self, alphas):
        """Test points (copies included) per predict call within utils.PREDICT_MEMORY_BYTES."""
        from jetgp import utils
        orders = {sum(a) for a in alphas}
        predict_order = max(orders | {self.model.n_order})
        n_coef = utils.n_oti_coefficients(self.model.n_bases, 2 * predict_order)
        n_out = 1 + len(orders)
        t_square = utils.diag_block_size(n_coef, self.d, n_out)
        n_train = self.model.x_train.shape[0]
        per_point = 8 * (n_train * n_coef * (self.d + 5) + 2 * np.size(self.model.y_train) * n_out)
        t_train = utils.PREDICT_MEMORY_BYTES // per_point
        return int(max(2, min(t_square, t_train)))

    def _joint(self, points, alphas, prior=False, n_value_only=0):
        params = self._prior_params if prior else self.params
        n = len(points)
        if not alphas:
            out = self.model.predict(points, params, calc_cov=True, return_full_cov=True)
            return np.asarray(out[2])
        if self.model.n_bases < 2:
            raise ValueError(
                "this GDDEGP has no ray slot for derivative predictions (n_bases = "
                f"{self.model.n_bases}); build it with n_bases=2 to score derivatives")
        orders = sorted({sum(a) for a in alphas})
        U = self.directions(orders[-1])
        m = len(U)
        sigma = self.input_scales()
        # Test points: one copy of each value-only point, m copies of the others.
        n_copies = np.where(np.arange(n) < n_value_only, 1, m)
        first = np.concatenate([[0], np.cumsum(n_copies)[:-1]])
        N = int(n_copies.sum())
        X = np.repeat(points, n_copies, axis=0)
        copy = np.concatenate([np.arange(c) for c in n_copies])
        rays = (U[copy] * sigma).T                    # ray of each test point, original units
        out = self.model.predict(X, params, rays_predict=[rays], calc_cov=True,
                                 return_deriv=True, derivs_to_predict=[[[1, k]] for k in orders],
                                 return_full_cov=True)
        C = np.asarray(out[2])
        # W maps the predicted [f, D_u^k f for k in orders] (output-major over the N test
        # points) onto [f, d^alpha f for alpha in alphas] (output-major over the n points).
        W = np.zeros(((1 + len(alphas)) * n, (1 + len(orders)) * N))
        W[np.arange(n), first] = 1.0
        derived = np.arange(n_value_only, n)
        for j, k in enumerate(orders):
            order_k = order_alphas(self.d, k)
            T = np.linalg.pinv(direction_coefficients(U, order_k, k))    # scaled partials
            row_of = {a: i for i, a in enumerate(order_k)}
            for i, alpha in enumerate(alphas):
                if sum(alpha) != k:
                    continue
                coef = T[row_of[alpha]] / float(np.prod(sigma ** np.asarray(alpha)))
                for p in derived:
                    W[(1 + i) * n + p,
                      (1 + j) * N + first[p]:(1 + j) * N + first[p] + m] = coef
        return W @ C @ W.T


class _FastScoring:
    """
    ``cross_values`` from cached training terms (shared by the fast adapters).

    With D the training data, K = Cov(D, D) + noise = L L^T (normalized units) and
    V_R = L^-1 Cov(D, f(R)) for the reference points R,

        Cov(f(R), z) = k(f(R), z) - V_R^T V_z,   Cov(z, z) = k(z, z) - V_z^T V_z,

    with V_z = L^-1 k(D, z): L once per posterior, V_R once per reference set, and per
    candidate only kernel blocks against it. Subclasses provide ``_train_factor()``,
    ``_train_vs_values(Xn)`` (Cov(D, f) at normalized points), ``_chunk(P, alphas, Xn_ref)``
    (the candidates against D and R) and ``_among(P, alphas)`` (against each other: only
    needed for lists with several points).
    """

    _CHUNK = 256          # test outputs per chunk of candidates

    def _init_fast(self):
        self._factor = None
        self._kernels = {}
        self._ref = None, None                          # (reference points, V_R): one object, so that threads never pair one set's points with another's V_R

    def _value_scale(self):
        return float(np.ravel(self.model.sigma_y)[0]) if self.model.normalize else 1.0

    def _normalized_points(self, X):
        from jetgp import utils
        m = self.model
        return utils.normalize_x_data_test(X, m.sigmas_x, m.mus_x) if m.normalize else X

    def _reference_V(self, X):
        """V_R = L^-1 Cov(D, f(X)) for the reference points X, cached for the last X."""
        key = (X.shape, X.tobytes())
        known, V = self._ref
        if key != known:
            L, low = self._train_factor()
            V = solve_triangular(L, self._train_vs_values(self._normalized_points(X)), lower=low)
            self._ref = key, V
        return V

    def cross_values(self, X, obs_groups):
        """Cov(f(X), z) and Cov(z, z) for every observation list z in obs_groups (the same
        results as the predict-based adapter's)."""
        X = np.asarray(X, dtype=float)
        V_R = self._reference_V(X) * self._value_scale()
        Xn_ref = self._normalized_points(X)
        cross, within = [], []
        for groups in self._chunks(obs_groups):
            V, C = self._features(Observations._joined(groups), Xn_ref)
            C -= V_R.T @ V
            stop = 0
            for g, prior in zip(groups, self._priors(groups)):
                start, stop = stop, stop + len(g)
                cross.append(C[:, start:stop])
                within.append(prior - V[:, start:stop].T @ V[:, start:stop])
        return cross, within

    def _chunks(self, obs_groups):
        """The lists of obs_groups, as many at a time as have at most _CHUNK outputs."""
        chunk, pts, alphas = [], set(), set()
        for g in obs_groups:
            new_pts = {tuple(x) for x in g.points} - pts
            new_alphas = alphas | set(self._alphas(g.functionals))
            if chunk and (len(pts) + len(new_pts)) * self.copies(sorted(new_alphas)) > self._CHUNK:
                yield chunk
                chunk, pts, alphas = [], set(), set()
                new_pts, new_alphas = {tuple(x) for x in g.points}, set(self._alphas(g.functionals))
            chunk.append(g)
            pts |= new_pts
            alphas = new_alphas
        if chunk:
            yield chunk

    def _at_points(self, obs):
        """The distinct points and the partials of obs, and the map from these outputs to obs."""
        alphas = self._alphas(obs.functionals)
        P, local = np.unique(obs.points, axis=0, return_inverse=True)
        return P, alphas, self._weights(obs.functionals, np.ravel(local), alphas, len(P))

    def _features(self, obs, Xn_ref):
        """V = L^-1 Cov(D, obs) and the prior Cov(f(R), obs), in the units of the data."""
        P, alphas, W = self._at_points(obs)
        K_DP, K_RP, c_scale, Wmap = self._chunk(P, alphas, Xn_ref)
        W = W if Wmap is None else W @ Wmap
        to_obs = lambda K: (W @ (K * c_scale).T).T
        L, low = self._train_factor()
        return solve_triangular(L, to_obs(K_DP), lower=low), to_obs(K_RP) * self._value_scale()

    def _priors(self, groups):
        """The prior Cov(z, z) of every list z in groups."""
        everything, stops = Observations._joined(groups), np.cumsum([len(g) for g in groups])
        if all((g.points == g.points[:1]).all() for g in groups):    # the same at every point
            W, K0 = self._at_one_point(everything)
            return [W[b - len(g):b] @ K0 @ W[b - len(g):b].T for g, b in zip(groups, stops)]
        P, alphas, W = self._at_points(everything)
        K, c_scale, Wmap = self._among(P, alphas)
        W = W if Wmap is None else W @ Wmap
        K = W @ (W @ (K * np.outer(c_scale, c_scale))).T
        return [K[b - len(g):b, b - len(g):b] for g, b in zip(groups, stops)]


class FastGDDEGPAdapter(_FastScoring, GDDEGPAdapter):
    """
    GDDEGP adapter that computes only the covariance blocks scoring needs.

    Scores need Cov(f(R), z) at the reference points R and Cov(z, z) for each candidate bundle
    z. The reference adapter gets them from ``predict`` on R and the candidate points together,
    which recomputes the prior covariance among the reference points on every call. Here, with
    D the training data, K = Cov(D, D) + noise = L L^T and V_R = L^-1 Cov(D, f(R)),

        Cov(f(R), z) = k(f(R), z) - V_R^T V_z,   Cov(z, z) = k(z, z) - V_z^T V_z,

    with V_z = L^-1 k(D, z): L is computed once per posterior, V_R once per reference set,
    and each candidate costs only kernel blocks against it (as many columns as it has
    outputs). Derivatives at candidates use the same polarization as ``GDDEGPAdapter``. The
    blocks come from GDDEGP's own kernel helpers, so every kernel and order is supported.
    Tested against ``GDDEGPAdapter``.
    """

    def __init__(self, model, params):
        super().__init__(model, params)
        self._init_fast()

    # ------------------------------------------------------------------ building blocks
    def _kernel_at(self, order):
        """(oti module, kernel function) for predictions to the given order."""
        m = self.model
        order = max(order, m.n_order)
        if order not in self._kernels:
            if order == m.n_order:
                self._kernels[order] = (m.oti, m.kernel_func)
            else:
                from jetgp.kernel_funcs.kernel_funcs import KernelFactory, get_oti_module
                oti = get_oti_module(m.n_bases, order)
                factory = KernelFactory(dim=m.dim, normalize=m.normalize,
                                        differences_by_dim=m.differences_by_dim, n_order=order,
                                        smoothness_parameter=getattr(m.kernel_factory, 'alpha',
                                                                     None),
                                        oti_module=oti, sparse_diffs=False)
                self._kernels[order] = (oti, factory.create_kernel(kernel_name=m.kernel,
                                                                   kernel_type=m.kernel_type))
        return order, self._kernels[order]

    def _train_factor(self):
        """Cholesky factor of K = Cov(D, D) + noise (normalized units), as predict builds it."""
        if self._factor is None:
            from jetgp.full_gddegp import gddegp_utils
            m = self.model
            ls, sn = self.params[:-1], self.params[-1]
            phi = m.kernel_func(m.differences_by_dim, ls)
            if m.n_order == 0:
                nb, phi_exp = 0, phi.real[np.newaxis, :, :]
            else:
                nb, phi_exp = m.n_bases, phi.get_all_derivs(m.n_bases, 2 * m.n_order)
            K = gddegp_utils.rbf_kernel(phi, phi_exp, m.n_order, nb, m.flattened_der_indices,
                                        index=m.derivative_locations)
            _nugget.add(K)
            K.flat[::K.shape[0] + 1] += (10.0 ** sn) ** 2 * m.noise_scale
            K += m.sigma_data ** 2
            self._factor = cho_factor(K, lower=True)
        return self._factor

    def _normalized(self, X, rays=None):
        from jetgp import utils
        m = self.model
        if not m.normalize:
            return X, rays
        Xn = utils.normalize_x_data_test(X, m.sigmas_x, m.mus_x)
        return Xn, (None if rays is None else utils.normalize_directions_2(m.sigmas_x, [rays])[0])

    def _block(self, side_a, Xb, rays_b, orders):
        """
        Prior covariance (normalized units), shape (n_obs_a, n_out_b): observations of side_a
        against [f, D_r^k f for k in orders] at the points Xb along rays_b (output-major).
        side_a: (X, rays, locations, specs), already normalized.
        """
        from jetgp.full_gddegp import gddegp_utils
        Xa, rays_a, locs_a, specs_a = side_a
        order, (oti, kernel) = self._kernel_at(max(orders, default=0))
        derivs = [[[1, k]] for k in orders]
        locs_b = [list(range(len(Xb)))] * len(derivs)
        diff = gddegp_utils.differences_by_dim_func(
            Xa, Xb, rays_a, [rays_b] if derivs else None, locs_a, locs_b if derivs else None,
            order, oti, return_deriv=bool(derivs))
        phi = kernel(diff, self.params[:-1])
        if order > 0:
            phi_exp = phi.get_all_derivs(self.model.n_bases, 2 * order if derivs else order)
        else:
            phi_exp = phi.real[np.newaxis, :, :]
        return gddegp_utils.rbf_kernel_predictions(
            phi, phi_exp, order, self.model.n_bases, specs_a, return_deriv=bool(derivs),
            index=locs_a, common_derivs=derivs).T

    def _self_block(self, Xb, rays_b, orders):
        """Prior covariance among [f, D_r^k f for k in orders] at Xb (normalized units)."""
        from jetgp.full_gddegp import gddegp_utils
        order, (oti, kernel) = self._kernel_at(max(orders, default=0))
        derivs = [[[1, k]] for k in orders]
        locs_b = [list(range(len(Xb)))] * len(derivs)
        diff = gddegp_utils.differences_by_dim_func(
            Xb, Xb, [rays_b] if derivs else None, [rays_b] if derivs else None,
            locs_b if derivs else None, locs_b if derivs else None, order, oti,
            return_deriv=bool(derivs))
        phi = kernel(diff, self.params[:-1])
        if order > 0:
            phi_exp = phi.get_all_derivs(self.model.n_bases, 2 * order)
        else:
            phi_exp = phi.real[np.newaxis, :, :]
        return gddegp_utils.rbf_kernel_predictions(
            phi, phi_exp, order, self.model.n_bases, self.model.flattened_der_indices,
            return_deriv=bool(derivs), index=locs_b if derivs else None,
            common_derivs=derivs, calc_cov=True)

    def _train_side(self):
        m = self.model
        return (m.x_train, m.rays_list, m.derivative_locations, m.flattened_der_indices)

    def _train_vs_values(self, Xn):
        return self._block(self._train_side(), Xn, None, [])

    def _candidate_map(self, P, alphas):
        """Test points, rays (original units) and the map W from the predicted outputs
        [f, D_u^k f] at the polarization copies onto [f, d^alpha f] at P (output-major)."""
        n = len(P)
        orders = sorted({sum(a) for a in alphas})
        if not alphas:
            return P, None, orders, np.eye(n)
        if self.model.n_bases < 2:
            raise ValueError(
                "this GDDEGP has no ray slot for derivative predictions (n_bases = "
                f"{self.model.n_bases}); build it with n_bases=2 to score derivatives")
        U = self.directions(orders[-1])
        mdir = len(U)
        sigma = self.input_scales()
        N = n * mdir
        X = np.repeat(P, mdir, axis=0)
        rays = (np.tile(U, (n, 1)) * sigma).T
        W = np.zeros(((1 + len(alphas)) * n, (1 + len(orders)) * N))
        W[np.arange(n), np.arange(n) * mdir] = 1.0
        for j, k in enumerate(orders):
            order_k = order_alphas(self.d, k)
            T = np.linalg.pinv(direction_coefficients(U, order_k, k))
            row_of = {a: i for i, a in enumerate(order_k)}
            for i, alpha in enumerate(alphas):
                if sum(alpha) != k:
                    continue
                coef = T[row_of[alpha]] / float(np.prod(sigma ** np.asarray(alpha)))
                for p in range(n):
                    W[(1 + i) * n + p, (1 + j) * N + p * mdir:(1 + j) * N + (p + 1) * mdir] = coef
        return X, rays, orders, W

    def _chunk(self, P, alphas, Xn_ref):
        """Normalized blocks for candidate points P: (K_DP, K_RP), the output scale and the
        polarization map onto [f, d^alpha f]."""
        Xt, rays, orders, Wmap = self._candidate_map(P, alphas)
        Xn, raysn = self._normalized(Xt, rays)
        K_DP = self._block(self._train_side(), Xn, raysn, orders)
        K_RP = self._block((Xn_ref, None, [], []), Xn, raysn, orders)
        return K_DP, K_RP, self._value_scale(), csr_matrix(Wmap)          # every output: sigma_y

    def _among(self, P, alphas):
        """The candidate points' own block, with its scale and map as in ``_chunk``."""
        Xt, rays, orders, Wmap = self._candidate_map(P, alphas)
        K = self._self_block(*self._normalized(Xt, rays), orders)
        return K, np.full(len(K), self._value_scale()), csr_matrix(Wmap)


class FastDEGPAdapter(_FastScoring, PredictAdapter):
    """
    DEGP adapter that computes only the covariance blocks scoring needs (see ``_FastScoring``):
    the Cholesky factor of K once per posterior, V_R once per reference set, and per candidate
    only kernel blocks against it, from DEGP's own kernel helpers (every kernel and order).
    DEGP predicts partial derivatives directly, so no polarization is needed. Also used for
    SDEGP ``'degp'`` (through its full DEGP). Tested against ``PredictAdapter``.
    """

    def __init__(self, model, params):
        super().__init__(model, params)
        self._init_fast()

    def _kernel_at(self, order):
        m = self.model
        order = max(order, m.n_order)
        if order not in self._kernels:
            if order == m.n_order:
                self._kernels[order] = (m.oti, m.kernel_func)
            else:
                from jetgp.kernel_funcs.kernel_funcs import KernelFactory, get_oti_module
                oti = get_oti_module(m.n_bases, order)
                factory = KernelFactory(dim=m.n_bases, normalize=m.normalize,
                                        differences_by_dim=m.differences_by_dim, n_order=order,
                                        smoothness_parameter=getattr(m.kernel_factory, 'alpha',
                                                                     None),
                                        oti_module=oti)
                self._kernels[order] = (oti, factory.create_kernel(kernel_name=m.kernel,
                                                                   kernel_type=m.kernel_type))
        return order, self._kernels[order]

    def _train_factor(self):
        """Cholesky factor of K = Cov(D, D) + noise (normalized units), as predict builds it."""
        if self._factor is None:
            from jetgp.full_degp import degp_utils
            m = self.model
            ls, sn = self.params[:-1], self.params[-1]
            phi = m.kernel_func(m.differences_by_dim, ls)
            phi_exp = (phi.get_all_derivs(m.n_bases, 2 * m.n_order) if m.n_order > 0
                       else phi.real[np.newaxis, :, :])
            K = degp_utils.rbf_kernel(phi, phi_exp, m.n_order, m.n_bases,
                                      m.flattened_der_indices, m.powers,
                                      index=m.derivative_locations)
            _nugget.add(K)
            K.flat[::K.shape[0] + 1] += (10.0 ** sn) ** 2
            K += m.sigma_data ** 2
            self._factor = cho_factor(K, lower=True)
        return self._factor

    def _block(self, side_a, Xb, specs_b, calc_cov=False):
        """Prior covariance (normalized units) between side_a's observations and the outputs
        [f, d^spec f for spec in specs_b] at Xb, as DEGP's predict builds it: (n_obs_a, n_out_b),
        or (n_out_b, n_out_b) among Xb's outputs with calc_cov=True."""
        from jetgp import utils
        from jetgp.full_degp import degp_utils
        m = self.model
        Xa, specs_a, powers_a, locs_a = side_a
        deriv = bool(specs_b)
        order, (oti, kernel) = self._kernel_at(
            max([sum(p for _, p in sp) for sp in specs_b] + [0]))
        if not deriv:
            order, (oti, kernel) = self._kernel_at(m.n_order)
        diff = degp_utils.differences_by_dim_func(Xa, Xb, order, oti, return_deriv=deriv)
        phi = kernel(diff, self.params[:-1])
        if order > 0:
            phi_exp = phi.get_all_derivs(m.n_bases, 2 * order if (deriv or calc_cov) else order)
        else:
            phi_exp = phi.real[np.newaxis, :, :]
        powers_predict = (utils.build_companion_array_predict(m.n_bases, order, specs_b)
                          if deriv else None)
        if calc_cov:
            locs = [list(range(len(Xb))) for _ in specs_b] if deriv else None
            return degp_utils.rbf_kernel_predictions(
                phi, phi_exp, order, m.n_bases, m.flattened_der_indices, m.powers,
                return_deriv=deriv, index=locs, common_derivs=specs_b, calc_cov=True,
                powers_predict=powers_predict)
        return degp_utils.rbf_kernel_predictions(
            phi, phi_exp, order, m.n_bases, specs_a, powers_a, return_deriv=deriv,
            index=locs_a, common_derivs=specs_b, powers_predict=powers_predict)

    def _train_side(self):
        m = self.model
        return (m.x_train, m.flattened_der_indices, m.powers, m.derivative_locations)

    def _values_side(self, Xn):
        from jetgp import utils
        return (Xn, [], utils.build_companion_array(self.model.n_bases, self.model.n_order, []),
                [])

    def _train_vs_values(self, Xn):
        return self._block(self._train_side(), Xn, [])

    def _chunk(self, P, alphas, Xn_ref):
        specs = [spec_from_alpha(a) for a in alphas]
        Pn = self._normalized_points(P)
        K_DP = self._block(self._train_side(), Pn, specs)
        K_RP = self._block(self._values_side(Xn_ref), Pn, specs)
        return K_DP, K_RP, self._output_scale(P, alphas), None

    def _among(self, P, alphas):
        Pn = self._normalized_points(P)
        K = self._block((Pn, None, None, None), Pn, [spec_from_alpha(a) for a in alphas],
                        calc_cov=True)
        return K, self._output_scale(P, alphas), None

    def _output_scale(self, P, alphas):
        """To original units: sigma_y / prod sigma_x^alpha (each output at P)."""
        m = self.model
        sy = self._value_scale()
        sx = np.ravel(m.sigmas_x) if m.normalize else np.ones(self.d)
        per_output = [sy] + [sy / float(np.prod(sx ** np.asarray(a))) for a in alphas]
        return np.repeat(per_output, len(P))


class ConditionedAdapter:
    """
    The posterior of another adapter after observations ``Z`` (with their noise), by a rank-k
    update of every covariance:

        Cov_Z(a, b) = Cov(a, b) - Cov(a, Z) (Cov(Z, Z) + N_Z)^-1 Cov(Z, b).

    Hyperparameters stay fixed, so no observed values are needed. The prior is unchanged.
    ``Posterior.condition`` builds it, with ``prior_Z`` the prior variances of Z: observations
    of Z already known (``directions._solve``) change nothing. Conditioning again extends ``Z``
    (no nesting).
    """

    def __init__(self, base, Z, prior_Z):
        from jetgp.active_learning.directions import _root
        self.base = base
        self.Z = Z
        self.d = base.d
        S = base.cov(Z, Z) + np.diag(base.noise(Z))
        self._T = _root(S, prior_Z)

    def _reduced(self, a):
        """G with G_a G_b^T = Cov(a, Z) (Z, Z)^-1 Cov(Z, b): what Z takes off Cov(a, b)."""
        return self.base.cov(a, self.Z) @ self._T

    def cov(self, a, b, prior=False):
        if prior:
            return self.base.cov(a, b, prior=True)
        Ga = self._reduced(a)
        return self.base.cov(a, b) - Ga @ (Ga if b is a else self._reduced(b)).T

    def var(self, a, prior=False):
        if prior:
            return self.base.var(a, prior=True)
        return self.base.var(a) - (self._reduced(a) ** 2).sum(axis=1)

    def value_variance(self, X):
        return self.base.value_variance(X) - (self._reduced(Observations.value(X)) ** 2).sum(axis=1)

    def cross_values(self, X, obs_groups):
        cross, within = self.base.cross_values(X, obs_groups)
        Gf = self._reduced(Observations.value(X))
        G = self._reduced(Observations._joined(obs_groups))          # all candidates at once
        stop = 0
        for i, g in enumerate(obs_groups):
            start, stop = stop, stop + len(g)
            cross[i] = cross[i] - Gf @ G[start:stop].T
            within[i] = within[i] - G[start:stop] @ G[start:stop].T
        return cross, within

    def noise(self, a):
        return self.base.noise(a)

    def noise_rule(self):
        return self.base.noise_rule()

    def input_scales(self):
        return self.base.input_scales()
