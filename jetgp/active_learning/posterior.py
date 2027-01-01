"""
Posterior covariances, MSE and IMSE for observations of a trained JetGP model.

The criteria use only covariances: for fixed hyperparameters the posterior variance does not
depend on observed values, so scoring a candidate needs no fantasy (made-up) values. The
reduction in the posterior variance of f at a point r from new observations z (with noise
covariance N) is

    c(r)^T (S + N)^-1 c(r),   c(r) = Cov_n(f(r), z),   S = Cov_n(z, z),

and IMSE averages it over reference points r with weights w.
"""
import math

import numpy as np
from scipy.linalg import eigh

from jetgp.active_learning import directions as _dirs
from jetgp import nugget as _nugget
from jetgp.active_learning.adapters import adapter_for
from jetgp.active_learning.observations import Observations, _points
from jetgp.threads import blas_limited


def _quadratic_form_sum(C, S, weights, prior):
    """
    sum_r w_r C[r] S^+ C[r]^T for S = Cov(Z, Z) + noise, without Z's known directions
    (``prior``: Z's prior variances; see ``directions._solve``).
    """
    return float(np.sum(weights * ((C @ _dirs._root(S, prior)) ** 2).sum(axis=1)))


class Posterior:
    """
    The posterior of a trained model, for scoring observations.

    Parameters
    ----------
    model : JetGP model
        Supported: :class:`jetgp.core.GP`, DEGP, GDDEGP, and SDEGP with ``submodel_type='degp'``
        or ``'gddegp'`` (through its full prediction model). Other models raise
        NotImplementedError.
    params : ndarray
        The model's log10 hyperparameters, as passed to ``predict`` (for example
        ``model.optimize_hyperparameters(...)``'s result). Leave it out for a ``jetgp.core.GP``,
        which remembers its own: ``Posterior(model.fit())``. Training that GP again later does not
        change this posterior.

    Notes
    -----
    All covariances are in original units (those of ``predict``). Hyperparameters stay fixed:
    retraining them on new data is the caller's choice.

    While a score is computed, BLAS uses at most one thread per physical core (``jetgp.threads``), as
    in training and prediction; this includes functions of yours that it calls (``given``, ``objective``).

    Examples
    --------
    >>> post = Posterior(model, params)                                # doctest: +SKIP
    >>> z = Observations.value(x) + Observations.gradient(x)           # doctest: +SKIP
    >>> post.cov(z)                  # posterior covariance of the bundle   # doctest: +SKIP
    >>> ref = post.reference(X_ref)                                    # doctest: +SKIP
    >>> ref.imse_reduction(z)        # integrated variance it would remove  # doctest: +SKIP
    """

    def __init__(self, model, params=None):
        self.model = model
        gp = type(model).__module__ == "jetgp.core.gp"
        if gp != (params is None):
            raise TypeError("a jetgp.core.GP remembers its hyperparameters: Posterior(model)" if gp else
                            "this model needs its hyperparameters: Posterior(model, params)")
        self._adapter = adapter_for(model, None if gp else np.asarray(params, dtype=float))
        self.params = self._adapter.params
        self._mse_scale = {}
        self._prior_partials = {}

    @blas_limited
    def condition(self, obs):
        """
        The posterior as if ``obs`` were observed too (a new ``Posterior``; this one is unchanged).

        A rank-k update of every covariance, Cov(a, b) - Cov(a, z) (Cov(z, z) + N)^-1 Cov(z, b),
        with the observations' noise N (the model's, plus their known ``noise``). Hyperparameters
        stay fixed, so no values are needed: scores of a next observation after ``obs``, for
        batches (pick, condition, pick again) and lookahead. Conditioning again extends the list:
        ``post.condition(z1).condition(z2)`` equals ``post.condition(z1 + z2)``. The prior, and
        so the MSE scale, is unchanged. Observations the posterior already knows (posterior
        variance plus noise below 1e-10 of their prior variance, such as a value at a training
        point when the noise is negligible) change nothing.

        Examples
        --------
        >>> post2 = post.condition(Observations.directional(x, v1[None]))  # doctest: +SKIP
        >>> v2, gain2 = post2.reference(X_ref).best_direction(x)            # doctest: +SKIP
        """
        from jetgp.active_learning.adapters import ConditionedAdapter
        if not isinstance(obs, Observations):
            raise TypeError("condition takes Observations")
        if len(obs) == 0:
            return self
        base, Z = self._adapter, obs
        if isinstance(base, ConditionedAdapter):
            base, Z = base.base, base.Z + obs
        new = object.__new__(Posterior)
        new.model, new.params = self.model, self.params
        new._adapter = ConditionedAdapter(base, Z, self._prior_variances(Z))
        new._mse_scale = self._mse_scale                     # prior quantities: shared
        new._prior_partials = self._prior_partials
        return new

    def _prior_variances(self, obs):
        """
        Prior variance of each observation in ``obs`` (noise excluded): c^T K_0 c for its
        coefficients c over the partial derivatives, with K_0 their prior covariance at one
        point. The kernels are stationary, so K_0 does not depend on the point; it is cached per
        set of partials and shared with conditioned posteriors (the prior does not change).
        """
        alphas = sorted({a for functional in obs.functionals for a in functional})
        key = tuple(alphas)
        if key not in self._prior_partials:
            x = np.zeros((1, self._adapter.d))
            self._prior_partials[key] = self.prior_cov(_dirs.partials_at(x, alphas))
        K0 = self._prior_partials[key]
        index = {a: j for j, a in enumerate(alphas)}
        W = np.zeros((len(obs), len(alphas)))
        for r, functional in enumerate(obs.functionals):
            for a, c in functional.items():
                W[r, index[a]] += c
        return ((W @ K0) * W).sum(axis=1)

    def add(self, obs, values):
        """
        The posterior after observing ``obs`` at ``values``: the model rebuilt with them (a new
        ``Posterior``; this one and its model are unchanged).

        The new model holds the training data plus ``obs`` and keeps this model's
        normalization (``normalization=model.normalization``), so with the same
        hyperparameters it is the same GP: its covariances equal ``self.condition(obs)``'s,
        and its mean now uses the values. Retraining the hyperparameters on the new data stays
        the caller's choice (``post2.model.optimize_hyperparameters(...)``, then
        ``Posterior(post2.model, ...)``); they stay in the same units across an
        active-learning loop.

        Supported: ``jetgp.core.GP`` (its ``add``), DEGP, GDDEGP, and SDEGP with
        ``submodel_type='degp'`` or ``'gddegp'`` (rebuilt with the same settings and partitioned
        again; prediction, and so the posterior, is its full model's).

        Parameters
        ----------
        obs : Observations
            Function values at new points, and derivatives at training points or at new points
            whose value is in ``obs`` too (``n_order`` and ``der_indices`` grow as needed).

            - **jetgp.core.GP**: values and derivatives up to order 6 along any directions, at any
              points, with or without the value there; the same observation may be added again.
              Its next ``fit()`` normalizes all the data anew. A GP of exact data
              (``noise=0``) stays one, unless ``obs`` has a noise.
            - **DEGP**: single partial derivatives of any order, mixed included. A directional
              derivative along a coordinate axis, ``v = c e_j``, is the partial along x_j
              (value / c^k, noise / c^(2k)); other directions need a GDDEGP.
            - **GDDEGP**: directional derivatives of any order along any direction, and jets
              (``Observations.jet``), several directions per point. A point's k-th direction
              takes ray type k (new types as needed); a direction parallel to a ray already at
              that point joins it. Higher-order and mixed terms need the first-order derivative
              along each of their directions at that point (in the data or in ``obs``: GDDEGP
              places a ray where its first-order derivative is observed).

            Known ``noise`` becomes ``sigma_data`` of its rows (added to the model's noise, as
            in scoring).
        values : ndarray of shape (len(obs),)
            The observed value of each observation, in original units.

        Returns
        -------
        Posterior
            ``post2.model`` (the rebuilt model) and ``post2.params`` (this posterior's
            hyperparameters).

        Raises
        ------
        ValueError
            For a directional derivative off the axes (DEGP), a derivative at a new point
            without its value, a higher-order or mixed derivative along a direction without
            its first-order derivative at that point (GDDEGP), an observation already in the
            data (replicates are not supported),
            ``values`` of the wrong length, and a conditioned posterior (its conditioning
            has no values: add first, condition after).

        Notes
        -----
        With ``normalize=True`` the rebuilt model keeps the old statistics (input means and
        spreads, output mean and spread), not the new data's: its prior mean stays the old
        output mean, and retraining happens in the old units. To renormalize, build a model
        on the combined data yourself and retrain it. Raising the order switches every
        kernel entry to a larger OTI module (slower; its first use compiles it).

        Examples
        --------
        >>> z = Observations.value(x_new) + Observations.gradient(x_new)    # doctest: +SKIP
        >>> post2 = post.add(z, f_and_gradient(x_new))                      # doctest: +SKIP
        >>> post2.model.predict(X_test, post2.params)                       # doctest: +SKIP
        """
        if not isinstance(obs, Observations):
            raise TypeError("add takes Observations")
        if self.conditioned_on is not None:
            raise ValueError(
                "add needs a value for every observation, and this posterior is conditioned on "
                "observations without values: call add on the unconditioned posterior, then "
                "condition the result again")
        values = np.asarray(values, dtype=float)
        if values.shape != (len(obs),):
            raise ValueError(f"values needs one value per observation, shape ({len(obs)},); got "
                             f"shape {values.shape}")
        if not np.all(np.isfinite(values)):
            raise ValueError("values must be finite")
        if len(obs) == 0:
            return self
        adapter = self._adapter
        if type(self.model).__module__ == "jetgp.core.gp":
            from jetgp.active_learning.gp_adapter import add_to_gp
            return Posterior(add_to_gp(adapter.model, obs, values))
        from jetgp.active_learning.adapters import GDDEGPAdapter, PredictAdapter
        from jetgp.active_learning.rebuild import add_to_gddegp, add_to_model
        if isinstance(adapter, GDDEGPAdapter):
            model, params = add_to_gddegp(self.model, self.params, adapter.model, obs, values)
        elif isinstance(adapter, PredictAdapter):
            model, params = add_to_model(self.model, self.params, adapter.model, obs, values)
        else:
            raise NotImplementedError(f"add does not support {type(self.model).__name__}")
        return Posterior(model, params)

    @property
    def conditioned_on(self):
        """The observations this posterior is conditioned on beyond the training data, or None."""
        from jetgp.active_learning.adapters import ConditionedAdapter
        return self._adapter.Z if isinstance(self._adapter, ConditionedAdapter) else None

    @blas_limited
    def cov(self, a, b=None):
        """
        Posterior covariance between observation lists ``a`` and ``b`` (``b`` defaults to
        ``a``), shape (len(a), len(b)).
        """
        return self._adapter.cov(a, a if b is None else b)

    @blas_limited
    def prior_cov(self, a, b=None):
        """Prior covariance (before any training data) between ``a`` and ``b``."""
        return self._adapter.cov(a, a if b is None else b, prior=True)

    @blas_limited
    def var(self, a):
        """Posterior variance of each observation in ``a``."""
        return self._adapter.var(a)

    def noise(self, a):
        """
        Noise variance of each observation in ``a`` (original units): the model's noise
        hyperparameter scaled like the observation, plus the observation's known ``noise`` if
        given, as the models add ``sigma_data``. The hyperparameter term follows the models'
        rule by the observation's directions (``a.factors``): ``prod_t D_{v_t}^{a_t} f`` gets
        ``sigma_y^2 10^(2 params[-1]) prod_t |v_t / sigma_x|^(2 a_t)``, DEGP's own noise for
        partial derivatives and GDDEGP's own for directional derivatives of every order
        (sigma_y = sigma_x = 1 without normalization). Observations built from coefficients
        alone (``factors`` None) get each partial's noise combined like the observation.
        """
        return self._adapter.noise(a)

    @blas_limited
    def mse(self, a):
        """
        Relative posterior variance of each observation in ``a`` (the MSE criterion).

        Values: Var_n(f(x)) / Var_0(f), the fraction of the prior variance left.
        Derivatives are measured in the model's scaled inputs (each input divided by its spread
        in the training data, ``sigmas_x``), so the score does not depend on the units of the
        inputs or of the output. For an order-k derivative z = sum_alpha c_alpha d^alpha f with
        coefficients c~ in scaled inputs,

            MSE(z) = Var_n(z) / (||c~||^2 * s_k),   ||c~||^2 = sum_alpha c~_alpha^2 alpha!/k!,

        where ||.|| is the Bombieri-Weyl norm (a unit-direction derivative D_v^k f has norm 1,
        so the length of v does not matter) and s_k is the largest prior variance per unit norm
        of any order-k derivative. At first order this is the group's rho = v^T H v /
        lambda_max(H_0), in scaled inputs.

        Ranking values against derivatives with these scores is a convention, not a measure of
        information: use IMSE (``reference(...).imse_reduction``) to compare observation types.
        """
        var = self.var(a)
        sigma = self._adapter.input_scales()
        out = np.empty(len(a))
        for r, (functional, k) in enumerate(zip(a.functionals, a.orders)):
            norm2 = sum((c / _scaled(alpha, sigma)) ** 2 * _weyl(alpha)
                        for alpha, c in functional.items())
            out[r] = var[r] / (norm2 * self._order_scale(k))
        return out

    def best_direction(self, x, order=1, given=None, allowed=None):
        """
        Direction of the order-k directional derivative at x with the largest MSE score.

        Maximizes the MSE score of D_v^k f(x) (conditioned on ``given``) over directions v,
        measured in the model's scaled inputs as in ``mse``, so the answer does not depend on
        the units of the inputs. At first order it is the top eigenvector of the posterior
        gradient covariance in scaled inputs; higher orders are maximized numerically on the
        unit sphere. The returned v is a unit vector in original units, and
        ``mse(Observations.directional(x, v[None], order))`` equals the returned score.

        Parameters
        ----------
        x : ndarray of shape (1, d)
            The point.
        order : int, default=1
        given : Observations, optional
            Observations assumed made first (for example ``Observations.value(x)``); the
            variance is conditioned on them.
        allowed : ndarray of shape (m, d), optional
            Score only these directions (rows used as given) and return the best.

        Returns
        -------
        v : ndarray of shape (d,)
            Unit direction (or the chosen row of ``allowed``).
        score : float
            Its MSE score.
        """
        V, scores = self.best_directions(x, order, None if given is None else (lambda _: given),
                                         allowed)
        return V[0], float(scores[0])

    @blas_limited
    def best_directions(self, X, order=1, given=None, allowed=None):
        """
        ``best_direction`` at every point of X (n, d). ``given`` is None or a callable
        ``given(x) -> Observations`` for the point x (shape (1, d)). Returns (V, scores).
        """
        X = _points(X)
        alphas = _dirs.order_alphas(X.shape[1], order)
        scale = self._order_scale(order)
        sigma = self._adapter.input_scales()
        # Partials in scaled inputs: d~^alpha f = prod(sigma^alpha) d^alpha f.
        D = np.diag([_scaled(a, sigma) for a in alphas])
        allowed_scaled = None
        if allowed is not None:
            allowed = _direction_rows(allowed, X.shape[1])
            allowed_scaled = allowed / sigma
            allowed_scaled /= np.linalg.norm(allowed_scaled, axis=1, keepdims=True)
        V, scores = np.empty_like(X), np.empty(len(X))
        for i, x in enumerate(X):
            G = None if given is None else given(x[None])
            P = _dirs.partials_at(x[None], alphas)
            Z = P if G is None else G + P
            n_given = 0 if G is None else len(G)
            _, H = _dirs.condition(np.zeros((0, len(Z))), self.cov(Z), self.noise(Z), n_given,
                                   self._prior_variances(Z) if n_given else None)
            H = D @ H @ D
            v, scores[i] = _dirs.best_direction(
                {"num": H, "den": np.zeros_like(H), "den_const": 1.0, "scale": scale},
                order, alphas, allowed_scaled)
            if allowed is not None:
                V[i] = allowed[int(np.argmin(np.linalg.norm(allowed_scaled - v, axis=1)))]
            else:
                u = sigma * v                    # back to original inputs
                V[i] = u / np.linalg.norm(u)
        return V, scores

    def _order_scale(self, k):
        """s_k: largest prior variance per unit Bombieri-Weyl norm of an order-k derivative,
        in scaled inputs (s_0 = prior variance of f)."""
        if k not in self._mse_scale:
            d = self._adapter.d
            x = np.zeros((1, d))
            if k == 0:
                self._mse_scale[k] = float(self.prior_cov(Observations.value(x))[0, 0])
            else:
                alphas = _dirs.order_alphas(d, k)
                D = np.diag([_scaled(a, self._adapter.input_scales()) for a in alphas])
                H0 = D @ self.prior_cov(_dirs.partials_at(x, alphas)) @ D
                W = np.diag([_weyl(a) for a in alphas])
                self._mse_scale[k] = float(eigh(H0, W, eigvals_only=True)[-1])
        return self._mse_scale[k]

    def reference(self, X_ref, weights=None):
        """
        Reference points for IMSE: the integral of the posterior variance of f is
        approximated by sum_r w_r Var_n(f(X_ref[r])).

        Parameters
        ----------
        X_ref : ndarray of shape (M, d)
            Reference points in original units: Monte Carlo or quasi-Monte Carlo samples of
            the input distribution, a grid, or the points of a data pool.
        weights : ndarray of shape (M,), optional
            Nonnegative weights (for example input-density values for a PDF-weighted IMSE);
            normalized to sum to one. Uniform by default.
        """
        return Reference(self, X_ref, weights)


def _direction_rows(allowed, d):
    """``allowed`` as rows of d numbers, or an error: dividing by the input scales would stretch
    a single column over all inputs."""
    allowed = np.atleast_2d(np.asarray(allowed, dtype=float))
    if allowed.ndim != 2 or allowed.shape[1] != d or len(allowed) == 0:
        raise ValueError(f"allowed directions must have shape (m, {d}), m at least 1; got "
                         f"{allowed.shape}")
    return allowed


def _scaled(alpha, sigma):
    """prod_j sigma_j^alpha_j. In scaled inputs x~ = x / sigma, d~^alpha f = this * d^alpha f,
    so a coefficient c on d^alpha f is c / this on d~^alpha f."""
    return float(np.prod(np.asarray(sigma, dtype=float) ** np.asarray(alpha)))


def _weyl(alpha):
    """Bombieri-Weyl weight alpha!/k! of the multi-index alpha (k = |alpha|)."""
    k = sum(alpha)
    return math.prod(math.factorial(p) for p in alpha) / math.factorial(k)


class Reference:
    """
    Reference points (and weights) for the IMSE criterion. Create with
    ``Posterior.reference``.
    """

    def __init__(self, posterior, X_ref, weights=None):
        self.posterior = posterior
        self.X_ref = _points(X_ref, "X_ref")
        if self.X_ref.shape[1] != posterior._adapter.d:
            raise ValueError(f"X_ref has {self.X_ref.shape[1]} inputs; the model has "
                             f"{posterior._adapter.d}")
        if weights is None:
            w = np.ones(len(self.X_ref))
        else:
            w = np.asarray(weights, dtype=float).reshape(-1)
            if w.shape != (len(self.X_ref),) or np.any(w < 0) or not np.any(w > 0):
                raise ValueError("weights must be nonnegative, one per reference point, "
                                 "and not all zero")
        self.weights = w / w.sum()

    @blas_limited
    def imse(self):
        """Current integrated posterior variance of f: sum_r w_r Var_n(f(r))."""
        var = self.posterior._adapter.value_variance(self.X_ref)
        return float(np.sum(self.weights * var))

    def imse_reduction(self, obs):
        """
        Reduction in the integrated variance of f from observing ``obs`` (any list of
        observations, taken together): sum_r w_r c(r)^T (S + N)^-1 c(r).

        Observations the posterior already knows (S + N below 1e-10 of their prior variance,
        such as a value at a training point when the noise is negligible) add nothing: the
        inverse is taken without them, so their round-off cannot produce a gain.
        """
        return float(self.imse_reductions([obs])[0])

    @blas_limited
    def imse_reductions(self, candidates):
        """
        ``imse_reduction`` for each observation list in ``candidates`` (each scored on its
        own, against the current data), as an array.
        """
        candidates = list(candidates)
        post = self.posterior
        adapter = post._adapter
        if not candidates:
            return np.empty(0)
        cross, within = adapter.cross_values(self.X_ref, candidates)
        everything = Observations._joined(candidates)
        noise, prior = adapter.noise(everything), post._prior_variances(everything)
        size = np.array([len(obs) for obs in candidates])
        first = np.cumsum(size) - size
        out = np.empty(len(candidates))
        for m in np.unique(size):                             # candidates of one size together
            some = np.flatnonzero(size == m)
            rows = first[some, None] + np.arange(m)
            S = np.stack([within[i] for i in some])
            S[:, np.arange(m), np.arange(m)] += noise[rows]
            T = _dirs._root(S, prior[rows])
            out[some] = [self.weights @ ((cross[i] @ t) ** 2).sum(axis=1) for i, t in zip(some, T)]
        return out

    @blas_limited
    def select_greedy(self, candidates, fraction=0.99, k=None, min_gain=None, closure=False,
                      allowed=None):
        """
        Choose which of the candidate observations to train on, one at a time by IMSE.

        Each pick is the candidate whose IMSE reduction, after the picks so far, is largest;
        picking stops when the picks reach ``fraction`` of the whole bundle's reduction, after
        ``k`` picks, or when the best remaining gain is below ``min_gain`` (whichever comes
        first). One joint covariance of the candidates is computed and updated by rank one per
        pick (a pivoted Cholesky factorization with an IMSE pivot rule).

        Parameters
        ----------
        candidates : Observations
            For example what tool runs returned: ``Observations.value(X) +
            Observations.gradient(X) + Observations.hessian(X)``. Components are picked singly.
        fraction : float, default 0.99
            Stop once the picks reach this share of the bundle's IMSE reduction.
        k : int, optional
            Stop after this many picks.
        min_gain : float, optional
            Stop when the best remaining pick would add less than this.
        closure : bool, default False
            Pick a partial derivative only after its lower-order parents at the same point
            (alpha - e_j), as in dimension-adaptive sparse grids. Only parents that are offered and
            not yet picked hold it back: a parent in the training data, or not among the
            candidates, does not.
        allowed : callable, optional
            ``allowed(selected, candidate) -> bool`` (both Observations; ``candidate`` of length
            1): any further rule on what may be picked next.

        Returns
        -------
        Selection
            ``indices`` and ``observations`` (in the order picked), ``gains`` (each pick's added
            reduction), ``cumulative``, ``total`` (the whole bundle's reduction), ``fraction``
            and ``stopped_by``.
        """
        from jetgp.active_learning.selection import select_greedy
        return select_greedy(self, candidates, fraction, k, min_gain, closure, allowed)

    @blas_limited
    def best_action(self, actions, candidates=None, objective=None, bounds=None, n_screen=256,
                    n_refine=3, seed=0):
        """
        Score each action at its candidate points, or search its box, and return the best, with
        the table.

        The gain of an action at a point is the IMSE reduction of its bundle against the current
        data (``imse_reductions``; for ``Action.best_directional``, along the best direction, with
        its ``base`` counted). The score is ``objective(gains, costs)``, by default gain / cost.
        An action made anywhere in a box is searched: ``n_screen`` points of a scrambled Sobol set
        (``seed``) are scored, the best ``n_refine`` are refined with L-BFGS-B (finite
        differences, in the box's unit coordinates, objective scaled by the best screened score),
        and the best of both is kept. Gain landscapes can have several near-equal peaks
        (best-direction gains also have kinks where the direction switches), so a refined optimum
        is the best local peak found, not a guaranteed global one.

        Parameters
        ----------
        actions : list of Action
        candidates : ndarray of shape (m, d), optional
            Points where the actions can be made, unless an action has its own. For a pool of
            stored or possible runs, ``post.reference(pool).best_action(actions, pool)`` also
            measures the IMSE over the pool.
        objective : callable, optional
            ``objective(gains, costs) -> scores`` on arrays over an action's points, for example
            ``lambda g, c: g - 0.01 * c``. Default gain / cost (costs must be positive).
        bounds : array-like of shape (d, 2), optional
            Or: the box (lower, upper per input, original units) where the actions can be made,
            unless an action has its own candidates or bounds. Not with ``candidates``.
        n_screen, n_refine, seed : int, optional
            Box search: Sobol points scored (256), best ones refined (3), Sobol seed (0).

        Returns
        -------
        ActionResult
            ``best`` (action, index, x, bundle, gain, cost, score, direction, refined) and
            ``table`` (per action: points, gains, costs, scores, refined, bundles, directions).
            ``best`` is the highest score among candidates with a positive gain, and None when
            no candidate has one (the posterior already knows them all): stop the loop, or
            retrain and score again.
        """
        from jetgp.active_learning.actions import best_action
        return best_action(self, actions, candidates, objective, bounds, n_screen, n_refine, seed)

    def best_direction(self, x, order=1, given=None, allowed=None, noise=None):
        """
        Direction of the order-k directional derivative at x with the largest IMSE reduction.

        The reduction from observing D_v^k f(x) after the current data and ``given`` is
        a^T A a / (a^T H a + noise), with a = a(v) the expansion of D_v^k f into order-k
        partials, A = sum_r w_r g(r) g(r)^T, g(r) = Cov_n(f(r), partials | given) and
        H = Cov_n(partials | given). The default noise is the model's,
        ``sigma_y^2 10^(2 params[-1]) |v / sigma_x|^(2k)`` (``Posterior.noise``). At first order
        a = v and the maximizer is the top generalized eigenvector of (A, H + N), a closed form;
        higher orders are maximized numerically on the unit sphere. With the default noise the
        choice does not depend on the units of the inputs.

        Parameters
        ----------
        x : ndarray of shape (1, d)
            The point (a new point, or an existing training point).
        order : int, default=1
        given : Observations, optional
            Observations assumed made first, for example ``Observations.value(x)`` to choose
            the direction to go with a new value. The returned gain is the extra reduction of
            the directional derivative on top of them.
        allowed : ndarray of shape (m, d), optional
            Score only these directions (rows used as given) and return the best: for example
            the coordinate axes, or directions a tool can evaluate.
        noise : float, optional
            Known noise variance of the directional derivative in original units, added to the
            model's own, as the models add ``sigma_data``. By default none. A fixed variance makes the choice
            depend on the units of the inputs.

        Returns
        -------
        v : ndarray of shape (d,)
            Unit direction (or the chosen row of ``allowed``).
        gain : float
            Its IMSE reduction (after the current data and ``given``).

        Examples
        --------
        >>> v, gain = ref.best_direction(x)                                  # doctest: +SKIP
        >>> v, gain = ref.best_direction(x, given=Observations.value(x))     # doctest: +SKIP
        >>> total = ref.imse_reduction(Observations.value(x)) + gain         # doctest: +SKIP
        """
        V, gains = self.best_directions(x, order, None if given is None else (lambda _: given),
                                        allowed, noise)
        return V[0], float(gains[0])

    @blas_limited
    def best_directions(self, X, order=1, given=None, allowed=None, noise=None):
        """
        ``best_direction`` at every point of X (n, d), batched. ``given`` is None or a
        callable ``given(x) -> Observations`` for the point x (shape (1, d)), for example
        ``lambda x: Observations.value(x)``. Returns (V, gains).
        """
        X = _points(X, "X")
        adapter = self.posterior._adapter
        alphas = _dirs.order_alphas(X.shape[1], order)
        bundles, n_given = [], []
        for x in X:
            G = None if given is None else given(x[None])
            P = _dirs.partials_at(x[None], alphas)
            bundles.append(P if G is None else G + P)
            n_given.append(0 if G is None else len(G))
        cross, within = adapter.cross_values(self.X_ref, bundles)
        # The search is over directions u = v / sigma in scaled inputs, with the partials there
        # (as in Posterior.best_directions): in original units an input with large numbers has
        # tiny derivatives, which would look known below.
        prior = adapter.cov(*(2 * [_dirs.partials_at(X[:1], alphas)]), prior=True)
        sigma = adapter.input_scales()
        if allowed is not None:
            allowed = _direction_rows(allowed, X.shape[1])
            allowed_scaled = allowed / sigma
        elif noise is not None:
            # A fixed noise belongs to a unit vector in original units: scaled, it swamps the
            # inputs with large numbers, and next to them all others would look negligible.
            # These inputs are shrunk until noise and prior variance are of one size (any
            # positive sigma describes the same directions).
            pure = [alphas.index(tuple(order * e)) for e in np.eye(X.shape[1], dtype=int)]
            sigma = sigma / (1 + float(noise) / np.diag(prior)[pure]) ** (0.5 / order)
        D = np.diag([_scaled(a, sigma) for a in alphas])
        # Directions whose posterior variance is below 1e-10 of the prior are known: score 0
        # rather than a ratio of round-off (a training point whose gradient is in the data).
        prior = D @ prior @ D
        floor = _dirs.KNOWN * float(np.mean(np.diag(prior)))
        V, gains = np.empty_like(X), np.empty(len(X))
        c_rule, S_rule = adapter.noise_rule()          # the model's noise of D_v^k f
        for i, Z in enumerate(bundles):
            noise_Z = adapter.noise(Z)
            g, H = _dirs.condition(cross[i], within[i], noise_Z, n_given[i],
                                   self.posterior._prior_variances(Z) if n_given[i] else None)
            g, H = g @ D, D @ H @ D
            A = g.T @ (self.weights[:, None] * g)
            if _nugget.EPS:
                # the relative nugget of D_v^k f = a^T P: EPS a^T K_0 a, K_0 = prior
                # covariance of the partials P (any kernel)
                H = H + _nugget.EPS * prior
            terms = {"num": A, "den": H, "den_v": [(S_rule * sigma ** 2, c_rule)], "floor": floor}
            if allowed is not None:                              # rows as given
                terms["den_const"] = 0.0 if noise is None else float(noise)
                u, gains[i] = _dirs.best_direction(terms, order, alphas, allowed_scaled)
                V[i] = allowed[int(np.argmin(np.linalg.norm(allowed_scaled - u, axis=1)))]
                continue
            if noise is not None:                                # of v = sigma u of length 1
                terms["den_v"].append((sigma ** 2, float(noise)))
            u, gains[i] = _dirs.best_direction(terms, order, alphas)
            V[i] = sigma * u / np.linalg.norm(sigma * u)
        return V, gains
