"""
Posterior covariances, MSE and IMSE for observations of a trained JetGP model.

The criteria use only covariances: for fixed hyperparameters the posterior variance does not
depend on observed values, so scoring a candidate needs no fantasy (made-up) values. The
reduction in the posterior variance of f at a point r from new observations z (with noise
covariance N) is

    c(r)^T (S + N)^-1 c(r),   c(r) = Cov_n(f(r), z),   S = Cov_n(z, z),

and IMSE averages it over reference points r with weights w.
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh

from jetgp.active_learning.adapters import adapter_for
from jetgp.active_learning.observations import Observations, _points


def _quadratic_form_sum(C, S, weights):
    """sum_r w_r C[r] S^-1 C[r]^T for symmetric positive (semi)definite S."""
    try:
        L = cho_factor(S, lower=True)
        Y = cho_solve(L, C.T)
    except np.linalg.LinAlgError:
        w, V = eigh(S)
        keep = w > w.max() * 1e-12
        Y = V[:, keep] @ ((V[:, keep].T @ C.T) / w[keep, None])
    return float(np.sum(weights * np.einsum('ij,ji->i', C, Y)))


class Posterior:
    """
    The posterior of a trained model, for scoring observations.

    Parameters
    ----------
    model : JetGP model
        Supported: DEGP, and SDEGP with ``submodel_type='degp'`` (through its full prediction
        model). Other models raise NotImplementedError.
    params : ndarray
        The model's log10 hyperparameters, as passed to ``predict`` (for example
        ``model.optimize_hyperparameters(...)``'s result).

    Notes
    -----
    All covariances are in original units (those of ``predict``). Hyperparameters stay fixed:
    retraining them on new data is the caller's choice.

    Examples
    --------
    >>> post = Posterior(model, params)                                # doctest: +SKIP
    >>> z = Observations.value(x) + Observations.gradient(x)           # doctest: +SKIP
    >>> post.cov(z)                  # posterior covariance of the bundle   # doctest: +SKIP
    >>> ref = post.reference(X_ref)                                    # doctest: +SKIP
    >>> ref.imse_reduction(z)        # integrated variance it would remove  # doctest: +SKIP
    """

    def __init__(self, model, params):
        self.model = model
        self.params = np.asarray(params, dtype=float)
        self._adapter = adapter_for(model, self.params)
        self._mse_scale = {}

    def cov(self, a, b=None):
        """
        Posterior covariance between observation lists ``a`` and ``b`` (``b`` defaults to
        ``a``), shape (len(a), len(b)).
        """
        return self._adapter.cov(a, a if b is None else b)

    def prior_cov(self, a, b=None):
        """Prior covariance (before any training data) between ``a`` and ``b``."""
        return self._adapter.cov(a, a if b is None else b, prior=True)

    def var(self, a):
        """Posterior variance of each observation in ``a``."""
        return self._adapter.var(a)

    def noise(self, a):
        """
        Noise variance of each observation in ``a`` (original units): its own ``noise`` if
        given, else the model's noise hyperparameter scaled like the observation.
        """
        return self._adapter.noise(a)

    def mse(self, a):
        """
        Relative posterior variance of each observation in ``a`` (the MSE criterion).

        Values: Var_n(f(x)) / Var_0(f), the fraction of the prior variance left. Derivatives of
        order k: Var_n(z) / lambda_max(Cov_0 of all order-k partial derivatives at a point),
        the normalization of the group's active-learning code (rho); for first order the
        largest prior variance of any directional derivative. These are unit-free, but ranking
        values against derivatives with them is a convention, not a measure of information:
        use IMSE (``reference(...).imse_reduction``) to compare observation types.
        """
        var = self.var(a)
        scale = np.array([self._order_scale(k) for k in a.orders])
        return var / scale

    def _order_scale(self, k):
        if k not in self._mse_scale:
            d = self._adapter.d
            x = np.zeros((1, d))
            if k == 0:
                obs = Observations.value(x)
            else:
                obs = None
                for dims in _multisets(d, k):
                    spec = [[j + 1, dims.count(j)] for j in sorted(set(dims))]
                    o = Observations.partial(x, spec)
                    obs = o if obs is None else obs + o
            C = self.prior_cov(obs)
            self._mse_scale[k] = float(np.linalg.eigvalsh(C)[-1])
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


def _multisets(d, k):
    from itertools import combinations_with_replacement
    return [list(c) for c in combinations_with_replacement(range(d), k)]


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

    def imse(self):
        """Current integrated posterior variance of f: sum_r w_r Var_n(f(r))."""
        var = self.posterior._adapter.value_variance(self.X_ref)
        return float(np.sum(self.weights * var))

    def imse_reduction(self, obs):
        """
        Reduction in the integrated variance of f from observing ``obs`` (any list of
        observations, taken together): sum_r w_r c(r)^T (S + N)^-1 c(r).
        """
        return float(self.imse_reductions([obs])[0])

    def imse_reductions(self, candidates):
        """
        ``imse_reduction`` for each observation list in ``candidates`` (each scored on its
        own, against the current data), as an array.
        """
        candidates = list(candidates)
        adapter = self.posterior._adapter
        cross, within = adapter.cross_values(self.X_ref, candidates)
        out = np.empty(len(candidates))
        for i, obs in enumerate(candidates):
            S = within[i] + np.diag(adapter.noise(obs))
            out[i] = _quadratic_form_sum(cross[i], S, self.weights)
        return out
