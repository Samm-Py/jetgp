"""
The negative log marginal likelihood of any observations, and its gradient.
"""
from typing import NamedTuple

import numpy as np

from jetgp import nugget
from jetgp.core.covariance import _core, _start

PENALTY = 1e6           # the value of an evaluation that failed, as in JetGP's models


class Evaluation(NamedTuple):
    """The value, its gradient (None if not asked for), and whether the evaluation failed: then the value is ``PENALTY`` and the gradient 0."""
    value: float
    gradient: np.ndarray
    failed: bool


class Likelihood:
    """
    The likelihood as a function of the hyperparameters. Its matrix is allocated once and refilled for every evaluation, on the GPU if the core is built for one.

    The hyperparameters are those of JetGP's models, all log10: the length-scale factors theta (one per input, or a single one if ``isotropic``), sigma_f
    and sigma_n. Several threads may share one object; they take turns. On the CPU the same input gives the same numbers to the last bit; on a GPU the last
    digits of the gradient can differ from run to run.

    Parameters
    ----------
    observations : Observations
    y : array_like
        One number per observation, in the order of ``observations``.
    kernel : {"SE", "Matern"}
    smoothness : int, optional
        Matern's p, with nu = p + 1/2 (default: the highest derivative order, and at least 1).
    known_noise : array_like, optional
        A known standard deviation for each observation, on top of the fitted noise.
    isotropic : bool

    Notes
    -----
    The fitted noise variance of a derivative is sigma_n^2 times the product of |direction|^2 over its directions. The linear algebra uses SciPy's LAPACK
    on the CPU; wrap a series of calls in ``jetgp.threads.limit_blas_threads()``, as JetGP's training does.
    """

    def __init__(self, observations, y, kernel="SE", smoothness=None, known_noise=None, isotropic=False):
        n = len(observations)
        y = np.asarray(y, dtype=float).ravel()
        known = np.zeros(n) if known_noise is None else np.asarray(known_noise, dtype=float).ravel()
        if y.shape != (n,) or known.shape != (n,):
            raise ValueError(f"y and known_noise need one number for each of the {n} observations")
        if not (np.isfinite(y).all() and np.isfinite(known).all()):
            raise ValueError("y and known_noise must be finite")
        if smoothness is None:
            smoothness = max(1, observations._core.order)
        self.inputs, self.isotropic = observations.X.shape[1], bool(isotropic)
        self.hyperparameters = (1 if isotropic else self.inputs) + 2
        _start()
        self._core = _core.Likelihood(observations._core, y, observations.noise_scale, known ** 2, kernel, int(smoothness))

    def evaluate(self, x, gradient=True):
        """The likelihood at the hyperparameters ``x``, with its gradient in ``x``."""
        x = np.asarray(x, dtype=float).ravel()
        if x.shape != (self.hyperparameters,):
            raise ValueError(f"expected {self.hyperparameters} hyperparameters, not {x.size}")
        theta = np.full(self.inputs, 10.0 ** x[0]) if self.isotropic else 10.0 ** x[:-2]
        ok, value, slopes, signal, noise = self._core.evaluate(theta, 10.0 ** (2 * x[-2]), 10.0 ** (2 * x[-1]), nugget.EPS, gradient)
        if not ok:
            return Evaluation(PENALTY, np.zeros(x.size) if gradient else None, True)
        if not gradient:
            return Evaluation(value, None, False)
        slopes = [slopes.sum()] if self.isotropic else slopes
        return Evaluation(value, np.log(10) * np.concatenate([slopes, [signal, noise]]), False)
