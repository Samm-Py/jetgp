"""
Predictions: any observations (values, derivatives along any directions) at new points, given the data.
"""
from typing import NamedTuple

import numpy as np

from jetgp import nugget
from jetgp.core.covariance import _core, _start
from jetgp.core.likelihood import _Data

PREDICT_MEMORY_BYTES = 2 ** 28          # for the covariances between the new observations and the data, computed in blocks


class Prediction(NamedTuple):
    """One mean per observation asked for; its variance and the covariance of all of them if asked for, else None. The variances do not include noise."""
    mean: np.ndarray
    variance: np.ndarray
    covariance: np.ndarray


class Posterior:
    """
    The Gaussian process given its data, at fixed hyperparameters. Its factorized matrix is kept, so predictions are cheap.

    The arguments are those of :class:`jetgp.core.likelihood.Likelihood`, and ``x``, the hyperparameters (all log10).

    Raises
    ------
    numpy.linalg.LinAlgError
        If the covariance matrix cannot be factorized at ``x``.
    """

    def __init__(self, observations, y, x, kernel="SE", smoothness=None, known_noise=None, isotropic=False):
        data = _Data(observations, y, kernel, smoothness, known_noise, isotropic)
        self._smoothness = data.arguments[-1] if kernel == "Matern" else None
        _start()
        self._core = _core.Posterior(*data.arguments, *data.natural(x), nugget.EPS)
        if not self._core.ok():
            raise np.linalg.LinAlgError("the covariance matrix cannot be factorized at these hyperparameters")

    def predict(self, observations, variance=False, covariance=False):
        """
        Predict what ``observations`` would be: an :class:`Observations` at the new points. It may hold derivatives that the data has none of.

        The covariances with the data are computed in blocks of at most ``PREDICT_MEMORY_BYTES``; ``covariance=True`` needs all of them at once.
        A variance is a difference of two numbers that nearly agree close to the data: its error is about 1e-16 of the prior variance times the condition
        number of the matrix, and it can come out slightly below 0. Wrap calls in ``jetgp.threads.limit_blas_threads()``, as GP does: without it, variances of
        small models can take 20 times as long.
        """
        if self._smoothness is not None and observations._core.order > self._smoothness:
            raise ValueError(f"a Matern kernel with smoothness {self._smoothness} has no derivatives of order {observations._core.order}")
        mean, var, cov = self._core.predict(observations._core, bool(variance), bool(covariance), float(PREDICT_MEMORY_BYTES))
        n = len(observations)
        return Prediction(mean, var if variance or covariance else None, cov.reshape(n, n) if covariance else None)
