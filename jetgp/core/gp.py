"""
The public class of the new core: one Gaussian process on values and derivatives along any directions, in the units of the data.
"""
from threading import Lock
from typing import NamedTuple

import numpy as np

from jetgp.core.covariance import MAX_ORDER, Observations, _core
from jetgp.core.likelihood import Likelihood
from jetgp.core.posterior import Posterior
from jetgp.hyperparameter_optimizers import START_NOISE, lbfgs
from jetgp.threads import blas_limited

# Where training searches, as JetGP's models do: log10 of theta = 1 / length scale (one per input, or one for all), of the signal and of the noise, on normalized data
THETA, THETA_ISOTROPIC, SIGNAL, NOISE = (-2, 1), (-3, 3), (-1, 5), (-16, -3)


class Data(NamedTuple):
    """
    One kind of measurement: ``Data(f)`` are values, ``Data(g, along=[v])`` slopes along ``v``, ``Data(h, along=[v, w])`` second derivatives along ``v`` and ``w``.

    Parameters
    ----------
    y : array_like
        The numbers measured, one per point.
    along : list of ndarray
        One direction per order of the derivative (default: none, which means values). A direction has shape (d,), the same for all points, or
        (len(y), d), one row per point. The numbers belong to the direction as given: a direction twice as long doubles the slope.
    at : sequence of int, optional
        The rows of the GP's ``X`` that the numbers belong to (default: all of them, in order).
    noise : float or array_like, optional
        The known standard deviation of the numbers' noise, in their units: one for all, or one each. It comes on top of the noise that training fits.
    """
    y: np.ndarray
    along: list = ()
    at: list = None
    noise: np.ndarray = None


class _Settings:
    """Hyperparameters and, once something has been predicted with them, their factorized matrix: one object, replaced as a whole, so that threads never mix two."""

    def __init__(self, x):
        self.x, self.posterior, self.lock = x, None, Lock()


class Prediction(NamedTuple):
    """One mean per point, and its variance if asked for (else None), without noise."""
    mean: np.ndarray
    variance: np.ndarray


class GP:
    """
    A Gaussian process given values and derivatives of a function.

    The data are normalized inside; everything goes in and comes out in the units of the data.

    Parameters
    ----------
    X : array_like, shape (n, d)
        The points.
    data : list of Data
        What was measured there, one entry per kind of measurement. At least one entry must hold values.
    kernel : {"SE", "Matern"}
    smoothness : int, optional
        Matern's p, with nu = p + 1/2: the highest derivative the function is assumed to have (default: the highest order in the data, and at least 1).
    isotropic : bool
        One length scale for all (normalized) inputs instead of one each.

    Attributes
    ----------
    length_scales : ndarray, shape (d,)
        One per input: how far to go along it before the function changes noticeably.
    signal, noise : float
        The standard deviations of the function and of the fitted noise of its values.
    hyperparameters : ndarray
        What training works with: log10 of theta (1 / length scale; one per input or a single one), of the signal and of the noise, for normalized data.
        They can be set, instead of calling ``fit``.

    Examples
    --------
    Values and both slopes at every point, and the mixed second derivative at points 0, 2 and 5::

        e1, e2 = np.eye(2)
        model = GP(X, [Data(f), Data(f1, along=[e1]), Data(f2, along=[e2]), Data(f12, along=[e1, e2], at=[0, 2, 5])])
        model.fit()
        mean, variance = model.predict(Z, variance=True)
        slope = model.predict(Z, along=[e1]).mean
    """

    def __init__(self, X, data, kernel="SE", smoothness=None, isotropic=False):
        X = _numbers(X, "X")
        if X.ndim != 2 or X.size == 0:
            raise ValueError(f"X needs shape (points, inputs), not {X.shape}")
        if not np.isfinite(X).all():
            raise ValueError("the points must be finite")
        if kernel not in ("SE", "Matern"):
            raise ValueError(f"the kernel must be 'SE' or 'Matern', not {kernel!r}")
        self._x_mean, self._x_spread, self._x_range = X.mean(axis=0), X.std(axis=0), np.ptp(X, axis=0)
        if (self._x_range == 0).any():
            raise ValueError(f"input {np.flatnonzero(self._x_range == 0)[0] + 1} has the same value at every point, so nothing can be learned about it: leave it out")
        if isinstance(data, Data) or not all(isinstance(line, Data) for line in data):
            raise TypeError("the data must be a list of Data: GP(X, [Data(f), Data(g, along=[v])])")

        blocks, y, sizes, noise = [], [], [], []
        for number, (numbers, along, at, known) in enumerate(data, 1):
            numbers = _numbers(numbers, f"Data {number}").ravel()
            points = np.arange(len(X)) if at is None else np.asarray(at)
            if points.ndim != 1 or (points.size and points.dtype.kind not in "iu"):
                raise TypeError(f"Data {number}: at must be a list of row numbers of X")
            if points.size and (points.min() < 0 or points.max() >= len(X)):
                raise ValueError(f"Data {number}: at names a point outside 0 to {len(X) - 1}")
            if len(numbers) != len(points):
                raise ValueError(f"Data {number} has {len(numbers)} numbers for {len(points)} points")
            if not np.isfinite(numbers).all():
                raise ValueError(f"Data {number}: the numbers must be finite")
            known = _numbers(0.0 if known is None else known, f"Data {number}: noise")
            known = known.ravel() if known.ndim else known
            if known.shape not in ((), numbers.shape) or not (np.isfinite(known) & (known >= 0)).all():
                raise ValueError(f"Data {number}: noise must be a standard deviation, one for all or one for each of the {len(numbers)} numbers")
            directions, size = self._directions(along, len(points), f"Data {number}: ")
            blocks.append((points, directions)), y.append(numbers), sizes.append(size), noise.append(np.broadcast_to(known, numbers.shape))
        values = [numbers for numbers, (_, directions) in zip(y, blocks) if not directions]
        values = np.concatenate(values) if values else np.zeros(0)
        if values.size == 0 or np.ptp(values) == 0:
            raise ValueError("a GP needs values that are not all the same: a Data without directions")
        self._y_mean, self._y_spread = values.mean(), values.std()
        shift = [0.0 if directions else self._y_mean for _, directions in blocks]
        self._data = (Observations((X - self._x_mean) / self._x_spread, blocks),
                      np.concatenate([(v - m) / (self._y_spread * size) for v, m, size in zip(y, shift, sizes)]))
        order = max(len(directions) for _, directions in blocks)
        if smoothness is None:
            smoothness = max(1, order)
        elif smoothness != int(smoothness) or not order <= smoothness <= _core.max_smoothness:
            raise ValueError(f"smoothness is Matern's p (nu = p + 1/2): a whole number, at least the highest derivative order in the data ({order}) and at most {_core.max_smoothness}, not {smoothness}")
        self._options = dict(kernel=kernel, smoothness=int(smoothness), known_noise=np.concatenate([v / (self._y_spread * size) for v, size in zip(noise, sizes)]),
                             isotropic=bool(isotropic))
        self._bounds = np.array(([THETA_ISOTROPIC] if isotropic else [THETA] * X.shape[1]) + [SIGNAL, NOISE], dtype=float)
        self._settings = None

    def _directions(self, along, count, where=""):
        """The directions for normalized inputs, each of length 1 there, and the factor by which that shrank the derivative (one per point)."""
        d = len(self._x_spread)
        if not isinstance(along, (list, tuple)):
            raise TypeError(f"{where}along must be a list with one direction per order of the derivative, such as along=[v] for a slope")
        if len(along) > MAX_ORDER:
            raise ValueError(f"{where}derivatives go up to order {MAX_ORDER}, not {len(along)}")
        units, factor = [], np.ones(count)
        for v in along:
            v = np.asarray(v, dtype=float)
            if v.shape not in ((d,), (count, d)):
                raise ValueError(f"{where}a direction needs shape ({d},), the same for all points, or ({count}, {d}), one row per point, not {v.shape}")
            v = v / self._x_spread
            length = np.linalg.norm(v, axis=-1)
            if not (np.isfinite(length) & (length > 0)).all():
                raise ValueError(f"{where}a direction must be finite and not zero")
            units.append(v / length[..., None])
            factor = factor * length
        return units, factor

    @blas_limited
    def fit(self, **options):
        """
        Find the hyperparameters that make the data most likely, and keep them for :meth:`predict`.

        Several descents (L-BFGS-B) from different starting points; the best end is kept. ``options`` are those of
        :func:`jetgp.hyperparameter_optimizers.lbfgs`, for example ``n_restart_optimizer=10`` (the starts) or ``seed=42``. With ``rough_iterations``, the short
        first descents run on this model itself, not on a sparse version of it as in DEGP: that misses the best end more often.

        Returns
        -------
        GP
            The model itself.
        """
        if options.get("n_restart_optimizer", 1) < 1:
            raise ValueError("training needs at least one start (n_restart_optimizer)")
        likelihood = Likelihood(*self._data, **self._options)

        def value_and_slope(x):
            e = likelihood.evaluate(x)
            return e.value, e.gradient
        options = {"func_and_grad": value_and_slope, "start_noise": START_NOISE, **options}
        try:
            x, _ = lbfgs(lambda x: likelihood.evaluate(x, False).value, *self._bounds.T, **options)
            failed = x is None or likelihood.evaluate(x, False).failed
        finally:
            likelihood.close()                          # SciPy keeps our functions, and so the matrix, until Python's garbage collector happens to run
        if failed:
            raise np.linalg.LinAlgError("training failed: the covariance matrix could not be factorized where it ended")
        self.hyperparameters = x
        return self

    @blas_limited
    def predict(self, Z, along=(), variance=False):
        """
        The function, or one of its derivatives, at the points ``Z``.

        Parameters
        ----------
        Z : array_like, shape (m, d)
        along : list of ndarray
            As in :class:`Data`: none for values, one direction for a slope, two for a second derivative. The data need not hold such derivatives.
        variance : bool
            Whether to compute the variances too.

        Returns
        -------
        Prediction
            ``mean`` and ``variance``, one number per point. Rounding can push a variance of almost 0 below it; it is returned as 0.
        """
        settings, Z = self._trained(), np.asarray(Z, dtype=float)
        if Z.ndim != 2 or Z.shape[1] != len(self._x_spread):
            raise ValueError(f"Z needs shape (points, {len(self._x_spread)}), not {Z.shape}")
        directions, factor = self._directions(along, len(Z))
        with settings.lock:                             # threads that predict first at the same time: one builds, the others wait for it
            if settings.posterior is None:
                settings.posterior = Posterior(*self._data, settings.x, **self._options)
        mean, var, _ = settings.posterior.predict(Observations((Z - self._x_mean) / self._x_spread, [(np.arange(len(Z)), directions)]), variance=variance)
        factor = factor * self._y_spread
        return Prediction(mean * factor + (0.0 if directions else self._y_mean), np.maximum(var, 0) * factor ** 2 if variance else None)

    def _trained(self):
        if self._settings is None:
            raise RuntimeError("the model is not trained yet: call fit() first")
        return self._settings

    @property
    def hyperparameters(self):
        return self._trained().x.copy()

    @hyperparameters.setter
    def hyperparameters(self, x):
        x = np.array(x, dtype=float)
        if x.shape != (len(self._bounds),) or not np.isfinite(x).all():
            raise ValueError(f"expected {len(self._bounds)} finite numbers: log10 of theta, of the signal and of the noise")
        self._settings = _Settings(x)

    @property
    def length_scales(self):
        return self._x_spread / 10 ** self.hyperparameters[:-2]

    @property
    def signal(self):
        return float(self._y_spread * 10 ** self.hyperparameters[-2])

    @property
    def noise(self):
        return float(self._y_spread * 10 ** self.hyperparameters[-1])

    def __repr__(self):
        kernel, p = self._options["kernel"], self._options["smoothness"]
        observations = self._data[0]
        count = lambda n, what: f"{n} {what}{'' if n == 1 else 's'}"
        text = (f"GP, {kernel if kernel == 'SE' else f'Matern {2 * p + 1}/2'} kernel: {count(len(self._x_spread), 'input')}, "
                f"{count(len(observations.X), 'point')}, {count(len(observations), 'observation')}\n")
        if self._settings is None:
            return text + "\n  not trained yet: call fit()"
        limit = ["     (at the limit of the search)" if at else "" for at in (self.hyperparameters <= self._bounds[:, 0]) | (self.hyperparameters >= self._bounds[:, 1])]
        text += "\n  input   length scale   range of the data\n"
        for i, (scale, width) in enumerate(zip(self.length_scales, self._x_range)):
            text += f"  {i + 1:4d}   {_short(scale):>11s}   {_short(width):>14s}{limit[min(i, len(limit) - 3)]}\n"
        return text + f"\n  signal   {_short(self.signal)}{limit[-2]}\n  noise    {_short(self.noise)}{limit[-1]}"


def _numbers(values, what):
    if np.ma.isMaskedArray(values):
        raise TypeError(f"{what}: masked arrays are not supported, their mask would be ignored; name the points that have numbers with at=")
    return np.asarray(values, dtype=float)


def _short(number):
    """Two digits, written out unless that takes many zeros."""
    return np.format_float_positional(float(f"{number:.1e}"), trim="-") if 1e-3 <= abs(number) < 1e6 else f"{number:.1e}"
