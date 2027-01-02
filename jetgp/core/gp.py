"""
The public class of the new core: one Gaussian process on values and derivatives along any directions, in the units of the data.
"""
import json
import os
import shutil
from copy import copy
from threading import Lock
from types import SimpleNamespace
from typing import NamedTuple
from uuid import uuid4

import numpy as np

from jetgp.core import groups
from jetgp.core.covariance import MAX_ORDER, Observations, _core
from jetgp.core.likelihood import Likelihood
from jetgp.core.posterior import Posterior
from jetgp.hyperparameter_optimizers import START_NOISE, lbfgs
from jetgp.threads import blas_limited

# Where training searches: log10 of theta = 1 / length scale (one per input, or one for all), of the signal and of the noise, on normalized data. As JetGP's older
# models do, except for the noise, which they keep below 10^-3: here it may explain everything, so that a GP nobody told about its noise can find it
THETA, THETA_ISOTROPIC, SIGNAL, NOISE = (-2, 1), (-3, 3), (-1, 5), (-16, 0)
OFF, BACK = -300, 1.0                                   # log10 of theta of an input that does nothing; how much more likely the data must be with it, for each such input, to take it back
GUESSES = (-1, -0.5, 0, 0.5, 1)                         # and log10 of its theta to begin with, should they want it back
NOISE_IF_EXACT = (-16, -3)                              # and theirs, if the user says that all the data are exact
ROUGH_GROUPS = 3                                        # points per group for the short first descents of rough_iterations, as in today's models
FILE_FORMAT = 1                                         # of GP.save; a change that older versions cannot read makes it 2
KINDS = ["values", "slopes", "second derivatives", "third derivatives", "fourth derivatives", "fifth derivatives", "sixth derivatives"]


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
        The known standard deviation of the numbers' noise, in their units: one for all, or one each. Training still looks for more, which comes on top.
        ``noise=0`` on all the data says that they are exact, as those of most simulations: then training looks for next to none (0.1% of the values' spread).
        Say so if it is true: from very few points, training can take the function itself for noise.
    """
    y: np.ndarray
    along: list = ()
    at: list = None
    noise: np.ndarray = None


def _table(table, along, at, noise, what):
    """One Data for each column of a table with one row per point, along the directions ``along(columns)[column]``. An entry that is nan was not measured."""
    table = _numbers(table, what)
    if table.ndim != 2:
        raise ValueError(f"{what} needs a table with one row per point and one column per input, not shape {table.shape}")
    if table.size and np.isnan(table).all():
        raise ValueError(f"{what}: the table has no number at all, only nan")
    if at is not None and np.ndim(at) != 1:
        raise TypeError(f"{what}: at must be a list of row numbers of the points")
    if at is not None and len(at) != len(table):
        raise ValueError(f"{what}: the table has {len(table)} rows for {len(at)} points in at; give only the rows of these points")
    if np.isinf(table).any():
        raise ValueError(f"{what}: the table has infinite entries; nan means not measured")
    told, noise = noise is not None, _numbers(0.0 if noise is None else noise, f"{what}: noise")
    if noise.shape not in ((), table.shape[1:], table.shape):
        raise ValueError(f"{what}: noise must be one number, {table.shape[1]} numbers, one per input, or a table of shape {table.shape}, not {noise.shape}")
    noise, rows, lines = np.broadcast_to(noise, table.shape), np.arange(len(table)) if at is None else np.asarray(at), []
    for y, directions, s in zip(table.T, along(table.shape[1]), noise.T):
        there = ~np.isnan(y)
        lines.append(Data(y, directions, at, s if told else None) if there.all() else Data(y[there], directions, rows[there], s[there] if told else None))
    return lines


def main_terms(table, order, at=None, noise=None):
    """
    The pure derivatives of one order along every input, as a list of :class:`Data`: ``*main_terms(T, 2)`` are d2f/dx1^2, d2f/dx2^2, ...

    Parameters
    ----------
    table : array_like, shape (points, inputs)
        ``table[i, j]`` is the derivative of that order along input j at point i, or nan if it was not measured.
    order : int
        1 for slopes (as :func:`gradient`), 2 for second derivatives, up to 6.
    at, noise
        As in :class:`Data`; the noise is one number, one per input, or a table like ``table``.
    """
    if order != int(order) or not 1 <= order <= MAX_ORDER:
        raise ValueError(f"main_terms: the order must be a whole number from 1 to {MAX_ORDER}, not {order}")
    return _table(table, lambda d: [[e] * int(order) for e in np.eye(d)], at, noise, "gradient" if order == 1 else "main_terms")


def gradient(table, at=None, noise=None):
    """
    Whole gradients as a list of :class:`Data`, one for each input: ``GP(X, [Data(f), *gradient(G)])``.

    ``table[i, j]`` is the slope along input j at point i, or nan if it was not measured; ``at`` and ``noise`` as in :func:`main_terms`.
    """
    return main_terms(table, 1, at, noise)


def hessian(table, at=None, noise=None):
    """
    Whole Hessians as a list of :class:`Data`, each second derivative once: ``GP(X, [Data(f), *gradient(G), *hessian(H)])``.

    Parameters
    ----------
    table : array_like, shape (points, inputs, inputs)
        ``table[i, j, k]`` is d2f / dxj dxk at point i, or nan if it was not measured (one of two mirrored entries is enough). It must be symmetric in j and k; differences of up to 1%, as finite differences make them,
        are averaged.
    at, noise
        As in :class:`Data`; the noise is one number, or a table like ``table``.
    """
    table = _numbers(table, "hessian")
    if table.ndim != 3 or table.shape[1] != table.shape[2]:
        raise ValueError(f"hessian needs shape (points, inputs, inputs), not {table.shape}")
    turned, d = table.transpose(0, 2, 1), table.shape[1]
    if np.isinf(table).any():
        raise ValueError("hessian: the table has infinite entries; nan means not measured")
    mirrored, table = np.isnan(table), np.where(np.isnan(table), turned, table)
    turned, measured = table.transpose(0, 2, 1), np.nan_to_num(table)
    if table.size:
        size = np.abs(measured).max(axis=0)             # of every pair of inputs, whatever their units
        size = np.maximum(np.maximum(size, size.T), np.sqrt(np.outer(np.diag(size), np.diag(size))))
        wrong = np.argwhere(np.abs(measured - measured.transpose(0, 2, 1)).max(axis=0) > 0.01 * size)
        if len(wrong):
            raise ValueError(f"hessian: the table is not symmetric in inputs {wrong[0][0] + 1} and {wrong[0][1] + 1}; table[i, j, k] must be the derivative along inputs j and k at point i")
    j, k = np.triu_indices(d)
    if noise is not None and np.ndim(noise):
        noise = _numbers(noise, "hessian: noise")
        if noise.shape != table.shape:
            raise ValueError(f"hessian: noise must be one number or a table of shape {table.shape}, not {noise.shape}")
        noise = np.where(mirrored, noise.transpose(0, 2, 1), noise)[:, j, k]       # of the entry that was measured
    axes = np.eye(d)
    return _table((table / 2 + turned / 2)[:, j, k], lambda _: [[axes[a], axes[b]] for a, b in zip(j, k)], at, noise, "hessian")


UNITS = "x_mean", "x_spread", "y_mean", "y_spread"


class _Normalized:
    """The data in units in which the inputs and the values have mean 0 and spread 1, and the way there and back."""

    def __init__(self, X, lines, like=None):
        """``like``: use its units instead of those of the data."""
        if like is None:
            values = np.concatenate([line.y for line in lines if not line.along] or [np.zeros(0)])
            if values.size == 0 or np.ptp(values) == 0:
                raise ValueError("a GP needs values that are not all the same: a Data without directions")
            once = X[np.sort(np.unique(X, axis=0, return_index=True)[1])]       # a point given again, to add something there, does not count twice
            self.x_mean, self.x_spread, self.y_mean, self.y_spread = once.mean(axis=0), once.std(axis=0), values.mean(), values.std()
        else:
            self.x_mean, self.x_spread, self.y_mean, self.y_spread = like.x_mean, like.x_spread, like.y_mean, like.y_spread
        blocks, y, noise = [], [], []
        for line in lines:
            directions, factor = self.directions(line.along, len(line.at))
            blocks.append((line.at, directions))
            y.append((line.y - (0.0 if directions else self.y_mean)) / (self.y_spread * factor))
            noise.append(line.noise / (self.y_spread * factor))
        self.observations, self.y, self.known_noise = Observations(self.points(X), blocks), np.concatenate(y), np.concatenate(noise)

    def points(self, X):
        return (X - self.x_mean) / self.x_spread

    def directions(self, along, count):
        """The directions for normalized inputs, each of length 1 there, and the factor by which that shrank the derivative (one per point)."""
        units, factor = [], np.ones(count)
        for v in along:
            v = v / self.x_spread
            length = np.linalg.norm(v, axis=-1)
            if not (np.isfinite(length) & (length > 0)).all():
                raise ValueError("a direction vanishes or overflows in the units of the data")
            units.append(v / length[..., None])
            factor = factor * length
        return units, factor


class _Settings:
    """
    Hyperparameters, the normalized data they are meant for and, once something has been predicted, the factorized matrix: one object, replaced as a whole,
    so that threads never mix two. ``trained_on``: the number of points when they were chosen.
    """

    def __init__(self, x, data, trained_on, left_out=()):
        self.x, self.data, self.trained_on, self.posterior, self.lock = x, data, trained_on, None, Lock()
        self.left_out = tuple(left_out)                 # the inputs whose zeros (slopes of exactly 0) training left out, and so predictions too


class Prediction:
    """
    What :meth:`GP.predict` returns: one number per point in ``mean`` and, if asked for, in ``variance`` and ``sd``, the standard deviation, and one per pair of
    points in ``covariance``; without noise. ``mean, variance = model.predict(Z, variance=True)`` works too.
    """

    def __init__(self, mean, variance=None, covariance=None):
        self.mean, self.variance, self.covariance = mean, variance, covariance

    @property
    def sd(self):
        if self.variance is None:
            raise AttributeError("no standard deviations were asked for: use predict(Z, variance=True)")
        return np.sqrt(self.variance)

    def __iter__(self):
        return iter((self.mean, self.variance))

    def __array__(self, *args, **kwargs):               # what NumPy asks for in prediction - truth; a tuple would quietly mix means and variances
        raise TypeError("this is a prediction, not an array: use .mean, .variance or .sd")

    def __repr__(self):
        return f"Prediction(mean={self.mean!r}, variance={self.variance!r}" + (")" if self.covariance is None else f", covariance={self.covariance!r})")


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
        One per input: how far to go along it before the function changes noticeably; infinite for an input that seems to do nothing: every slope along it in the data is exactly 0,
        and the values do not show that it matters. (With few runs it still can, where nobody has looked.) ``print(model)`` names such inputs. With ``isotropic`` no input is left out.
    signal, fitted_noise : float
        The standard deviations of the function and of the noise of its values that training found, on top of the known noise in the data.
    hyperparameters : ndarray
        What training works with: log10 of theta (1 / length scale; one per input or a single one), of the signal and of the noise, for normalized data.
        They can be set, instead of calling ``fit``. They belong to the normalization of the model they come from, and the same numbers mean something else in
        a model of other data, or in this one after ``add`` and ``fit``. Compare models by ``length_scales``, ``signal`` and ``fitted_noise``; to be able to go back
        after another ``fit``, keep a copy of the model (``copy.copy(model)`` shares the data).

    Examples
    --------
    Values and both slopes at every point, and the mixed second derivative at points 0, 2 and 5::

        e1, e2 = np.eye(2)
        model = GP(X, [Data(f), Data(f1, along=[e1]), Data(f2, along=[e2]), Data(f12, along=[e1, e2], at=[0, 2, 5])])
        model.fit()
        mean, variance = model.predict(Z, variance=True)
        slope = model.predict(Z, along=[e1]).mean

    Whole gradients and Hessians, from tables ``G[point, input]`` and ``H[point, input, input]``, with :func:`gradient` and :func:`hessian`::

        model = GP(X, [Data(f), *gradient(G), *hessian(H)])

    Two new points with a slope along a direction ``v``, and training again::

        better = model.add(X_new, [Data(f_new), Data(g_new, along=[v])]).fit()

    Keeping a model for another day or another computer::

        model.save("wing.npz")
        model = GP.load("wing.npz")
    """

    def __init__(self, X, data, kernel="SE", smoothness=None, isotropic=False):
        X = _points(X, "X")
        if len(X) == 0:
            raise ValueError("a GP needs points")
        constant = np.flatnonzero(np.ptp(X, axis=0) == 0)
        if constant.size:
            raise ValueError(f"input {constant[0] + 1} has the same value at every point, so nothing can be learned about it: leave it out")
        lines, exact = _checked(X, data)                       # before the kernel: GP(X, Data(f), *gradient(G)) lacks the brackets
        if kernel not in ("SE", "Matern"):
            raise ValueError(f"the kernel must be 'SE' or 'Matern', not {kernel!r}")
        order = max((len(line.along) for line in lines), default=0)
        if smoothness is None:
            smoothness = max(1, order)
        elif smoothness != int(smoothness) or not order <= smoothness <= _core.max_smoothness:
            raise ValueError(f"smoothness is Matern's p (nu = p + 1/2): a whole number, at least the highest derivative order in the data ({order}) and at most {_core.max_smoothness}, not {smoothness}")
        self._options = dict(kernel=kernel, smoothness=int(smoothness), isotropic=bool(isotropic))
        self._exact = exact
        self._X, self._lines, self._settings = X, lines, None
        self._look_for_flat_inputs()

    def add(self, X_new, data):
        """
        A new GP with more data; this one stays as it is.

        It keeps the hyperparameters, and what they mean: it is the same Gaussian process, given more. Call its :meth:`fit` to train it on all the data, which
        gives the same model as building it from all the data at once.

        Parameters
        ----------
        X_new : array_like, shape (m, d)
            The new points. To add something at a point the GP has already, give the point again.
        data : list of Data
            What was measured there, of any kinds; ``at`` counts the rows of ``X_new``. If the data so far are exact (``noise=0``), say it of these too.

        Returns
        -------
        GP
        """
        X_new = _points(X_new, "X_new", self._X.shape[1])
        lines, exact = _checked(X_new, data)
        order = max((len(line.along) for line in lines), default=0)
        if self._options["kernel"] == "Matern" and order > self._options["smoothness"]:
            raise ValueError(f"a Matern kernel with smoothness {self._options['smoothness']} has no derivatives of order {order}: build the GP with smoothness={order} or more")
        new = copy(self)
        new._exact = self._exact and exact
        new._options = {**self._options, "smoothness": max(self._options["smoothness"], order)}        # SE does not use it, but GP(...), and so load, checks it
        new._X = np.concatenate([self._X, X_new])
        new._lines = self._lines + [line._replace(at=line.at + len(self._X)) for line in lines]
        settings = self._settings
        new._look_for_flat_inputs()
        if settings is not None:
            new._settings = new._as_trained(settings.x, settings.data, settings.trained_on, settings.left_out)
        return new

    def save(self, path):
        """
        Write the model to one file, from which :meth:`load` makes it again: the points, the data and, if it is trained, its settings.

        The file holds arrays and a little text, never code (NumPy's npz format; ``.npz`` is a good ending for its name). It replaces a file of that name.
        """
        path = os.path.realpath(os.fsdecode(path))      # behind a link: the file it names is replaced, not the link
        folder, there = os.path.dirname(path), os.path.exists(path)
        if not os.path.isdir(folder):
            raise FileNotFoundError(f"there is no folder {folder}")
        if there:
            open(path, "r+b").close()                   # a folder, or a file that may not be written: the usual error, before anything happens
            if not os.path.isfile(path):
                raise ValueError(f"{path} is not a file")                               # /dev/null and the like are never replaced
        unfinished = os.path.join(folder, f".{uuid4().hex}.part")       # a full disk or Ctrl-C does not cost the model that was there before; a name of its own,
        try:                                                            # so that two can save at the same time: the last one wins
            with open(unfinished, "xb") as file:
                np.savez(file, **self._state())
            if there:
                shutil.copymode(path, unfinished)
            os.replace(unfinished, path)
        except BaseException:
            if os.path.exists(unfinished):
                os.remove(unfinished)
            raise

    @classmethod
    def load(cls, path):
        """
        The model that :meth:`save` wrote, as a new one: ``model = GP.load(path)``. It predicts the same, and can be given more data or trained again.

        Loading never runs code from the file, so it is safe with files of others (a pickle is not: ask them for a file of ``save``).
        """
        with open(path, "rb") as opened:                # a file that is not there or may not be read: the usual error
            try:
                with np.load(opened, allow_pickle=False) as file:
                    if any(entry.compress_type for entry in file.zip.infolist()):
                        raise ValueError("compressed")  # save never does: a small file cannot unfold into one that fills the memory
                    state = {name: file[name] for name in file.files}
                newer = json.loads(str(state["about"]))["format"] > FILE_FORMAT
                model = None if newer else cls._restored(state)
            except MemoryError:
                raise
            except Exception as error:                  # a damaged file makes zipfile and NumPy raise nearly anything, OSError and NotImplementedError too
                raise ValueError(f"{path} is not a model that GP.save wrote, or it is damaged") from error
        if newer:
            raise ValueError(f"{path} was written by a newer JetGP: update JetGP to load it")
        return model

    def _state(self):
        """All that makes the model, as named arrays. Not the factorized matrix: the first prediction makes it again."""
        settings = self._settings
        arrays = {"X": self._X, "about": json.dumps(dict(format=FILE_FORMAT, options=self._options, exact=self._exact, orders=[len(line.along) for line in self._lines],
                                                         trained_on=None if settings is None else settings.trained_on, left_out=[] if settings is None else settings.left_out))}
        for k, line in enumerate(self._lines):
            arrays.update({f"y{k}": line.y, f"at{k}": line.at, f"noise{k}": line.noise}, **{f"along{k}_{j}": v for j, v in enumerate(line.along)})
        if settings is not None:                        # with the units they are meant for: after add() those are not the data's
            arrays.update(hyperparameters=settings.x, **{unit: getattr(settings.data, unit) for unit in UNITS})
        return arrays

    @classmethod
    def _restored(cls, state):
        about = json.loads(str(state["about"]))
        model = cls(state["X"], [Data(state[f"y{k}"], [state[f"along{k}_{j}"] for j in range(order)], state[f"at{k}"], state[f"noise{k}"]) for k, order in enumerate(about["orders"])], **about["options"])
        model._exact = bool(about["exact"])
        if about["trained_on"] is not None:
            model.hyperparameters = state["hyperparameters"]
            units = SimpleNamespace(**{unit: state[unit] for unit in UNITS})
            if not (all(state[unit].shape == np.shape(getattr(model._data, unit)) and np.isfinite(state[unit]).all() for unit in UNITS) and (units.x_spread > 0).all() and units.y_spread > 0):
                raise ValueError("units that no data have")
            model._settings = model._as_trained(model.hyperparameters, units, int(about["trained_on"]), [int(i) for i in about.get("left_out", [])])      # files of earlier versions left nothing out
        return model

    def __getstate__(self):                             # pickle and copy.deepcopy; the matrix, its lock and the C++ objects cannot be copied
        settings = self._settings
        return {**self.__dict__, "_data": None, "_kept": None, "_left_out": () if settings is None else settings.left_out, "_settings": None if settings is None else (settings.x, {unit: getattr(settings.data, unit) for unit in UNITS}, settings.trained_on)}

    def __setstate__(self, state):
        left_out = state.get("_left_out", ())           # missing in pickles of earlier versions, which left nothing out
        self.__dict__.update({name: value for name, value in state.items() if name != "_left_out"})
        self._look_for_flat_inputs()
        if self._settings is not None:
            x, units, trained_on = self._settings
            self._settings = self._as_trained(x, SimpleNamespace(**units), trained_on, left_out)

    def __copy__(self):
        new = object.__new__(type(self))
        new.__dict__.update(self.__dict__)
        return new

    def _look_for_flat_inputs(self):
        """
        ``_flat``: the inputs along which every slope is exactly 0. ``_kept``: the data without those zeros, which training and predictions use. The zeros have said what they can, and there is
        one noise for all numbers: perfect ones would tell it that there is none, whatever the others look like.
        """
        self._flat = [] if self._options["isotropic"] else _flat_inputs(self._X, self._lines)
        self._kept = _without_zeros(self._lines, self._flat) if self._flat else self._lines
        self._data = _Normalized(self._X, self._kept)

    def _as_trained(self, x, units, trained_on, left_out):
        """Settings chosen on the first ``trained_on`` points, without the zeros along ``left_out``: the same are left out of the predictions, and nothing that came later."""
        return _Settings(x, _Normalized(self._X, _without_zeros(self._lines, list(left_out), trained_on) if left_out else self._lines, like=units), trained_on, left_out)

    @property
    def _bounds(self):
        """Where training searches, one row per hyperparameter."""
        theta = [THETA_ISOTROPIC] if self._options["isotropic"] else [THETA] * self._X.shape[1]
        return np.array(theta + [SIGNAL, NOISE_IF_EXACT if self._exact else NOISE], dtype=float)

    def _likelihood(self, points_per_group=None):
        """Of all the data, or the sum of small ones that stands for it, if there are at least three groups."""
        data, used = self._data, np.unique(np.concatenate([line.at for line in self._kept]))       # a point of which only zeros were known that are left out has nothing for a group
        X, lines = (self._X, self._kept) if len(used) == len(self._X) else (self._X[used], groups.lines_at(self._kept, used, len(self._X)))
        count = 1 if points_per_group is None else round(len(groups.places(X)[0]) / points_per_group)
        make = lambda d: Likelihood(d.observations, d.y, known_noise=d.known_noise, **self._options)
        if count < 3:
            return make(data)
        parts = groups.blocks(*groups.split(X, lines, count))
        made = groups.GroupedLikelihood([])
        try:
            for weight, points in parts:
                made.add(weight, make(_Normalized(X[points], groups.lines_at(lines, points, len(X)), like=data)))
        except BaseException:                           # out of memory or Ctrl-C halfway: give back what was made
            made.close()
            raise
        return made

    @blas_limited
    def fit(self, points_per_group=None, **options):
        """
        Find the hyperparameters that make the data most likely, and keep them for :meth:`predict`.

        Several descents (L-BFGS-B) from different starting points, the first at length scales that suit the number of inputs, the others drawn at random; the best end is kept.

        It also finds one noise for all numbers, in the values' units and as large as it takes. If you know the noise, give it with ``Data(..., noise=)``:
        that is usually better, above all with few points and where some numbers are much noisier than others. If there is none, say ``noise=0``.

        Parameters
        ----------
        points_per_group : int, optional
            For problems too big to train on all the data: train on groups of about so many different neighbouring points and pairs of such groups, for example
            10. Predictions use all the data all the same. Try ``rough_iterations=20`` first: it saves as much time on problems of up to about 2,000 numbers
            and almost always ends where a full training ends (not always, if the data hold much noise it was not told about). Groups can cost accuracy
            (in tests up to 5 times the error) and make the standard deviations too small. (With fewer than three groups it makes no difference.)
        options
            Those of :func:`jetgp.hyperparameter_optimizers.lbfgs`, for example ``n_restart_optimizer=10`` (the starts) or ``seed=42``. With
            ``rough_iterations=20``, every start first gets a short descent on groups of 3 points, and only the best end of each valley a full one.
            ``x0=model.hyperparameters`` starts the first descent from the present settings, with their noise raised to where the other starts have it,
            if it is smaller: the likelihood is flat in a very small noise, and a descent can get stuck there. ``start_noise=None`` turns that off.

        Returns
        -------
        GP
            The model itself.
        """
        if options.get("n_restart_optimizer", 1) < 1:
            raise ValueError("training needs at least one start (n_restart_optimizer)")
        if self._flat:
            return self._fit_with_flat_inputs(points_per_group, options)
        data = self._data
        options.setdefault("start_noise", START_NOISE)
        if options.get("x0") is not None:
            x0 = options["x0"] = self._converted(options["x0"], data)
            if options["start_noise"] is not None:
                x0[-1] = max(x0[-1], options["start_noise"])
        else:
            options["x0"] = self._first_start(options["start_noise"])
        if points_per_group is not None and not points_per_group >= 1:
            raise ValueError("points_per_group must be at least 1")
        likelihood = rough = self._likelihood(points_per_group)

        def with_slope(of):
            def value_and_slope(x):
                e = of.evaluate(x)
                return e.value, e.gradient
            return value_and_slope
        options = {"func_and_grad": with_slope(likelihood), **options}
        try:
            if options.get("rough_iterations"):
                rough = self._likelihood(ROUGH_GROUPS)
                options.setdefault("rough_func_and_grad", with_slope(rough))
            x, _ = lbfgs(lambda x: likelihood.evaluate(x, False).value, *self._bounds.T, **options)
            failed = x is None or likelihood.evaluate(x, False).failed
        finally:
            rough.close(), likelihood.close()           # SciPy keeps our functions, and so the matrix, until Python's garbage collector happens to run
        if failed:
            raise np.linalg.LinAlgError("training failed: the covariance matrix could not be factorized where it ended")
        self._settings = _Settings(np.array(x), data, len(self._X))
        return self

    def _fit_with_flat_inputs(self, points_per_group, options):
        """
        Train without the inputs whose slopes are all 0, and then ask whether the data want them back: a function can be flat at every run and still change with an input, in steps, or only
        where nobody has looked. In the first case the values say so: from the end without these inputs, a few guesses of their length scale are followed, and they come back if the data are
        then clearly more likely.
        """
        d, flat = self._X.shape[1], self._flat
        on = [i for i in range(d) if i not in flat]
        x0 = None if options.get("x0") is None else self._converted(options["x0"], self._data)
        apart = bool(on) and _told_apart(self._X[:, on], self._lines)
        if not on or apart:
            whole = copy(self)
            whole._flat, whole._settings = [], None
            with_them = whole.fit(points_per_group, **{**options, "x0": x0}).hyperparameters
            if not on or self._exact:                   # without them nothing is left, or nothing could be right
                self._settings = _Settings(with_them, self._data, len(self._X), flat)
                return self
        used = np.unique(np.concatenate([line.at for line in self._kept]))         # a point of which only such zeros were known has nothing left
        part = GP(self._X[used][:, on], [line._replace(along=[v[..., on] for v in line.along]) for line in groups.lines_at(self._kept, used, len(self._X))], **self._options)
        part._exact = self._exact
        found = part.fit(points_per_group, **{**options, "x0": None if x0 is None else np.r_[x0[on], x0[-2:]]}).hyperparameters
        x = np.full(d + 2, float(OFF))
        x[on] = found[:-2] + np.log10(self._data.x_spread[on] / part._data.x_spread)            # the same but where two points differ in the others alone
        x[-2:] = found[-2:]
        likelihood, box = self._likelihood(points_per_group), self._bounds

        def value_and_slope(x):
            e = likelihood.evaluate(x)
            return e.value, e.gradient
        try:
            best, guesses = likelihood.evaluate(x, False).value, [] if x0 is None else [x0]
            for theta in GUESSES:
                for noise in {x[-1], x[-1] if options.get("start_noise", START_NOISE) is None else options.get("start_noise", START_NOISE)}:
                    guess = x.copy()
                    guess[flat], guess[-1] = theta, noise
                    guesses.append(np.clip(guess, *box.T))
            guesses.sort(key=lambda guess: likelihood.evaluate(guess, False).value)
            # and from fit's own first start, since without these inputs the others, or the noise, may have explained their part some other way
            more = [self._first_start(options.get("start_noise", START_NOISE))]
            if apart:                                   # runs that differ in the flat inputs alone, and in their values: noise, or not. From an end that took it for noise no descent leads back
                more.append(with_them)
            for guess in guesses[:2] + more:
                end, value = lbfgs(None, *box.T, x0=guess, n_restart_optimizer=1, func_and_grad=value_and_slope, **{k: v for k, v in options.items() if k in ("maxiter", "ftol", "gtol", "disp", "debug")})
                if end is not None and value + BACK * len(flat) < best:
                    best, x = value + BACK * len(flat), end
        finally:
            likelihood.close()
        self._settings = _Settings(x, self._data, len(self._X), flat)
        return self

    @blas_limited
    def predict(self, Z, along=(), variance=False, covariance=False):
        """
        The function, or one of its derivatives, at the points ``Z``.

        Parameters
        ----------
        Z : array_like, shape (m, d)
        along : list of ndarray
            As in :class:`Data`: none for values, one direction for a slope, two for a second derivative. The data need not hold such derivatives.
        variance : bool
            Whether to compute the variances too.
        covariance : bool
            Whether to compute the covariance between every two points of ``Z`` too, and the variances with it: for functions drawn from the GP, or for the
            variance of a mean or a difference. It takes the memory of 2 m x m numbers (and m x the number of observations), so ask at a few thousand points at most.

        Returns
        -------
        Prediction
            ``mean``, ``variance`` and ``sd``, one number per point, and ``covariance``, shape (m, m). Rounding can push a variance of almost 0 below it; it is
            returned as 0.

        Examples
        --------
        Five functions drawn from the GP, and the standard deviation of the mean over ``Z``::

            p = model.predict(Z, covariance=True)
            draws = np.random.default_rng(0).multivariate_normal(p.mean, p.covariance, size=5, method="eigh", check_valid="ignore")
            sd_of_mean = np.sqrt(p.covariance.mean())

        (Without ``check_valid="ignore"``, NumPy can warn about data in large units: its check does not know their size.)
        """
        settings, Z = self._trained(), _points(Z, "Z", self._X.shape[1])
        data = settings.data
        directions, factor = data.directions(_directions(along, len(Z), Z.shape[1]), len(Z))
        with settings.lock:                             # threads that predict first at the same time: one builds, the others wait for it
            if settings.posterior is None:
                settings.posterior = Posterior(data.observations, data.y, settings.x, known_noise=data.known_noise, **self._options)
        mean, var, cov = settings.posterior.predict(Observations(data.points(Z), [(np.arange(len(Z)), directions)]), variance=variance, covariance=covariance)
        factor = factor * data.y_spread
        if covariance:
            np.fill_diagonal(cov, np.maximum(var, 0))
            cov *= factor[:, None] * factor
        return Prediction(mean * factor + (0.0 if directions else data.y_mean), None if var is None else np.maximum(var, 0) * factor ** 2, cov)

    def _first_start(self, noise):
        """
        Where the first descent starts: length scales that grow with the root of the number of inputs, so that typical points know of each other however many inputs there are. The
        other starts draw them from the whole box. With many inputs all points are then far apart in some of them, the likelihood is flat, and every descent ends where it began.
        """
        theta = [0.0] if self._options["isotropic"] else [0.0] * self._X.shape[1]
        return np.clip(np.r_[np.array(theta) - np.log10(self._X.shape[1]) / 2, 0.0, START_NOISE if noise is None else noise], *self._bounds.T)

    def _trained(self):
        if self._settings is None:
            raise RuntimeError("the model is not trained yet: call fit() first")
        return self._settings

    def _converted(self, x, data):
        """Hyperparameters meant for the data as normalized now, as :attr:`hyperparameters` are, in the units of ``data``."""
        x, old = np.array(x, dtype=float), self._data if self._settings is None else self._settings.data
        if x.shape != (len(self._bounds),) or not np.isfinite(x).all():
            raise ValueError(f"x0 needs {len(self._bounds)} finite numbers, as hyperparameters")
        wider = np.log10(data.x_spread / old.x_spread)
        x[:-2] += wider.mean() if self._options["isotropic"] else wider
        x[-2:] -= np.log10(data.y_spread / old.y_spread)
        return np.clip(x, *self._bounds.T)

    @property
    def hyperparameters(self):
        return self._trained().x.copy()

    @hyperparameters.setter
    def hyperparameters(self, x):
        x = np.array(x, dtype=float)
        if x.shape != (len(self._bounds),) or not np.isfinite(x).all():
            raise ValueError(f"expected {len(self._bounds)} finite numbers: log10 of theta, of the signal and of the noise")
        old = self._settings
        self._settings = self._as_trained(x, self._data, len(self._X), ()) if old is None else _Settings(x, old.data, len(self._X), old.left_out)

    @property
    def length_scales(self):
        settings = self._trained()
        with np.errstate(over="ignore"):
            return np.where(settings.x[:-2] <= OFF, np.inf, settings.data.x_spread / 10 ** np.maximum(settings.x[:-2], OFF))

    @property
    def signal(self):
        settings = self._trained()
        return float(settings.data.y_spread * 10 ** settings.x[-2])

    @property
    def fitted_noise(self):
        settings = self._trained()
        return float(settings.data.y_spread * 10 ** settings.x[-1])

    def __repr__(self):
        kernel, p = self._options["kernel"], self._options["smoothness"]
        n, d = self._X.shape
        count = lambda n, what: f"{n} {what}{'' if n == 1 else 's'}"
        kinds = []
        for order in sorted({len(line.along) for line in self._lines}):
            lines = [line for line in self._lines if len(line.along) == order]
            at, known = np.concatenate([line.at for line in lines]), np.concatenate([line.noise for line in lines])
            low, high = (_short(v) for v in (known.min(), known.max())) if known.size else ("0", "0")
            kinds.append((KINDS[order], str(len(at)), count(len(np.unique(at)), "point"), ("exact" if self._exact else "") if high == "0" else f"known noise {low if low == high else f'{low} to {high}'}"))
        width = [max(len(kind[k]) for kind in kinds) for k in range(3)]
        listed = "".join(f"  {a:{width[0]}s}   {b:>{width[1]}s} at {c:{width[2]}s}   {d}".rstrip() + "\n" for a, b, c, d in kinds)
        text = (f"GP, {kernel if kernel == 'SE' else f'Matern {2 * p + 1}/2'} kernel: {count(d, 'input')}, "
                f"{count(n, 'point')}, {count(sum(len(line.y) for line in self._lines), 'observation')}\n\n{listed}")
        if self._settings is None:
            return text + "\n  not trained yet: call fit()"
        limit = ["     (at the limit of the search)" if at else "" for at in (self.hyperparameters <= self._bounds[:, 0]) | (self.hyperparameters >= self._bounds[:, 1])]
        text += "\n  input   length scale   range of the data\n"
        for i, (scale, width) in enumerate(zip(self.length_scales, np.ptp(self._X, axis=0))):
            note = limit[min(i, len(limit) - 3)]
            if np.isinf(scale):
                note = "     (every slope along it is 0, and the values do not show that it matters)" if i in self._flat else "     (left out when these settings were chosen)"
            elif i in self._settings.left_out:
                note += "     (every slope along it is 0, but the values change with it)"
            text += f"  {i + 1:4d}   {'-' if np.isinf(scale) else _short(scale):>11s}   {_short(width):>14s}{note}\n"
        text += f"\n  signal         {_short(self.signal)}{limit[-2]}\n  fitted noise   {_short(self.fitted_noise)}{limit[-1]}"
        since = n - self._settings.trained_on
        return text + (f"\n\n  {count(since, 'point')} added since these settings were chosen" if since else "")


def _along_axis(line, inputs):
    """For every direction (rows) and every number (columns) of a line: which inputs the direction has, as a table of yes and no with one more axis."""
    return np.array([np.broadcast_to(v, (len(line.y), inputs)) != 0 for v in line.along]).reshape(len(line.along), len(line.y), inputs)


def _flat_by_themselves(X, lines):
    """
    The inputs that do nothing as far as their slopes say: measured along that input alone at two different places of it or more, and every derivative with a direction that has no other
    inputs than these is exactly 0. (One slope of 0 can be a hilltop. A direction that mixes them with others says nothing about them.)
    """
    d, asked, places, moves = X.shape[1], [line for line in lines if line.along], [[] for _ in range(X.shape[1])], np.zeros(X.shape[1], dtype=bool)
    for line in asked:
        has = _along_axis(line, d)
        single = has & (has.sum(axis=2, keepdims=True) == 1)
        moves |= (single.any(axis=0) & (line.y != 0)[:, None]).any(axis=0)
        if len(line.along) == 1:
            for i in np.flatnonzero(single[0].any(axis=0)):
                places[i].append(X[line.at[single[0][:, i]], i])
    flat = ~moves & np.array([len(np.unique(np.concatenate(found))) > 1 if found else False for found in places])
    while flat.any():                                   # a direction within the flat ones along which something changes: then one of its inputs is not flat
        wrong = np.zeros(d, dtype=bool)
        for line in asked:
            has = _along_axis(line, d)
            inside = ~(has & ~flat).any(axis=2) & (line.y != 0)
            wrong |= (has & inside[:, :, None]).any(axis=(0, 1))
        if not (wrong & flat).any():
            break
        flat &= ~wrong
    return [int(i) for i in np.flatnonzero(flat)]


def _flat_inputs(X, lines):
    """Those of :func:`_flat_by_themselves`, and then those that are it once the first are gone: with the third input flat, a slope of 0 along (0, 1, 1) is one along (0, 1, 0)."""
    flat = []
    while more := _flat_by_themselves(X, lines):
        flat += more
        other = np.ones(X.shape[1], dtype=bool)
        other[flat] = False
        lines = [line._replace(along=[v * other for v in line.along]) for line in _without_zeros(lines, flat)]
    return sorted(flat)


def _told_apart(X, lines):
    """Whether two exact values at the same point of ``X`` differ. Then the inputs that X lacks do something, and a likelihood without them means nothing."""
    values = np.concatenate([line.y for line in lines if not line.along])
    place = np.unique(np.concatenate([X[line.at] for line in lines if not line.along]), axis=0, return_inverse=True)[1].ravel()
    low, high = np.full(len(values), np.inf), np.full(len(values), -np.inf)
    np.minimum.at(low, place, values), np.maximum.at(high, place, values)
    return bool((high - low).max() > 1e-6 * np.ptp(values))


def _without_zeros(lines, flat, before=np.inf):
    """The lines without the derivatives along flat inputs, which are all 0, at the points ``before`` this one."""
    kept = []
    for line in lines:
        if line.along:
            d = line.along[0].shape[-1]
            other = np.ones(d, dtype=bool)
            other[flat] = False
            use = (_along_axis(line, d) & other).any(axis=2).all(axis=0) | (line.at >= before)
            if line.y[~use].any():
                raise ValueError("only derivatives that are 0 can be left out")
            line = line._replace(y=line.y[use], along=[v if v.ndim == 1 else v[use] for v in line.along], at=line.at[use], noise=line.noise[use])
            if not use.any():
                continue
        kept.append(line)
    return kept


def _points(X, what, inputs=None):
    X = _numbers(X, what).copy()
    if X.ndim != 2 or X.shape[1] == 0 or (inputs is not None and X.shape[1] != inputs):
        raise ValueError(f"{what} needs shape (points, {'inputs' if inputs is None else inputs}), not {X.shape}")
    if not np.isfinite(X).all():
        raise ValueError(f"{what}: the points must be finite")
    return X


def _directions(along, count, d, where=""):
    if not isinstance(along, (list, tuple)):
        raise TypeError(f"{where}along must be a list with one direction per order of the derivative, such as along=[v] for a slope")
    if len(along) > MAX_ORDER:
        raise ValueError(f"{where}derivatives go up to order {MAX_ORDER}, not {len(along)}")
    directions = [np.array(v, dtype=float) for v in along]
    if directions and all(v.ndim == 0 for v in directions):
        short = [f"{v:g}" for v in directions]
        if d == 1 and all(directions) or d == len(directions) and any(directions):
            right = "], [".join(short) if d == 1 else ", ".join(short)
            raise ValueError(f"{where}a direction is a list with one number per input: write along=[[{right}]], not along=[{', '.join(short)}]")
        first = ", ".join(["1"] + ["0"] * (d - 1)) if d < 5 else "1, 0, ..., 0"           # perhaps the number of an input was meant
        raise ValueError(f"{where}a direction is a list with one number per input, such as along=[[{first}]] for the first input, not along=[{', '.join(short)}]")
    for v in directions:
        if v.shape not in ((d,), (count, d)):
            raise ValueError(f"{where}a direction needs shape ({d},), the same for all points, or ({count}, {d}), one row per point, not {v.shape}")
        if not (np.isfinite(v).all() and np.any(v, axis=-1).all()):
            raise ValueError(f"{where}a direction must be finite and not zero")
    return directions


def _checked(X, data):
    """The user's Data as copies in one form: points named, one noise per number. And whether all of them are said to have no noise; saying nothing is not the same."""
    data = data if isinstance(data, Data) else list(data)
    if not isinstance(data, Data) and any(isinstance(line, list) and line and isinstance(line[0], Data) for line in data):
        raise TypeError("gradient, hessian and main_terms make a list of Data: put a star before them, as in [Data(f), *gradient(G)]")
    if isinstance(data, Data) or not all(isinstance(line, Data) for line in data):
        raise TypeError("the data must be a list of Data, in square brackets: GP(X, [Data(f), Data(g, along=[v])])")
    lines, exact = [], True
    for number, (y, along, at, noise) in enumerate(data, 1):
        where = f"Data {number}"
        y = _numbers(y, where)
        table, y = y.ndim == 2 and min(y.shape) > 1, y.ravel().copy()
        at = np.arange(len(X)) if at is None else np.array(at)
        if at.ndim != 1 or (at.size and at.dtype.kind not in "iu"):
            raise TypeError(f"{where}: at must be a list of row numbers of the points")
        if at.size and (at.min() < 0 or at.max() >= len(X)):
            raise ValueError(f"{where}: at names a point outside 0 to {len(X) - 1}")
        if len(y) != len(at):
            raise ValueError(f"{where} has {len(y)} numbers for {len(at)} points" + ("; for a whole gradient use *gradient(G) instead of Data(G, ...)" if table else
                             "; a table needs one row per point and one column per input" if len(y) == X.shape[1] and along else ""))
        if not np.isfinite(y).all():
            raise ValueError(f"{where}: the numbers must be finite; leave missing ones out and name the points of the others with at=")
        told, noise = noise is not None, _numbers(0.0 if noise is None else noise, f"{where}: noise")
        exact = exact and told and not noise.any()
        noise = noise.ravel() if noise.ndim else noise
        if noise.shape not in ((), y.shape) or not (np.isfinite(noise) & (noise >= 0)).all():
            raise ValueError(f"{where}: noise must be a standard deviation, one for all or one for each of the {len(y)} numbers")
        lines.append(Data(y, _directions(along, len(at), X.shape[1], f"{where}: "), at.astype(int), np.broadcast_to(noise, y.shape).copy()))
    unnamed = np.setdiff1d(np.arange(len(X)), np.concatenate([line.at for line in lines] or [np.zeros(0, dtype=int)]))
    if unnamed.size:
        raise ValueError(f"no Data has anything at point {unnamed[0]}" + (f" and {unnamed.size - 1} more" if unnamed.size > 1 else "") + ": leave out points without data")
    return lines, exact


def _numbers(values, what):
    if np.ma.isMaskedArray(values):
        raise TypeError(f"{what}: masked arrays are not supported, their mask would be ignored; name the points that have numbers with at=")
    return np.asarray(values, dtype=float)


def _short(number):
    """Two digits, written out unless that takes many zeros."""
    return "0" if number == 0 else np.format_float_positional(float(f"{number:.1e}"), trim="-") if 1e-3 <= abs(number) < 1e6 else f"{number:.1e}"
