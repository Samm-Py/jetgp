"""
Observations of a function: values, partial derivatives and directional derivatives at points.

Every observation is a linear functional of f at one point x: a weighted sum of partial
derivatives,

    z = sum_alpha c_alpha * d^alpha f(x),

where alpha is a multi-index (alpha_j = order of differentiation in input j; alpha = 0 is the
value f(x)). A value has the single term alpha = 0; a partial derivative a single term; a
directional derivative of order k along v expands into every multi-index of order k:

    D_v^k f(x) = sum over alpha of order k of  k! / alpha! * v^alpha * d^alpha f(x).

An ``Observations`` object is a list of such functionals. Lists combine with ``+``, so a
"bundle" (what one model run returns, such as a value, its gradient and some second
derivatives) is one ``Observations`` object.
"""
import math
from itertools import combinations_with_replacement

import numpy as np


def alpha_from_spec(spec, d):
    """
    Multi-index of a JetGP derivative spec.

    Parameters
    ----------
    spec : list of [int, int]
        JetGP derivative spec: pairs [input, order] with inputs numbered from 1, e.g.
        ``[[2, 1]]`` for df/dx2 and ``[[1, 1], [2, 1]]`` for d2f/dx1dx2.
    d : int
        Number of inputs.

    Returns
    -------
    tuple of int
        alpha, of length d.
    """
    alpha = [0] * d
    for dim, power in spec:
        if not 1 <= dim <= d:
            raise ValueError(f"input {dim} in derivative spec {spec} is outside 1..{d}")
        if power < 1:
            raise ValueError(f"order {power} in derivative spec {spec} must be at least 1")
        alpha[dim - 1] += int(power)
    return tuple(alpha)


def spec_from_alpha(alpha):
    """JetGP derivative spec ([[input, order], ...], inputs from 1) of a nonzero multi-index."""
    return [[j + 1, int(p)] for j, p in enumerate(alpha) if p > 0]


def _partial_label(alpha):
    k = sum(alpha)
    if k == 0:
        return "f"
    num = "d" if k == 1 else f"d{k}"
    den = "".join(f"dx{j + 1}" + (f"^{p}" if p > 1 else "") for j, p in enumerate(alpha) if p)
    return f"{num}f/{den}"


def _points(X, name="X"):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"{name} must have shape (n_points, d); got shape {X.shape}")
    return X


class Observations:
    """
    A list of observations of f, each a linear functional of f at one point.

    Build lists with the constructors (``value``, ``partial``, ``gradient``, ``hessian``,
    ``directional``) and combine them with ``+``. Points are given in the model's original
    input units, as for ``predict``.

    Attributes
    ----------
    points : ndarray of shape (n, d)
        The point of each observation.
    functionals : list of dict
        For each observation, ``{alpha: coefficient}`` over multi-indices alpha (tuples of
        length d; the zero tuple is the value).
    labels : list of str
        Readable names ("f", "df/dx1", "d2f/dx1dx2", "D_v f", ...).
    noise : ndarray of shape (n,)
        Noise variance of each observation in original units; NaN means the model's default
        (its noise hyperparameter, scaled like the observation).

    Examples
    --------
    >>> import numpy as np
    >>> X = np.array([[0.1, 0.2], [0.5, 0.7]])
    >>> bundle = Observations.value(X) + Observations.gradient(X)
    >>> len(bundle)
    6
    >>> bundle.labels[:3]
    ['f', 'f', 'df/dx1']
    """

    def __init__(self, points, functionals, labels, noise):
        self.points = np.asarray(points, dtype=float).reshape(len(functionals), -1)
        self.functionals = [dict(f) for f in functionals]
        self.labels = list(labels)
        self.noise = np.asarray(noise, dtype=float).reshape(len(functionals))

    # ----------------------------------------------------------------- constructors
    @classmethod
    def _build(cls, X, per_point, noise):
        """per_point(x) -> list of (functional, label); observations ordered point by point."""
        X = _points(X)
        points, functionals, labels = [], [], []
        for x in X:
            for functional, label in per_point(x):
                points.append(x)
                functionals.append(functional)
                labels.append(label)
        n = len(functionals)
        noise = np.full(n, np.nan if noise is None else float(noise))
        return cls(np.reshape(points, (n, X.shape[1])), functionals, labels, noise)

    @classmethod
    def value(cls, X, noise=None):
        """
        Function values at the points X.

        Parameters
        ----------
        X : ndarray of shape (n, d)
            Points, in original input units.
        noise : float, optional
            Noise variance of each value in original units; by default the model's.
        """
        d = _points(X).shape[1]
        return cls._build(X, lambda x: [({(0,) * d: 1.0}, "f")], noise)

    @classmethod
    def partial(cls, X, spec, noise=None):
        """
        One partial derivative, ``spec`` (JetGP form, e.g. ``[[1, 2]]`` for d2f/dx1^2), at
        each point of X.
        """
        d = _points(X).shape[1]
        alpha = alpha_from_spec(spec, d)
        return cls._build(X, lambda x: [({alpha: 1.0}, _partial_label(alpha))], noise)

    @classmethod
    def gradient(cls, X, noise=None):
        """The d first partial derivatives at each point of X (point by point)."""
        d = _points(X).shape[1]
        alphas = [tuple(int(i == j) for i in range(d)) for j in range(d)]
        return cls._build(X, lambda x: [({a: 1.0}, _partial_label(a)) for a in alphas], noise)

    @classmethod
    def hessian(cls, X, noise=None):
        """
        The d(d+1)/2 second partial derivatives at each point of X: d2f/dxj dxk for j <= k,
        in the order (1,1), (1,2), ..., (1,d), (2,2), ...
        """
        d = _points(X).shape[1]
        alphas = []
        for j in range(d):
            for k in range(j, d):
                a = [0] * d
                a[j] += 1
                a[k] += 1
                alphas.append(tuple(a))
        return cls._build(X, lambda x: [({a: 1.0}, _partial_label(a)) for a in alphas], noise)

    @classmethod
    def directional(cls, X, V, order=1, noise=None):
        """
        Directional derivative of the given order along V[i] at each point X[i].

        ``D_v^k f = sum_alpha k!/alpha! v^alpha d^alpha f`` over the multi-indices alpha of
        order k. The rows of V are used
        as given (pass unit vectors for unit-speed directional derivatives).

        Parameters
        ----------
        X : ndarray of shape (n, d)
        V : ndarray of shape (n, d)
            One direction per point, in original input units.
        order : int, default=1
        noise : float, optional
        """
        X, V = _points(X), _points(V, "V")
        if V.shape != X.shape:
            raise ValueError(f"V must have the shape of X, {X.shape}; got {V.shape}")
        if order < 1:
            raise ValueError("order must be at least 1")
        d = X.shape[1]
        label = "D_v f" if order == 1 else f"D_v^{order} f"
        functionals = []
        for v in V:
            functional = {}
            for dims in combinations_with_replacement(range(d), order):
                alpha = [0] * d
                for j in dims:
                    alpha[j] += 1
                coef = math.factorial(order) / math.prod(math.factorial(a) for a in alpha)
                coef *= math.prod(v[j] ** a for j, a in enumerate(alpha))
                functional[tuple(alpha)] = functional.get(tuple(alpha), 0.0) + coef
            functionals.append(functional)
        n = len(functionals)
        noise = np.full(n, np.nan if noise is None else float(noise))
        return cls(X, functionals, [label] * n, noise)

    # ----------------------------------------------------------------- list behaviour
    @property
    def d(self):
        """Number of inputs."""
        return self.points.shape[1]

    @property
    def orders(self):
        """Derivative order of each observation (0 for values; else the highest order present)."""
        return np.array([max(sum(a) for a in f) for f in self.functionals], dtype=int)

    def __len__(self):
        return len(self.functionals)

    def __add__(self, other):
        if not isinstance(other, Observations):
            return NotImplemented
        if len(self) and len(other) and self.d != other.d:
            raise ValueError(f"cannot combine observations in {self.d} and {other.d} inputs")
        return Observations(np.vstack([self.points, other.points]),
                            self.functionals + other.functionals, self.labels + other.labels,
                            np.concatenate([self.noise, other.noise]))

    def __getitem__(self, index):
        idx = np.arange(len(self))[index]
        idx = np.atleast_1d(idx)
        return Observations(self.points[idx], [self.functionals[i] for i in idx],
                            [self.labels[i] for i in idx], self.noise[idx])

    def components(self):
        """The observations one by one, each as an ``Observations`` of length 1."""
        return [self[i] for i in range(len(self))]

    def __repr__(self):
        rows = [f"  {lab} at {np.array2string(x, precision=4)}"
                for lab, x in zip(self.labels[:8], self.points[:8])]
        more = [f"  ... ({len(self) - 8} more)"] if len(self) > 8 else []
        return "\n".join([f"Observations ({len(self)}):"] + rows + more)
