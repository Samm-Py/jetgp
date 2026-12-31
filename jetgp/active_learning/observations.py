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
from functools import lru_cache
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


def _axis_factors(alpha, d):
    """Factors of the partial derivative d^alpha f: the coordinate axes with their orders."""
    axes = _axes(d)
    return tuple((axes[j], int(a)) for j, a in enumerate(alpha) if a > 0)


@lru_cache(maxsize=None)
def _axes(d):
    axes = np.eye(d)
    axes.flags.writeable = False                              # shared: Observations copies them
    return axes


def _points(X, name="X"):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"{name} must have shape (n_points, d); got shape {X.shape}")
    return X


def _multi_index(dims, m):
    """Multi-index over m slots from a sorted tuple of slot numbers (with repeats)."""
    a = [0] * m
    for i in dims:
        a[i] += 1
    return tuple(a)


def _times_linear(poly, v):
    """poly * (v . xi), for a polynomial in xi stored as {multi-index: coefficient}."""
    out = {}
    for alpha, c in poly.items():
        for j, vj in enumerate(v):
            if vj == 0.0:
                continue
            beta = alpha[:j] + (alpha[j] + 1,) + alpha[j + 1:]
            out[beta] = out.get(beta, 0.0) + c * vj
    return out


def _jet_label(a):
    """'D_v1 D_v2^2 f' for the powers a over the directions."""
    parts = [f"D_v{i + 1}" + (f"^{p}" if p > 1 else "") for i, p in enumerate(a) if p]
    return " ".join(parts) + " f"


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
        Known noise variance of each observation in original units, added to the model's own
        noise (its noise hyperparameter, scaled like the observation), as the models add
        ``sigma_data``; NaN means none (0).
    factors : list
        For each observation, its directions as a tuple of ``(v, a)`` pairs (v of shape (d,),
        original units; a a positive order): the observation is ``prod_t D_{v_t}^{a_t} f``
        (``()`` for a value, coordinate axes for partial derivatives). None when built from
        coefficients alone. GDDEGP stores derivatives by these directions, and the model's
        default noise follows them.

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

    def __init__(self, points, functionals, labels, noise, factors=None):
        points = np.asarray(points, dtype=float)
        if len(functionals) == 0:                    # an empty list keeps its (0, d) shape
            self.points = points.reshape(0, points.shape[-1] if points.ndim == 2 else 0)
        else:
            self.points = points.reshape(len(functionals), -1)
        self.functionals = [dict(f) for f in functionals]
        self.labels = list(labels)
        self.noise = np.asarray(noise, dtype=float).reshape(len(functionals))
        if np.any(self.noise < 0) or np.any(np.isinf(self.noise)):
            raise ValueError("noise is a variance: it must be finite and not negative")
        if factors is None:
            factors = [None] * len(functionals)
        if len(factors) != len(functionals):
            raise ValueError("factors needs one entry per observation")
        self.factors = [None if f is None else
                        tuple((np.array(v, dtype=float).reshape(-1), int(a)) for v, a in f)
                        for f in factors]

    # ----------------------------------------------------------------- constructors
    @classmethod
    def _build(cls, X, per_point, noise):
        """per_point(x) -> list of (functional, label) for partial derivatives (factors: the
        axes of each multi-index); observations ordered point by point."""
        X = _points(X)
        d = X.shape[1]
        points, functionals, labels, factors = [], [], [], []
        for x in X:
            for functional, label in per_point(x):
                points.append(x)
                functionals.append(functional)
                labels.append(label)
                (alpha,) = functional
                factors.append(_axis_factors(alpha, d))
        n = len(functionals)
        noise = np.full(n, np.nan if noise is None else float(noise))
        return cls(np.reshape(points, (n, d)), functionals, labels, noise, factors)

    @classmethod
    def value(cls, X, noise=None):
        """
        Function values at the points X.

        Parameters
        ----------
        X : ndarray of shape (n, d)
            Points, in original input units.
        noise : float, optional
            Known noise variance of each value in original units, on top of the model's own
            noise (as ``sigma_data``); by default none.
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
            Known noise variance of each observation in original units, on top of the model's
            own noise (as ``sigma_data``); by default none.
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
        return cls(X, functionals, [label] * n, noise, [((v, order),) for v in V])

    @classmethod
    def jet(cls, X, V, order, noise=None):
        """
        Every mixed directional derivative up to ``order`` along the m directions at each point:
        what one multi-direction automatic-differentiation (OTI) evaluation returns, without the
        value (add ``Observations.value(X)`` at new points).

        For each multi-index a over the m directions with ``1 <= |a| <= order``, the observation
        ``D_{v_1}^{a_1} ... D_{v_m}^{a_m} f(x)``. As a combination of partials, its coefficient on
        ``d^alpha f`` is the coefficient of ``xi^alpha`` in ``prod_i (v_i . xi)^{a_i}``; one
        direction gives ``directional`` for orders 1..order, and the d coordinate axes give every
        partial up to ``order``.

        Parameters
        ----------
        X : ndarray of shape (n, d)
            Points, in original input units.
        V : ndarray of shape (n, m, d)
            The m directions at each point (rows used as given; for the same directions at every
            point, ``np.broadcast_to(V0, (n, m, d))``).
        order : int
            Highest total order, at least 1.
        noise : float, optional
            Known noise variance of each observation in original units, on top of the model's
            own noise (as ``sigma_data``); by default none.

        Returns
        -------
        Observations
            C(m + order, order) - 1 observations per point, point by point; at each point by
            total order, then over the directions as ``combinations_with_replacement`` orders
            them. Labels like "D_v1 D_v2^2 f".

        Examples
        --------
        >>> import numpy as np
        >>> x = np.array([[0.2, 0.4]])
        >>> V = np.array([[[1.0, 0.0], [0.6, 0.8]]])
        >>> Observations.jet(x, V, 2).labels
        ['D_v1 f', 'D_v2 f', 'D_v1^2 f', 'D_v1 D_v2 f', 'D_v2^2 f']
        """
        X = _points(X)
        V = np.asarray(V, dtype=float)
        n, d = X.shape
        if V.ndim != 3 or V.shape[0] != n or V.shape[2] != d:
            raise ValueError(f"V must have shape (n, m, d) = ({n}, m, {d}): the m directions at "
                             f"each point; got shape {V.shape}")
        if order < 1:
            raise ValueError("order must be at least 1")
        m = V.shape[1]
        powers = [_multi_index(dims, m) for k in range(1, order + 1)
                  for dims in combinations_with_replacement(range(m), k)]
        labels = [_jet_label(a) for a in powers]
        points, functionals, factors = [], [], []
        for x, Vx in zip(X, V):
            for a in powers:
                poly = {(0,) * d: 1.0}
                for i, p in enumerate(a):
                    for _ in range(p):
                        poly = _times_linear(poly, Vx[i])
                points.append(x)
                functionals.append(poly)
                factors.append(tuple((Vx[i], p) for i, p in enumerate(a) if p > 0))
        n_obs = len(functionals)
        return cls(np.reshape(points, (n_obs, d)), functionals, labels * n,
                   np.full(n_obs, np.nan if noise is None else float(noise)), factors)

    @classmethod
    def main_terms(cls, X, order, inputs=None, noise=None):
        """
        The pure partial derivatives d^a f / dx_j^a, a = 1..order, for each listed input, without
        cross terms: what separate one-input evaluations (or a main-terms OTI truncation) return,
        without the value. One input gives a ``jet`` along that axis.

        Parameters
        ----------
        X : ndarray of shape (n, d)
        order : int
            Highest order, at least 1.
        inputs : list of int, optional
            Inputs, numbered from 1 as in JetGP derivative specs; all by default.
        noise : float, optional
            Known noise variance of each observation in original units, on top of the model's
            own noise (as ``sigma_data``); by default none.

        Returns
        -------
        Observations
            ``order * len(inputs)`` observations per point, point by point; at each point order by
            order (as JetGP groups derivative indices), then input by input.

        Examples
        --------
        >>> import numpy as np
        >>> Observations.main_terms(np.array([[0.2, 0.4]]), 2).labels
        ['df/dx1', 'df/dx2', 'd2f/dx1^2', 'd2f/dx2^2']
        """
        d = _points(X).shape[1]
        if order < 1:
            raise ValueError("order must be at least 1")
        inputs = list(range(1, d + 1)) if inputs is None else [int(j) for j in inputs]
        for j in inputs:
            if not 1 <= j <= d:
                raise ValueError(f"input {j} is outside 1..{d}")
        alphas = [tuple(k if i == j - 1 else 0 for i in range(d))
                  for k in range(1, order + 1) for j in inputs]
        return cls._build(X, lambda x: [({a: 1.0}, _partial_label(a)) for a in alphas], noise)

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
                            np.concatenate([self.noise, other.noise]),
                            self.factors + other.factors)

    @classmethod
    def _joined(cls, lists):
        """The sum of many lists, made at once (their entries are shared, not copied)."""
        out = object.__new__(cls)
        out.points = np.vstack([z.points for z in lists if len(z)] or [lists[0].points])
        out.noise = np.concatenate([z.noise for z in lists])
        for name in ("functionals", "labels", "factors"):
            setattr(out, name, [entry for z in lists for entry in getattr(z, name)])
        return out

    def __getitem__(self, index):
        idx = np.arange(len(self))[index]
        idx = np.atleast_1d(idx)
        return Observations(self.points[idx], [self.functionals[i] for i in idx],
                            [self.labels[i] for i in idx], self.noise[idx],
                            [self.factors[i] for i in idx])

    def components(self):
        """The observations one by one, each as an ``Observations`` of length 1."""
        return [self[i] for i in range(len(self))]

    def __repr__(self):
        rows = [f"  {lab} at {np.array2string(x, precision=4)}"
                for lab, x in zip(self.labels[:8], self.points[:8])]
        more = [f"  ... ({len(self) - 8} more)"] if len(self) > 8 else []
        return "\n".join([f"Observations ({len(self)}):"] + rows + more)
