"""
Actions and costs: score what you could do next, and pick the best by an objective.

An ``Action`` is a kind of observation you can make (a new value, a value with its gradient, a
directional derivative along the best direction, a stored run from a pool), with what it costs and
where it can be made. ``Reference.best_action`` scores every action at each of its candidate points
by the IMSE reduction of its bundle (the *gain*), combines gain and cost with an objective (gain /
cost by default) and returns the best together with the full table, so a loop in your own code can
apply any rule. The package does not run the loop.
"""
import numpy as np

from jetgp.active_learning.observations import Observations, _points


class _BestDirectional:
    """Template marker: the directional derivative along the best IMSE direction at each point."""

    def __init__(self, order, base):
        if order < 1:
            raise ValueError("order must be at least 1")
        self.order = int(order)
        self.base = base

    def __repr__(self):
        return f"Action.best_directional(order={self.order}, base={self.base!r})"


class Action:
    """
    A kind of observation you can make, its cost and where it can be made.

    Parameters
    ----------
    name : str
        A label for the action (keys of ``ActionResult.table``).
    template : callable or ``Action.best_directional(...)``
        ``template(x) -> Observations`` for a point x of shape (1, d): the bundle the action
        observes there (for example ``lambda x: Observations.value(x) + Observations.gradient(x)``).
        ``Action.best_directional(order, base)`` observes the directional derivative along the
        best IMSE direction at each point instead.
    cost : float, callable or ndarray
        One form: a number for every point, a function ``cost(x) -> float`` of the point (shape
        (1, d)), or an array with one cost per candidate point (for example stored runs in a
        pool).
    candidates : ndarray of shape (m, d), optional
        The points where this action can be made (for example the existing training points, for
        another derivative there). By default those given to ``best_action``.

    Examples
    --------
    >>> actions = [                                                       # doctest: +SKIP
    ...     Action("new value", lambda x: Observations.value(x), cost=1.0),
    ...     Action("derivative at a training point", Action.best_directional(order=1),
    ...            cost=0.4, candidates=X_train),
    ...     Action("new value + its best derivative",
    ...            Action.best_directional(order=1, base=Observations.value), cost=1.4),
    ... ]
    >>> result = post.reference(pool).best_action(actions, pool)          # doctest: +SKIP
    >>> result.best["action"], result.best["x"], result.best["gain"]      # doctest: +SKIP
    """

    def __init__(self, name, template, cost, candidates=None):
        if not (callable(template) or isinstance(template, _BestDirectional)):
            raise TypeError("template must be a function x -> Observations or "
                            "Action.best_directional(...)")
        self.name = str(name)
        self.template = template
        self.cost = cost
        self.candidates = None if candidates is None else _points(candidates, "candidates")

    @staticmethod
    def best_directional(order=1, base=None):
        """
        Template: the directional derivative of the given order along the best IMSE direction at
        each candidate point (closed form at first order, ``Reference.best_directions``).

        ``base``, a function ``base(x) -> Observations`` (for example ``Observations.value`` for
        a new point), is observed with it: the bundle is ``base(x)`` plus the derivative, and the
        gain counts both. Observations already made belong in the model, not in ``base``.
        """
        return _BestDirectional(order, base)

    def __repr__(self):
        return f"Action({self.name!r}, {self.template!r}, cost={self.cost!r})"

    # ------------------------------------------------------------------ scoring
    def _costs(self, X):
        cost = self.cost
        if callable(cost):
            out = np.array([float(cost(x[None])) for x in X])
        elif np.ndim(cost) == 0:
            out = np.full(len(X), float(cost))
        else:
            out = np.asarray(cost, dtype=float).ravel()
            if out.shape != (len(X),):
                raise ValueError(f"action {self.name!r}: {out.size} costs for {len(X)} candidate "
                                 "points (one per candidate)")
        if not np.all(np.isfinite(out)) or np.any(out < 0):
            raise ValueError(f"action {self.name!r}: costs must be finite and non-negative")
        return out

    def _score(self, reference, X):
        """Bundles and gains of this action at the points X (m, d)."""
        t = self.template
        if isinstance(t, _BestDirectional):
            V, extra = reference.best_directions(X, t.order, given=t.base)
            bundles, base_gain = [], np.zeros(len(X))
            if t.base is not None:
                base_gain = reference.imse_reductions([t.base(x[None]) for x in X])
            for x, v in zip(X, V):
                z = Observations.directional(x[None], v[None], t.order)
                bundles.append(z if t.base is None else t.base(x[None]) + z)
            return bundles, base_gain + extra, V
        bundles = [t(x[None]) for x in X]
        for z in bundles:
            if not isinstance(z, Observations):
                raise TypeError(f"action {self.name!r}: the template must return Observations")
        return bundles, reference.imse_reductions(bundles), None


class ActionResult:
    """
    What ``Reference.best_action`` returns.

    Attributes
    ----------
    best : dict
        The best (action, point): ``action`` (name), ``index`` (in that action's candidates),
        ``x`` (shape (1, d)), ``bundle`` (Observations), ``gain``, ``cost``, ``score``, and
        ``direction`` for ``best_directional`` actions (else None).
    table : dict
        For each action name: ``candidates``, ``gains``, ``costs``, ``scores`` (arrays over its
        candidates), ``bundles`` (list) and ``directions`` (array, or None).
    """

    def __init__(self, table):
        self.table = table
        best = None
        for name, row in table.items():
            if len(row["scores"]) == 0:
                continue
            i = int(np.argmax(row["scores"]))
            if best is None or row["scores"][i] > best["score"]:
                best = {"action": name, "index": i, "x": row["candidates"][i:i + 1],
                        "bundle": row["bundles"][i], "gain": float(row["gains"][i]),
                        "cost": float(row["costs"][i]), "score": float(row["scores"][i]),
                        "direction": (None if row["directions"] is None
                                      else row["directions"][i].copy())}
        self.best = best

    def __repr__(self):
        b = self.best
        if b is None:
            return "ActionResult(no candidates)"
        return (f"ActionResult(best: {b['action']!r} at {np.round(b['x'][0], 4)}, gain "
                f"{b['gain']:.4e}, cost {b['cost']:.4g}, score {b['score']:.4e})")


def best_action(reference, actions, candidates=None, objective=None):
    """``Reference.best_action``: see its docstring."""
    actions = list(actions)
    names = [a.name for a in actions]
    if len(set(names)) != len(names):
        raise ValueError(f"action names must be unique; got {names}")
    shared = None if candidates is None else _points(candidates, "candidates")
    table = {}
    for a in actions:
        X = a.candidates if a.candidates is not None else shared
        if X is None:
            raise ValueError(f"action {a.name!r} has no candidates: give candidates to "
                             "best_action or to the action")
        costs = a._costs(X)
        bundles, gains, directions = a._score(reference, X)
        if objective is None:
            if np.any(costs <= 0):
                raise ValueError(f"action {a.name!r}: the default objective gain / cost needs "
                                 "positive costs")
            scores = gains / costs
        else:
            scores = np.asarray(objective(gains, costs), dtype=float).reshape(len(X))
        table[a.name] = {"candidates": X, "gains": gains, "costs": costs, "scores": scores,
                         "bundles": bundles, "directions": directions}
    return ActionResult(table)
