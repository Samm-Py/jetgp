"""
Actions and costs: score what you could do next, and pick the best by an objective.

An ``Action`` is a kind of observation you can make (a new value, a value with its gradient, a
directional derivative along the best direction, a stored run from a pool), with what it costs and
where it can be made. ``Reference.best_action`` scores every action at each of its candidate points
by the IMSE reduction of its bundle (the *gain*), combines gain and cost with an objective (gain /
cost by default) and returns the best together with the full table, so a loop in your own code can
apply any rule. The package does not run the loop.

Actions are made at a finite set of candidate points, or anywhere in a box (``bounds``): then
``best_action`` screens a scrambled Sobol set in the box and refines the best screened points with
L-BFGS-B (finite differences, in the box's unit coordinates), keeping the best of both.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc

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
    bounds : array-like of shape (d, 2), optional
        Or: the box (lower, upper per input, original units) where this action can be made
        anywhere; ``best_action`` searches it. Not with ``candidates``, nor with a per-candidate
        cost array.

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

    def __init__(self, name, template, cost, candidates=None, bounds=None):
        if not (callable(template) or isinstance(template, _BestDirectional)):
            raise TypeError("template must be a function x -> Observations or "
                            "Action.best_directional(...)")
        if candidates is not None and bounds is not None:
            raise ValueError(f"action {name!r}: give candidates or bounds, not both")
        self.name = str(name)
        self.template = template
        self.cost = cost
        self.candidates = None if candidates is None else _points(candidates, "candidates")
        self.bounds = None if bounds is None else _check_bounds(bounds)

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
    def _costs(self, X, continuous=False):
        cost = self.cost
        if continuous and not callable(cost) and np.ndim(cost) != 0:
            raise ValueError(f"action {self.name!r}: a per-candidate cost array needs candidates; "
                             "over bounds give a number or a function of the point")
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
    best : dict or None
        The best (action, point): the highest score among the candidates with a positive gain:
        ``action`` (name), ``index`` (in that action's row of the table), ``x`` (shape (1, d)),
        ``bundle`` (Observations), ``gain``, ``cost``, ``score``, ``direction`` for
        ``best_directional`` actions (else None), and ``refined`` (whether a point found by
        refinement in a box). None when no candidate has a positive gain: the posterior already
        knows every candidate (to round-off; see ``imse_reduction``), so a loop should stop, or
        retrain and score again.
    table : dict
        For each action name: ``candidates`` (its candidate points, or for a box the screened
        points then the refined ones), ``gains``, ``costs``, ``scores``, ``refined`` (arrays over
        them), ``bundles`` (list) and ``directions`` (array, or None).
    """

    def __init__(self, table):
        self.table = table
        best = None
        for name, row in table.items():
            useful = np.flatnonzero(np.asarray(row["gains"]) > 0)    # a zero gain is never worth it
            if len(useful) == 0:
                continue
            i = int(useful[np.argmax(np.asarray(row["scores"])[useful])])
            if best is None or row["scores"][i] > best["score"]:
                best = {"action": name, "index": i, "x": row["candidates"][i:i + 1],
                        "bundle": row["bundles"][i], "gain": float(row["gains"][i]),
                        "cost": float(row["costs"][i]), "score": float(row["scores"][i]),
                        "direction": (None if row["directions"] is None
                                      else row["directions"][i].copy()),
                        "refined": bool(row["refined"][i])}
        self.best = best

    def __repr__(self):
        b = self.best
        if b is None:
            if any(len(row["gains"]) for row in self.table.values()):
                return "ActionResult(nothing left to gain: no candidate has a positive gain)"
            return "ActionResult(no candidates)"
        return (f"ActionResult(best: {b['action']!r} at {np.round(b['x'][0], 4)}, gain "
                f"{b['gain']:.4e}, cost {b['cost']:.4g}, score {b['score']:.4e})")


def _check_bounds(bounds):
    b = np.asarray(bounds, dtype=float)
    if b.ndim != 2 or b.shape[1] != 2 or not np.all(np.isfinite(b)) or np.any(b[:, 0] >= b[:, 1]):
        raise ValueError(f"bounds must have shape (d, 2) with lower < upper for each input; got "
                         f"{np.asarray(bounds).tolist()}")
    return b


def _scores(action, reference, X, objective, continuous):
    costs = action._costs(X, continuous)
    bundles, gains, directions = action._score(reference, X)
    if objective is None:
        if np.any(costs <= 0):
            raise ValueError(f"action {action.name!r}: the default objective gain / cost needs "
                             "positive costs")
        scores = gains / costs
    else:
        scores = np.asarray(objective(gains, costs), dtype=float).reshape(len(X))
    return {"candidates": X, "gains": gains, "costs": costs, "scores": scores,
            "bundles": bundles, "directions": directions, "refined": np.zeros(len(X), bool)}


_FD_STEP = 1e-8              # finite-difference step in the box's unit coordinates


def _search_box(action, reference, bounds, objective, n_screen, n_refine, seed):
    """Screen a scrambled Sobol set in the box, refine the best with L-BFGS-B, keep both."""
    lo, hi = bounds[:, 0], bounds[:, 1]
    d = len(lo)
    U = qmc.Sobol(d, scramble=True, seed=seed).random(n_screen)
    row = _scores(action, reference, lo + U * (hi - lo), objective, True)
    order = np.argsort(row["scores"])[::-1][:n_refine]
    scale = float(np.max(np.abs(row["scores"]))) or 1.0       # objective of order one

    def f_and_grad(u):
        # the point and its d forward-difference steps (backward at the upper bound) in one
        # batched call; h is L-BFGS-B's own default finite-difference step
        u = np.clip(u, 0.0, 1.0)
        steps = np.where(u + _FD_STEP <= 1.0, _FD_STEP, -_FD_STEP)
        x = lo + np.vstack([u, u + np.diag(steps)]) * (hi - lo)
        s = -_scores(action, reference, x, objective, True)["scores"] / scale
        return s[0], (s[1:] - s[0]) / steps

    refined = []
    for i in order:
        res = minimize(f_and_grad, U[i], jac=True, method="L-BFGS-B",
                       bounds=[(0.0, 1.0)] * d, options={"maxiter": 30})
        if -res.fun * scale > row["scores"][i]:
            refined.append(lo + np.clip(res.x, 0.0, 1.0) * (hi - lo))
    if refined:
        extra = _scores(action, reference, np.array(refined), objective, True)
        for key in ("candidates", "gains", "costs", "scores"):
            row[key] = np.concatenate([row[key], extra[key]])
        row["bundles"] = row["bundles"] + extra["bundles"]
        if row["directions"] is not None:
            row["directions"] = np.vstack([row["directions"], extra["directions"]])
        row["refined"] = np.concatenate([row["refined"], np.ones(len(refined), bool)])
    return row


def best_action(reference, actions, candidates=None, objective=None, bounds=None, n_screen=256,
                n_refine=3, seed=0):
    """``Reference.best_action``: see its docstring."""
    actions = list(actions)
    names = [a.name for a in actions]
    if len(set(names)) != len(names):
        raise ValueError(f"action names must be unique; got {names}")
    if candidates is not None and bounds is not None:
        raise ValueError("give best_action candidates or bounds, not both (actions can have their "
                         "own)")
    shared = None if candidates is None else _points(candidates, "candidates")
    box = None if bounds is None else _check_bounds(bounds)
    table = {}
    for a in actions:
        X = a.candidates if a.candidates is not None else (None if a.bounds is not None else shared)
        B = a.bounds if a.bounds is not None else (box if X is None else None)
        if X is not None:
            table[a.name] = _scores(a, reference, X, objective, False)
        elif B is not None:
            if B.shape[0] != reference.X_ref.shape[1]:
                raise ValueError(f"action {a.name!r}: bounds for {B.shape[0]} inputs; the model "
                                 f"has {reference.X_ref.shape[1]}")
            table[a.name] = _search_box(a, reference, B, objective, int(n_screen),
                                        int(n_refine), seed)
        else:
            raise ValueError(f"action {a.name!r} has no candidates or bounds: give them to "
                             "best_action or to the action")
    return ActionResult(table)
