"""jetgp.active_learning actions and costs: Action and Reference.best_action (AL PR 3b).

Every gain in the table is the IMSE reduction of the bundle it lists (recomputed independently),
the best is the argmax of the scores, and costs take each of their forms.
"""
import warnings

import numpy as np
import pytest

from jetgp.active_learning import Action, ActionResult, Observations, Posterior
from jetgp.full_degp.degp import degp
from jetgp.full_gddegp.gddegp import gddegp

warnings.filterwarnings("ignore")

D = 2
P = np.array([0.3, 0.1, 0.0, -3.0])


def _f(X):
    return np.sin(3 * X[:, 0]) + np.cos(2 * X[:, 1])


def _setup(seed=0, model="degp"):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, (8, D))
    if model == "degp":
        m = degp(X, [_f(X).reshape(-1, 1)], 1, D, [], derivative_locations=[], normalize=False,
                 kernel="SE", kernel_type="anisotropic")
    else:
        m = gddegp(X, [_f(X).reshape(-1, 1)], 1, [], [], derivative_locations=[], n_bases=2,
                   normalize=False, kernel="SE", kernel_type="anisotropic")
    pool = rng.uniform(0, 1, (25, D))
    return rng, X, Posterior(m, P).reference(pool), pool


def _check_table(ref, result):
    for name, row in result.table.items():
        np.testing.assert_allclose(row["gains"], ref.imse_reductions(row["bundles"]), rtol=1e-8,
                                   atol=1e-14)
    best = max(((name, i) for name, row in result.table.items()
                for i in range(len(row["scores"]))),
               key=lambda k: result.table[k[0]]["scores"][k[1]])
    assert (result.best["action"], result.best["index"]) == best


@pytest.mark.parametrize("model", ["degp", "gddegp"])
def test_cost_forms_and_the_best(model):
    rng, X, ref, pool = _setup(model=model)
    stored = rng.uniform(0.5, 2.0, len(pool))
    actions = [
        Action("new value", lambda x: Observations.value(x), cost=1.0),
        Action("value + gradient", lambda x: Observations.value(x) + Observations.gradient(x),
               cost=lambda x: 1.0 + x[0, 0]),
        Action("stored run", lambda x: Observations.value(x), cost=stored),
    ]
    result = ref.best_action(actions, pool)
    assert isinstance(result, ActionResult) and "best:" in repr(result)
    _check_table(ref, result)
    np.testing.assert_allclose(result.table["value + gradient"]["costs"], 1.0 + pool[:, 0])
    np.testing.assert_allclose(result.table["stored run"]["costs"], stored)
    row = result.table[result.best["action"]]
    assert result.best["score"] == pytest.approx(row["scores"][result.best["index"]])
    np.testing.assert_array_equal(result.best["x"], row["candidates"][result.best["index"]][None])


@pytest.mark.parametrize("model", ["degp", "gddegp"])
def test_best_directional(model):
    """At existing points (another derivative there) and at new points with a value (base)."""
    rng, X, ref, pool = _setup(1, model)
    actions = [
        Action("derivative at a training point", Action.best_directional(order=1), cost=0.4,
               candidates=X),
        Action("new value + its best derivative",
               Action.best_directional(order=1, base=Observations.value), cost=1.4),
        Action("second-order derivative", Action.best_directional(order=2), cost=0.8,
               candidates=X[:3]),
    ]
    result = ref.best_action(actions, pool)
    _check_table(ref, result)
    row = result.table["new value + its best derivative"]
    V, extra = ref.best_directions(pool, 1, given=lambda x: Observations.value(x))
    np.testing.assert_allclose(row["directions"], V)
    np.testing.assert_allclose(row["gains"],
                               ref.imse_reductions([Observations.value(x[None]) for x in pool])
                               + extra, rtol=1e-8)
    assert result.table["derivative at a training point"]["candidates"] is not pool
    assert len(result.table["second-order derivative"]["gains"]) == 3
    if result.best["direction"] is not None:
        assert result.best["direction"].shape == (D,)


def test_objective_changes_the_choice():
    _, X, ref, pool = _setup(2)
    actions = [Action("value", lambda x: Observations.value(x), cost=1.0),
               Action("value + gradient",
                      lambda x: Observations.value(x) + Observations.gradient(x), cost=3.0)]
    by_ratio = ref.best_action(actions, pool)
    by_gain = ref.best_action(actions, pool, objective=lambda g, c: g)
    assert by_gain.best["action"] == "value + gradient"       # more information, ignoring cost
    g = by_ratio.table["value"]["gains"]
    np.testing.assert_allclose(by_ratio.table["value"]["scores"], g / 1.0)
    penalized = ref.best_action(actions, pool, objective=lambda g, c: g - 1.0 * c)
    assert penalized.best["action"] == "value"                # cost dominates


def test_errors():
    _, X, ref, pool = _setup(3)
    value = lambda x: Observations.value(x)
    with pytest.raises(ValueError, match="unique"):
        ref.best_action([Action("a", value, 1.0), Action("a", value, 2.0)], pool)
    with pytest.raises(ValueError, match="no candidates"):
        ref.best_action([Action("a", value, 1.0)])
    with pytest.raises(ValueError, match="one per candidate"):
        ref.best_action([Action("a", value, np.ones(3))], pool)
    with pytest.raises(ValueError, match="positive costs"):
        ref.best_action([Action("a", value, 0.0)], pool)
    with pytest.raises(ValueError, match="non-negative"):
        ref.best_action([Action("a", value, -1.0)], pool, objective=lambda g, c: g)
    with pytest.raises(TypeError, match="return Observations"):
        ref.best_action([Action("a", lambda x: x, 1.0)], pool)
    with pytest.raises(TypeError, match="template"):
        Action("a", "value", 1.0)
    with pytest.raises(ValueError, match="at least 1"):
        Action.best_directional(order=0)


def test_another_direction_where_the_gradient_is_known():
    """A training point whose gradient is in the data, with negligible noise: the posterior
    gradient covariance there is ~0, singular or (from round-off) slightly indefinite, depending on
    the setup. The best direction gains ~nothing, without error (before 2026-12-08, 7 of these 18
    setups raised LinAlgError; the docs example hit it)."""
    for seed in range(3):
        rng = np.random.default_rng(4 + seed)
        X = rng.uniform(0, 1, (8, D))
        G = rng.normal(size=(8, D))
        with_grad = [0, 2, 4, 6]
        m = degp(X, [_f(X).reshape(-1, 1), G[with_grad, :1], G[with_grad, 1:]], 1, D,
                 [[[[1, 1]], [[2, 1]]]], derivative_locations=[with_grad, with_grad],
                 normalize=True, kernel="SE", kernel_type="anisotropic")
        for ell in (0.3, -0.3):
            for log_noise in (-8.0, -12.0, -16.0):
                p = np.array([ell, ell, 0.0, log_noise])
                ref = Posterior(m, p).reference(rng.uniform(0, 1, (60, D)))
                _, known = ref.best_direction(X[[0]])
                _, unknown = ref.best_direction(X[[1]])
                assert unknown > 0 and abs(known) < 1e-6 * unknown
                result = ref.best_action(
                    [Action("derivative", Action.best_directional(order=1), cost=1.0)], X)
                assert result.best["index"] in (1, 3, 5, 7)      # a value-only point
