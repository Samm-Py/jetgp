"""jetgp.active_learning: actions searched over a box (AL PR 3c).

best_action screens a scrambled Sobol set in the box and refines the best screened points with
L-BFGS-B in the box's unit coordinates, keeping the best of both.
"""
import warnings

import numpy as np
import pytest

from jetgp.active_learning import Action, Observations, Posterior
from jetgp.full_degp.degp import degp

warnings.filterwarnings("ignore")

D = 2
P = np.array([-0.4, -0.5, 0.0, -6.0])
BOX = [[0.0, 1.0], [0.0, 1.0]]


def _setup(scale=np.ones(D), seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, (8, D))
    f = np.sin(4 * X[:, 0]) * np.cos(3 * X[:, 1]) + 0.5 * X[:, 0]
    G = rng.normal(size=(8, D)) / scale
    wg = [0, 2, 4, 6]
    m = degp(X * scale, [f[:, None], G[wg, :1], G[wg, 1:]], 1, D, [[[[1, 1]], [[2, 1]]]],
             derivative_locations=[wg, wg], normalize=True, kernel="SE", kernel_type="anisotropic")
    R = np.random.default_rng(7).uniform(0, 1, (200, D)) * scale
    return X * scale, Posterior(m, P).reference(R)


def test_box_search_reaches_the_peak():
    X, ref = _setup()
    action = Action("new value", Observations.value, cost=1.0)
    result = ref.best_action([action], bounds=BOX, n_screen=64)
    g = np.linspace(0, 1, 81)
    G1, G2 = np.meshgrid(g, g)
    grid = ref.imse_reductions([Observations.value(x[None]) for x in np.c_[G1.ravel(), G2.ravel()]])
    assert result.best["gain"] >= grid.max() * (1 - 1e-6)    # at least the 81^2 grid's best
    assert result.best["refined"]
    assert np.all((result.best["x"] >= 0) & (result.best["x"] <= 1))
    row = result.table["new value"]
    assert len(row["gains"]) == 64 + row["refined"].sum() and 1 <= row["refined"].sum() <= 3
    np.testing.assert_allclose(row["gains"], ref.imse_reductions(row["bundles"]), rtol=1e-8)


def test_discrete_and_box_actions_in_one_call():
    X, ref = _setup(seed=1)
    actions = [
        Action("derivative at a training point", Action.best_directional(order=1), cost=0.4,
               candidates=X),
        Action("new value", Observations.value, cost=lambda x: 1.0 + x[0, 0]),
        Action("new value, left half", Observations.value, cost=1.0,
               bounds=[[0.0, 0.5], [0.0, 1.0]]),
    ]
    result = ref.best_action(actions, bounds=BOX, n_screen=32, n_refine=2)
    assert len(result.table["derivative at a training point"]["gains"]) == len(X)
    assert not result.table["derivative at a training point"]["refined"].any()
    left = result.table["new value, left half"]["candidates"]
    assert np.all(left[:, 0] <= 0.5)
    costs = result.table["new value"]["costs"]
    np.testing.assert_allclose(costs, 1.0 + result.table["new value"]["candidates"][:, 0])
    best = max(((n, i) for n, r in result.table.items() for i in range(len(r["scores"]))),
               key=lambda k: result.table[k[0]]["scores"][k[1]])
    assert (result.best["action"], result.best["index"]) == best


def test_input_units_do_not_change_the_search():
    """Inputs x (100, 0.01): the same physical optimum (the search runs in unit coordinates)."""
    s = np.array([100.0, 0.01])
    _, ref1 = _setup()
    _, ref2 = _setup(scale=s)
    a = [Action("new value", Observations.value, cost=1.0)]
    r1 = ref1.best_action(a, bounds=BOX, n_screen=64)
    r2 = ref2.best_action(a, bounds=np.array(BOX) * s[:, None], n_screen=64)
    np.testing.assert_allclose(r2.best["x"] / s, r1.best["x"], atol=1e-4)
    np.testing.assert_allclose(r2.best["gain"], r1.best["gain"], rtol=1e-6)


def test_seed_and_best_directional_in_a_box():
    _, ref = _setup(seed=2)
    a = [Action("new value + its best derivative",
                Action.best_directional(order=1, base=Observations.value), cost=1.4)]
    r1 = ref.best_action(a, bounds=BOX, n_screen=32, n_refine=1, seed=3)
    r2 = ref.best_action(a, bounds=BOX, n_screen=32, n_refine=1, seed=3)
    np.testing.assert_array_equal(r1.best["x"], r2.best["x"])
    assert r1.best["direction"].shape == (D,)
    np.testing.assert_allclose(r1.best["gain"], ref.imse_reduction(r1.best["bundle"]), rtol=1e-8)


def test_errors():
    X, ref = _setup(seed=3)
    value = Observations.value
    with pytest.raises(ValueError, match="candidates or bounds, not both"):
        Action("a", value, 1.0, candidates=X, bounds=BOX)
    with pytest.raises(ValueError, match="candidates or bounds, not both"):
        ref.best_action([Action("a", value, 1.0)], candidates=X, bounds=BOX)
    with pytest.raises(ValueError, match="per-candidate cost array needs candidates"):
        ref.best_action([Action("a", value, np.ones(4))], bounds=BOX)
    with pytest.raises(ValueError, match="lower < upper"):
        Action("a", value, 1.0, bounds=[[1.0, 0.0], [0.0, 1.0]])
    with pytest.raises(ValueError, match="shape"):
        ref.best_action([Action("a", value, 1.0)], bounds=[0.0, 1.0])
    with pytest.raises(ValueError, match="bounds for 3 inputs"):
        ref.best_action([Action("a", value, 1.0)], bounds=[[0, 1]] * 3)
    with pytest.raises(ValueError, match="no candidates or bounds"):
        ref.best_action([Action("a", value, 1.0)])
