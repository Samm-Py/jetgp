"""jetgp.active_learning: Reference.select_greedy (AL PR 4b), against brute-force greedy.

Each pick must be the candidate with the largest IMSE reduction after the earlier picks, computed
afresh with imse_reduction; the rank-1 updates must give the same order and gains.
"""
import warnings

import numpy as np
import pytest

from jetgp.active_learning import Observations, Posterior, Selection
from jetgp.full_degp.degp import degp
from jetgp.full_gddegp.gddegp import gddegp

warnings.filterwarnings("ignore")

D = 2
P = np.array([0.0, -0.1, 0.0, -3.0])


def _setup(seed=0, model="degp"):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, (6, D))
    y = [(np.sin(3 * X[:, 0]) + np.cos(2 * X[:, 1])).reshape(-1, 1)]
    if model == "degp":
        m = degp(X, y, 1, D, [], derivative_locations=[], normalize=False, kernel="SE",
                 kernel_type="anisotropic")
    else:
        m = gddegp(X, y, 1, [], [], derivative_locations=[], n_bases=2, normalize=False,
                   kernel="SE", kernel_type="anisotropic")
    ref = Posterior(m, P).reference(rng.uniform(0, 1, (80, D)))
    new = rng.uniform(0, 1, (3, D))
    bundle = Observations.value(new) + Observations.gradient(new) + Observations.hessian(new)
    return X, ref, bundle


@pytest.mark.parametrize("model", ["degp", "gddegp"])
def test_matches_brute_force_greedy(model):
    _, ref, bundle = _setup(model=model)
    sel = ref.select_greedy(bundle, fraction=1.0)
    assert isinstance(sel, Selection) and "Selection(" in repr(sel)
    np.testing.assert_allclose(sel.total, ref.imse_reduction(bundle), rtol=1e-8)
    chosen, before = [], 0.0
    for step in range(len(sel.indices)):
        rest = [i for i in range(len(bundle)) if i not in chosen]
        gains = [ref.imse_reduction(bundle[chosen + [i]]) - before for i in rest]
        best = rest[int(np.argmax(gains))]
        assert sel.indices[step] == best
        np.testing.assert_allclose(sel.gains[step], max(gains), rtol=1e-6, atol=1e-12 * sel.total)
        chosen.append(best)
        before = ref.imse_reduction(bundle[chosen])
        np.testing.assert_allclose(sel.cumulative[step], before, rtol=1e-6)


def test_stopping_rules():
    _, ref, bundle = _setup(1)
    default = ref.select_greedy(bundle)
    assert default.stopped_by == "fraction" and default.fraction >= 0.99
    # it stopped as soon as it could
    assert default.fraction - default.gains[-1] / default.total < 0.99
    half = ref.select_greedy(bundle, fraction=0.5)
    assert half.fraction >= 0.5 and len(half.indices) < len(default.indices)
    three = ref.select_greedy(bundle, k=3)
    assert len(three.indices) == 3 and three.stopped_by == "k"
    np.testing.assert_array_equal(three.indices, default.indices[:3])
    stingy = ref.select_greedy(bundle, min_gain=default.gains[1] * 1.0001)
    assert len(stingy.indices) == 1 and stingy.stopped_by == "min_gain"
    for bad in (0.0, 1.5):
        with pytest.raises(ValueError, match="fraction"):
            ref.select_greedy(bundle, fraction=bad)


def test_closure_and_allowed():
    X, ref, bundle = _setup(2)
    sel = ref.select_greedy(bundle, fraction=1.0, closure=True)
    order = {int(i): step for step, i in enumerate(sel.indices)}
    for i, step in order.items():
        x, f = bundle.points[i], bundle.functionals[i]
        alpha = next(iter(f))
        for j, p in enumerate(alpha):
            if p > 0:
                beta = alpha[:j] + (p - 1,) + alpha[j + 1:]
                parent = [q for q in range(len(bundle)) if np.array_equal(bundle.points[q], x)
                          and bundle.functionals[q] == {beta: 1.0}]
                assert parent and parent[0] in order and order[parent[0]] < step
    # a parent that is not offered does not block: gradients at training points (values known)
    grads = Observations.gradient(X[:2])
    assert len(ref.select_greedy(grads, fraction=1.0, closure=True).indices) > 0
    only_values = ref.select_greedy(bundle, fraction=1.0,
                                    allowed=lambda chosen, c: c.orders[0] == 0)
    assert all(bundle.orders[i] == 0 for i in only_values.indices)
    assert len(only_values.indices) == 3 and only_values.stopped_by == "exhausted"


@pytest.mark.parametrize("model", ["degp", "gddegp"])
def test_many_picks_add_up(model):
    """More than a hundred picks: the gains of the first k add up to the reduction of these k
    observations taken together, for any k."""
    _, ref, _ = _setup(model=model)
    new = np.random.default_rng(5).uniform(0, 1, (45, D))
    bundle = Observations.value(new) + Observations.gradient(new)
    sel = ref.select_greedy(bundle, fraction=1.0, k=133)
    assert len(sel.indices) == len(set(sel.indices)) == 133
    for k in (1, 2, 63, 64, 65, 66, 128, 129, 130, 133):
        together = ref.imse_reduction(bundle[sel.indices[:k]])
        np.testing.assert_allclose(sel.cumulative[k - 1], together, rtol=1e-8)
