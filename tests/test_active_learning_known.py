"""jetgp.active_learning: observations the posterior already knows score nothing.

Once training drives the noise to its floor (10^-16), the posterior variance of a value at a
training point is round-off (~1e-29), and so is its covariance with the reference points;
their ratio used to give it a gain larger than all the variance left, so best_action proposed
existing training points and add refused them as replicates. Every inverse now drops the
directions whose posterior variance plus noise is below 1e-10 of their prior variance
(directions.KNOWN), as best_directions already did.
"""
import warnings

import numpy as np
import pytest
from scipy.stats import qmc

from jetgp.active_learning import Action, Observations, Posterior
from jetgp.full_degp.degp import degp
from jetgp.full_gddegp.gddegp import gddegp
from jetgp.sdegp.sdegp import sdegp

warnings.filterwarnings("ignore")

D = 2
FIRST = [[[[1, 1]], [[2, 1]]]]
FLOOR = -16.0                 # log10 noise parameter at its lower bound


def _f(X):
    return np.sin(3 * X[:, 0]) + np.cos(2 * X[:, 1])


def _models(noise=FLOOR):
    """DEGP and GDDEGP with values everywhere and derivatives at half the points (the other half
    value only), and SDEGP 'degp' with gradients everywhere; hyperparameters fixed."""
    rng = np.random.default_rng(0)
    n = 12
    X = rng.uniform(0, 1, (n, D))
    half = list(range(0, n, 2))
    p = np.array([0.3, 0.1, 0.0, noise])
    y = [_f(X)[:, None], rng.normal(size=(len(half), 1)), rng.normal(size=(len(half), 1))]
    m = degp(X, y, 1, D, FIRST, derivative_locations=[half, half], normalize=True, kernel="SE",
             kernel_type="anisotropic")
    rays = rng.normal(size=(n, D))
    rays = (rays / np.linalg.norm(rays, axis=1, keepdims=True)).T
    g = gddegp(X, [_f(X)[:, None], rng.normal(size=(len(half), 1))], 1, [rays[:, half]],
               [[[[1, 1]]]], derivative_locations=[half], normalize=True, kernel="SE",
               kernel_type="anisotropic")
    y2 = [_f(X)[:, None], rng.normal(size=(n, 1)), rng.normal(size=(n, 1))]
    s = sdegp(X, y2, 1, 4, normalize=True, kernel="SE", kernel_type="anisotropic",
              partition_seed=3)
    return {"degp": (m, p, X, 1), "gddegp": (g, p, X, 1), "sdegp_degp": (s, p, X, 0)}


@pytest.mark.parametrize("name", ["degp", "gddegp", "sdegp_degp"])
def test_a_known_value_gains_nothing(name):
    m, p, X, i = _models()[name]                       # X[i]: a training point (value only for
    post = Posterior(m, p)                             # DEGP / GDDEGP; gradient too for SDEGP)
    ref = post.reference(np.random.default_rng(1).uniform(0, 1, (128, D)))
    x = X[i:i + 1]
    value = Observations.value(x)
    assert ref.imse_reduction(value) == 0.0
    # a bundle with the known value gains what its other part gains after the value
    both = ref.imse_reduction(value + Observations.gradient(x))
    after = post.condition(value).reference(ref.X_ref).imse_reduction(Observations.gradient(x))
    np.testing.assert_allclose(both, after, rtol=1e-8, atol=1e-14)
    assert both <= ref.imse()


def test_a_known_value_among_other_candidates():
    """Scored together with observations of other sizes and units, known ones still gain nothing."""
    m, p, X, i = _models()["degp"]
    ref = Posterior(m, p).reference(np.random.default_rng(1).uniform(0, 1, (128, D)))
    x, tiny = X[i:i + 1], np.array([[1e-5, 0.0]])                # a very short direction: a tiny variance
    lists = [Observations.value(x), Observations.directional(np.array([[0.3, 0.7]]), tiny)]
    for some in (lists, lists[::-1]):
        gains = ref.imse_reductions(some)
        np.testing.assert_allclose(gains, [ref.imse_reduction(z) for z in some], rtol=1e-9)
        assert sorted(gains > 0) == [False, True]


def test_numbers_that_overflow_are_an_error_not_a_gain_of_zero():
    m, p, X, i = _models()["degp"]
    post = Posterior(m, p)
    ref = post.reference(np.random.default_rng(1).uniform(0, 1, (20, D)))
    fine = Observations.value(np.array([[0.3, 0.7]]))
    broken = Observations.directional(np.array([[0.4, 0.6]]), np.array([[1e160, 0.0]]))
    for call in (lambda: ref.imse_reductions([fine, broken]), lambda: post.condition(broken)):
        with np.errstate(all="ignore"), pytest.raises(ValueError):
            call()


def test_conditioning_on_a_known_value_changes_nothing():
    m, p, X, i = _models()["degp"]
    post = Posterior(m, p)
    probe = (Observations.value(np.array([[0.3, 0.7], [0.9, 0.2]]))
             + Observations.gradient(X[i:i + 1]))
    np.testing.assert_allclose(post.condition(Observations.value(X[i:i + 1])).cov(probe),
                               post.cov(probe), rtol=1e-10, atol=1e-12)


def test_select_greedy_skips_known_candidates():
    m, p, X, _ = _models()["degp"]
    ref = Posterior(m, p).reference(np.random.default_rng(1).uniform(0, 1, (128, D)))
    cands = Observations.value(X[:4]) + Observations.value(np.array([[0.5, 0.5]]))
    sel = ref.select_greedy(cands, fraction=0.999)
    assert sel.indices == [4]
    assert sel.total <= ref.imse()


def test_best_action_does_not_propose_training_points():
    """The reported case: a design from the same scrambled Sobol sequence best_action screens
    with (seed 0), so the screen starts with the training points."""
    X = qmc.Sobol(D, scramble=True, seed=0).random(5)
    m = degp(X, [_f(X)[:, None], np.zeros((0, 1)), np.zeros((0, 1))], 1, D, FIRST,
             derivative_locations=[[], []], normalize=True, kernel="SE",
             kernel_type="anisotropic")
    post = Posterior(m, np.array([0.3, 0.1, 0.0, FLOOR]))
    ref = post.reference(qmc.Sobol(D, scramble=True, seed=1).random(128))
    box = np.array([[0.0, 1.0], [0.0, 1.0]])
    result = ref.best_action([Action("value", Observations.value, cost=1.0, bounds=box)],
                             n_screen=64, n_refine=1)
    row = result.table["value"]
    at_training = np.array([np.min(np.linalg.norm(X - c, axis=1)) < 1e-12
                            for c in row["candidates"]])
    assert at_training.any()                              # the screen did contain them
    assert np.all(row["gains"][at_training] == 0.0)
    assert np.min(np.linalg.norm(X - result.best["x"], axis=1)) > 1e-6
    assert result.best["gain"] <= ref.imse()
    post.add(result.best["bundle"], _f(result.best["x"]))  # not a replicate


@pytest.mark.parametrize("name", ["degp", "gddegp", "sdegp_degp"])
def test_scores_unchanged_when_nothing_is_known(name):
    """Well-conditioned (noise 10^-3): the gains equal c^T S^-1 c by a direct solve."""
    m, p, X, _ = _models(noise=-3.0)[name]
    post = Posterior(m, p)
    R = np.random.default_rng(1).uniform(0, 1, (64, D))
    ref = post.reference(R)
    x = np.array([[0.4, 0.6]])
    for z in (Observations.value(x), Observations.value(x) + Observations.gradient(x)):
        C = post.cov(Observations.value(R), z)
        S = post.cov(z) + np.diag(post.noise(z))
        direct = np.mean(np.einsum('ij,ji->i', C, np.linalg.solve(S, C.T)))
        np.testing.assert_allclose(ref.imse_reduction(z), direct, rtol=1e-9)


def test_best_action_reports_nothing_left_to_gain():
    """Every candidate known (values at training points, noise at its floor): best is None, and
    the result says why."""
    m, p, X, _ = _models()["degp"]
    ref = Posterior(m, p).reference(np.random.default_rng(1).uniform(0, 1, (128, D)))
    result = ref.best_action([Action("value", Observations.value, cost=1.0)], candidates=X[:4])
    assert np.all(result.table["value"]["gains"] == 0.0)
    assert result.best is None
    assert "nothing left to gain" in repr(result)


def test_a_zero_gain_never_wins_whatever_its_score():
    """With objective gain - cost, a free known value scores 0, above a useful but costly fresh
    value (negative score); the fresh value is still the best, since a zero gain is worth nothing."""
    m, p, X, _ = _models()["degp"]
    ref = Posterior(m, p).reference(np.random.default_rng(1).uniform(0, 1, (128, D)))
    actions = [Action("known", Observations.value, cost=0.0, candidates=X[:1]),
               Action("fresh", Observations.value, cost=1.0, candidates=np.array([[0.5, 0.5]]))]
    result = ref.best_action(actions, objective=lambda g, c: g - c)
    assert result.table["known"]["scores"][0] > result.table["fresh"]["scores"][0]
    assert result.best["action"] == "fresh"
