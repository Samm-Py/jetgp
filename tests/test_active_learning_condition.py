"""jetgp.active_learning: Posterior.condition (AL PR 4a), against brute force.

Conditioning on observations z is a rank-k update of every covariance; with fixed
hyperparameters it must equal a model rebuilt with z in its training data (any values: the
posterior covariance does not depend on them). normalize=False, so the hyperparameters mean the
same in both models.
"""
import warnings

import numpy as np
import pytest

from jetgp.active_learning import Action, Observations, Posterior
from jetgp.full_degp.degp import degp

warnings.filterwarnings("ignore")

D, N = 2, 8
P = np.array([0.3, 0.1, 0.0, -2.0])
FIRST = [[[[1, 1]], [[2, 1]]]]


def _f(X):
    return np.sin(3 * X[:, 0]) + np.cos(2 * X[:, 1])


def _base(seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, (N, D))
    m = degp(X, [_f(X).reshape(-1, 1)], 1, D, [], derivative_locations=[], normalize=False,
             kernel="SE", kernel_type="anisotropic")
    return rng, X, m


def _rebuilt(X, x_new, rng):
    """The same GP with a value and gradient at x_new added (random values)."""
    Xa = np.vstack([X, x_new])
    y = [_f(Xa).reshape(-1, 1), rng.normal(size=(1, 1)), rng.normal(size=(1, 1))]
    return degp(Xa, y, 1, D, FIRST, derivative_locations=[[N], [N]], normalize=False,
                kernel="SE", kernel_type="anisotropic")


def test_condition_equals_the_rebuilt_model():
    rng, X, m = _base()
    post = Posterior(m, P)
    x_new = np.array([[0.4, 0.6]])
    z = Observations.value(x_new) + Observations.gradient(x_new)
    cond = post.condition(z)
    brute = Posterior(_rebuilt(X, x_new, rng), P)
    t = (Observations.value(rng.uniform(0, 1, (3, D))) + Observations.gradient(X[:2])
         + Observations.hessian(x_new) + Observations.directional(X[3:4], np.array([[0.6, 0.8]])))
    np.testing.assert_allclose(cond.cov(t), brute.cov(t), rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(cond.var(t), brute.var(t), rtol=1e-8, atol=1e-12)
    # MSE keeps the current model's scale (its training inputs' spread), not the rebuilt one's
    np.testing.assert_allclose(cond.mse(t) / cond.var(t), post.mse(t) / post.var(t), rtol=1e-10)
    np.testing.assert_allclose(cond.prior_cov(t), post.prior_cov(t), rtol=1e-12)
    R = rng.uniform(0, 1, (80, D))
    rc, rb = cond.reference(R), brute.reference(R)
    np.testing.assert_allclose(rc.imse(), rb.imse(), rtol=1e-8)
    cands = ([Observations.value(X[i:i + 1] + 0.05) for i in range(4)]
             + [Observations.gradient(X[:1])])
    np.testing.assert_allclose(rc.imse_reductions(cands), rb.imse_reductions(cands), rtol=1e-7,
                               atol=1e-14)


def test_chaining_and_the_original_unchanged():
    rng, X, m = _base(1)
    post = Posterior(m, P)
    t = Observations.value(rng.uniform(0, 1, (4, D))) + Observations.gradient(X[:1])
    before = post.cov(t)
    z1 = Observations.value(np.array([[0.2, 0.3]]))
    z2 = Observations.gradient(np.array([[0.7, 0.1]]))
    chained = post.condition(z1).condition(z2)
    np.testing.assert_allclose(chained.cov(t), post.condition(z1 + z2).cov(t), rtol=1e-10,
                               atol=1e-14)
    np.testing.assert_array_equal(post.cov(t), before)
    assert post.conditioned_on is None and len(chained.conditioned_on) == 3
    assert post.condition(Observations.value(np.zeros((0, D)))) is post


def test_condition_agrees_with_given_and_feeds_best_action():
    """Sammie's sequential directions: conditioning on D_v1 f(x) and choosing again equals
    best_direction with given=; best_action runs on the conditioned posterior."""
    rng, X, m = _base(2)
    post = Posterior(m, np.array([0.0, 0.0, 0.0, -3.0]))
    R = rng.uniform(0, 1, (100, D))
    x = X[[3]]
    v1, _ = post.reference(R).best_direction(x)
    first = Observations.directional(x, v1[None])
    v2a, g2a = post.condition(first).reference(R).best_direction(x)
    v2b, g2b = post.reference(R).best_direction(x, given=first)
    np.testing.assert_allclose(g2a, g2b, rtol=1e-7)
    assert abs(abs(v2a @ v2b) - 1) < 1e-6
    pool = rng.uniform(0, 1, (20, D))
    actions = [Action("value", Observations.value, cost=1.0)]
    p, gains = post, []
    for _ in range(3):                                         # a greedy batch of three
        best = p.reference(R).best_action(actions, pool).best
        gains.append(best["gain"])
        p = p.condition(best["bundle"])
    assert gains[0] >= gains[1] >= gains[2] > 0
    with pytest.raises(TypeError, match="Observations"):
        post.condition(np.zeros((1, D)))
