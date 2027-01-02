"""Inputs along which every slope is exactly 0: GP leaves them out, unless the values change with them. Needs the compiled part (python -m jetgp.core.build); skipped without it."""
import pickle

import numpy as np
import pytest
from scipy.stats.qmc import LatinHypercube

pytest.importorskip("jetgp.core._core", reason="jetgp.core is not built: python -m jetgp.core.build", exc_type=ImportError)
from jetgp.active_learning import Observations, Posterior  # noqa: E402
from jetgp.core import GP, Data, gradient, hessian  # noqa: E402

rng = np.random.default_rng(0)
LOW, WIDTH = np.array([-5.0, 100.0, 1e-3]), np.array([15.0, 800.0, 2e-3])              # three inputs in different units; the last one does nothing
E = np.eye(3)


def f(X):
    U = (X - LOW) / WIDTH
    return 50 * np.sin(5 * U[:, 0]) * np.exp(-U[:, 1])


def G(X):
    U = (X - LOW) / WIDTH
    return np.column_stack([250 * np.cos(5 * U[:, 0]) * np.exp(-U[:, 1]), -f(X), 0 * f(X)]) / WIDTH


def points(n, seed):
    return LOW + WIDTH * np.random.default_rng(seed).random((n, 3))


X, Z = points(12, 1), points(300, 2)


def noisy(G, share=0.02):
    """With noise wherever there is a slope at all, as a solver has it."""
    return np.where(G == 0, 0, G + share * np.abs(G).max(axis=0) * np.random.default_rng(3).normal(size=G.shape))


def error(model, truth=f):
    return np.sqrt(np.mean((model.predict(Z).mean - truth(Z)) ** 2)) / truth(Z).std()


def test_an_input_that_does_nothing():
    y = f(X) + np.random.default_rng(4).normal(size=12)
    model, without = GP(X, [Data(y), *gradient(noisy(G(X)))]).fit(), GP(X[:, :2], [Data(y), *gradient(noisy(G(X))[:, :2])]).fit()
    assert np.isinf(model.length_scales[2]) and np.isfinite(model.length_scales[:2]).all() and "(every slope along it is 0, and the values do not show that it matters)" in repr(model) and "slopes   36 at 12 points" in repr(model)
    np.testing.assert_allclose(model.predict(Z).mean, without.predict(Z[:, :2]).mean, rtol=1e-9)
    np.testing.assert_allclose(model.length_scales[:2], without.length_scales, rtol=1e-9)
    assert model.fitted_noise > 0.1                                     # perfect zeros do not say that there is no noise
    p = model.predict(Z, along=[E[2]], variance=True)
    assert not p.mean.any() and not p.variance.any()
    assert np.array_equal(model.predict(Z).mean, model.predict(Z + [0, 0, 1e6]).mean)


def test_an_input_that_matters_in_steps():
    """Flat at every run, but the values change with it."""
    stairs = lambda X: f(X) + 30 * np.floor(3 * (X[:, 2] - LOW[2]) / WIDTH[2])
    X = points(25, 5)
    model = GP(X, [Data(stairs(X), noise=0), *gradient(G(X), noise=0)]).fit()
    assert np.isfinite(model.length_scales).all() and "(every slope along it is 0, but the values change with it)" in repr(model)
    assert error(model, stairs) < 0.5


@pytest.mark.parametrize("seed, place", [(4, 0.5), (3, 0.85)])
def test_a_step_that_the_other_inputs_explain_away(seed, place):
    """Without the third input, the length scales of the others take the step for something of theirs, and from there no guess leads back to it."""
    X, Z = LatinHypercube(d=3, seed=seed).random(12), LatinHypercube(d=3, seed=99).random(300)
    smooth = lambda X: np.sin(5 * X[:, 0]) * np.exp(-X[:, 1]) + X[:, 0] * X[:, 1]
    step = lambda X: smooth(X) + 0.7 * (X[:, 2] > place)
    slopes = np.column_stack([5 * np.cos(5 * X[:, 0]) * np.exp(-X[:, 1]) + X[:, 1], -np.sin(5 * X[:, 0]) * np.exp(-X[:, 1]) + X[:, 0], 0 * X[:, 0]])
    model = GP(X, [Data(step(X), noise=0), *gradient(slopes, noise=0)]).fit()
    assert np.isfinite(model.length_scales[2]) and np.sqrt(np.mean((model.predict(Z).mean - step(Z)) ** 2)) < 0.5 * step(Z).std()


def test_what_counts_as_doing_nothing():
    g, flat = G(X), lambda *data: GP(X, [Data(f(X)), *data])._flat
    assert flat(*gradient(g)) == [2] and flat(*gradient(g)[:2]) == []                # not measured: not known
    assert flat(Data([0.0], along=[E[2]], at=[3])) == [] and flat(Data([0.0, 0.0], along=[-2 * E[2]], at=[3, 5])) == [2]        # one 0 can be a hilltop
    assert flat(Data([0.0, 1e-300], along=[E[2]], at=[3, 5])) == []
    assert flat(Data(np.zeros(12), along=[E[2]]), Data([1.0], along=[E[2], E[2]], at=[0])) == []             # a second derivative says otherwise
    assert flat(Data(np.zeros(12), along=[E[2]]), Data([1.0], along=[E[0], E[2]], at=[0])) == []
    tilted = np.array([1.0, 0.0, 1.0])
    assert flat(Data(np.zeros(12), along=[E[2]]), Data(np.ones(12), along=[tilted])) == [2]                   # it may all come from the first input
    every = np.zeros(12)
    assert flat(Data(every, along=[E[1]]), Data(every, along=[E[2]]), Data([1.0], along=[E[1] + E[2]], at=[4])) == []           # but this can only come from the two
    assert flat(Data(every, along=[np.tile(E[2], (12, 1))])) == [2] and GP(X, [Data(f(X)), *gradient(g)], isotropic=True)._flat == []


def test_every_other_way_in():
    H = np.zeros((12, 3, 3))
    U = (X - LOW) / WIDTH
    H[:, 0, 0], H[:, 1, 1], H[:, 0, 1] = -25 * f(X) / WIDTH[0] ** 2, f(X) / WIDTH[1] ** 2, -250 * np.cos(5 * U[:, 0]) * np.exp(-U[:, 1]) / WIDTH[0] / WIDTH[1]
    H[:, 1, 0] = H[:, 0, 1]
    data = [Data(f(X), noise=0), *gradient(G(X), noise=0), *hessian(H, noise=0)]
    for options, how in ((dict(), dict()), (dict(kernel="Matern"), dict()), (dict(), dict(rough_iterations=20)), (dict(), dict(points_per_group=3)), (dict(), dict(n_restart_optimizer=2, seed=7))):
        model = GP(X, data, **options).fit(**how)
        assert np.isinf(model.length_scales[2]) and error(model) < 0.05
    again = model.fit(x0=model.hyperparameters, n_restart_optimizer=1)
    assert np.isinf(again.length_scales[2]) and error(again) < 0.05


def test_all_inputs_flat():
    """Every slope 0, but not every value the same: steps in all inputs."""
    steps = lambda X: np.floor(2 * (X[:, 0] - LOW[0]) / WIDTH[0]) + 2 * np.floor(2 * (X[:, 1] - LOW[1]) / WIDTH[1])
    X = points(30, 6)
    model = GP(X, [Data(steps(X)), *gradient(np.zeros((30, 3)))]).fit()
    assert np.isfinite(model.length_scales).all() and error(model, steps) < 0.8


def test_flat_only_once_another_is():
    """With the third input flat, a slope of 0 along the second and the third is one along the second."""
    U = (X[:, 0] - LOW[0]) / WIDTH[0]
    data = [Data(50 * np.sin(5 * U)), Data(250 * np.cos(5 * U) / WIDTH[0], along=[E[0]]), Data(np.zeros(12), along=[E[2]]), Data(np.zeros(12), along=[E[1] + E[2]])]
    model = GP(X, data).fit()
    assert model._flat == [1, 2] and list(np.isinf(model.length_scales)) == [False, True, True]


def test_points_of_which_only_zeros_are_known():
    """A loop that goes back to an old run for a slope that turns out to be 0, and one that asks for nothing else at a new place."""
    data = [Data(f(X), noise=0), *gradient(G(X), noise=0)]
    plain, zero = GP(X, data).fit(), Data(np.zeros(3), along=[E[2]], noise=0)
    for where in (X[:3], points(3, 12)):
        model = plain.add(where, [zero]).fit()
        assert np.isinf(model.length_scales[2])
        np.testing.assert_allclose(model.predict(Z).mean, plain.predict(Z).mean, atol=1e-3 * plain.signal)


def test_groups_and_points_of_which_only_zeros_are_known():
    """No group is made of points that have nothing left."""
    data = [Data(f(X), noise=0), *gradient(G(X), noise=0)]
    model = GP(X, data).add(points(30, 12), [Data(np.zeros(30), along=[E[2]], noise=0)]).fit(points_per_group=2)
    assert np.isinf(model.length_scales[2])
    np.testing.assert_allclose(model.predict(Z).mean, GP(X, data).fit().predict(Z).mean, atol=0.05 * model.signal)


def test_exact_values_that_differ_in_it_alone():
    """One input varied at a time, with a step: no model without that input can be right, whatever its likelihood says."""
    step = lambda X: f(X) + 20 * (X[:, 2] > LOW[2] + 0.5 * WIDTH[2])
    centre = LOW + 0.45 * WIDTH
    X = np.array([centre] + [centre + s * WIDTH * e for e in E for s in (-0.4, -0.2, 0.2, 0.4)])
    for told in (dict(noise=0), dict()):
        model = GP(X, [Data(step(X), **told), *gradient(G(X), **told)]).fit()
        assert np.isfinite(model.length_scales[2]) and "but the values change with it" in repr(model)


def test_settings_remember_what_they_left_out():
    """add() changes no settings, and so nothing of what they were chosen on: a second slope of 0 does not make the first one go, and the model never knows less than before."""
    model = GP(X, [Data(f(X), noise=0), Data([0.0], along=[E[2]], at=[0], noise=0)])
    model.hyperparameters = [0.1, 0.0, -0.2, 0.2, -4.0]
    grown = model.add(X[3:4], [Data([0.0], along=[E[2]], noise=0)])
    assert grown._flat == [2] and (grown.predict(Z, variance=True).variance <= model.predict(Z, variance=True).variance * (1 + 1e-9)).all()
    trained = GP(X, [Data(f(X), noise=0), *gradient(G(X), noise=0)]).fit()
    later = trained.add(points(2, 9), [Data([1.0, 2.0], along=[E[2]])])
    assert len(later._settings.data.y) == len(trained._settings.data.y) + 2 and "left out when these settings were chosen" in repr(later)


def test_models_of_versions_that_left_nothing_out(tmp_path):
    """A file or a pickle without left_out: its settings were trained with the zeros, so the predictions use them."""
    model = GP(X, [Data(f(X) + 1, noise=0), *gradient(noisy(G(X)))])
    model.hyperparameters = [0.3, 0.0, -1.5, 0.2, -2.0]
    right = model.predict(Z, variance=True)
    assert len(model._settings.data.y) == 48 and model._settings.left_out == ()
    model.save(tmp_path / "model.npz")
    state = {name: value for name, value in model.__getstate__().items() if name not in ("_left_out", "_kept", "_flat")}
    old = object.__new__(GP)
    old.__setstate__(state)
    for again in (GP.load(tmp_path / "model.npz"), old):
        p = again.predict(Z, variance=True)
        assert np.array_equal(p.mean, right.mean) and np.array_equal(p.variance, right.variance)


def test_kept_grown_and_scored(tmp_path):
    model = GP(X, [Data(f(X), noise=0), *gradient(G(X), noise=0)]).fit()
    model.save(tmp_path / "model.npz")
    for copy in (GP.load(tmp_path / "model.npz"), pickle.loads(pickle.dumps(model))):
        assert repr(copy) == repr(model) and np.array_equal(copy.predict(Z).mean, model.predict(Z).mean)
    more = points(3, 8)
    grown = model.add(more, [Data(f(more), noise=0), Data([0.0, 0.0, 5.0], along=[E[2]], noise=0)])          # now a slope along it that is not 0
    assert np.isinf(grown.length_scales[2]) and np.isfinite(grown.predict(Z).mean).all() and grown._flat == []
    assert np.isfinite(grown.fit().length_scales).all()
    gains = Posterior(model).reference(Z[:50]).imse_reductions([Observations.directional(Z[:1], E[j][None]) for j in range(3)])
    assert gains[2] == 0 and (gains[:2] > 0).all()                      # a loop that buys slopes never buys this one
