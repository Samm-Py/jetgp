"""Training a GP on groups of points: the same groups, likelihood and training as today's SDEGP, and what holds for any data. Needs the compiled part
(python -m jetgp.core.build); skipped without it."""
import gc
import weakref

import numpy as np
import pytest

pytest.importorskip("jetgp.core._core", reason="jetgp.core is not built: python -m jetgp.core.build", exc_type=ImportError)
from jetgp.core import GP, Data, _core  # noqa: E402
from jetgp.core import gp as module  # noqa: E402
from jetgp.core import groups  # noqa: E402

LOW, WIDTH = np.array([-5.0, 100.0, 0.0]), np.array([15.0, 800.0, 0.01])
W = np.array([4.0, -2.0, 0.7]) / WIDTH
AXES = np.eye(3)


def f(X, *along):
    u, k = (X - LOW) @ W, len(along)
    return 100 * [np.sin, np.cos, lambda t: -np.sin(t)][k](u) * np.prod([v @ W * np.ones(len(X)) for v in along] or [np.ones(len(X))], axis=0)


def points(n, seed):
    return LOW + WIDTH * np.random.default_rng(seed).uniform(size=(n, 3))


def pair(n=34, count=5, kernel="SE", isotropic=False):
    """Today's SDEGP and a GP: values everywhere, slopes along every input, two of them at some points only."""
    from jetgp.sdegp.sdegp import sdegp
    X, some = points(n, 0), [list(range(n)), list(range(0, n, 2)), list(range(0, n, 3))]
    y, noise = [f(X)] + [f(X[at], AXES[i]) for i, at in enumerate(some)], np.r_[np.full(n, 0.3), np.full(n, 0.02), np.full(len(some[1]), 0.01), np.zeros(len(some[2]))]
    old = sdegp(X, [v[:, None] for v in y], 1, count, der_indices=[[[[1, 1]], [[2, 1]], [[3, 1]]]], derivative_locations=some, sigma_data=noise, kernel=kernel,
                kernel_type="isotropic" if isotropic else "anisotropic", **(dict(smoothness_parameter=2) if kernel == "Matern" else {}))
    new = GP(X, [Data(y[0], noise=0.3), Data(y[1], along=[AXES[0]], noise=0.02), Data(y[2], along=[AXES[1]], at=some[1], noise=0.01),
                 Data(y[3], along=[AXES[2]], at=some[2])], kernel=kernel,
             smoothness=2 if kernel == "Matern" else None, isotropic=isotropic)
    return old, new


@pytest.mark.parametrize("n,count", [(34, 5), (30, 3), (60, 12)])
def test_the_groups_of_sdegp(n, count):
    old, new = pair(n, count)
    found, links = groups.split(new._X, new._lines, count)
    named = lambda groups_, links_: ({frozenset(g) for g in groups_}, {frozenset((frozenset(groups_[i]), frozenset(groups_[j]))) for i, j in links_})
    assert named(found, links) == named(old.slices, old.partition_edges)       # their numbers do not matter


@pytest.mark.parametrize("known", [0, 1, 3])
def test_units_do_not_change_the_groups(known):
    """Whatever slopes are known; SDEGP's average for an input without slopes depends on the units."""
    X, scale = points(30, 7), np.array([1e-4, 3.0, 1e6])
    one, other = (groups.split(X * s, GP(X * s, [Data(f(X))] + [Data(f(X, AXES[i]) / s[i], along=[AXES[i]]) for i in range(known)])._lines, 5) for s in (np.ones(3), scale))
    assert [list(g) for g in one[0]] == [list(g) for g in other[0]] and one[1] == other[1] and sorted(np.concatenate(one[0])) == list(range(30))


@pytest.mark.parametrize("kernel,isotropic", [("SE", False), ("Matern", False), ("SE", True)])
def test_the_likelihood_of_sdegp(kernel, isotropic):
    old, new = pair(kernel=kernel, isotropic=isotropic)
    x = np.r_[[-0.2] if isotropic else [-0.2, 0.1, -0.5], 0.3, -3.5]
    value, slope = old.optimizer.nll_and_grad(x)
    e = new._likelihood(34 / 5).evaluate(x)
    assert np.isclose(e.value, float(value), rtol=1e-10) and np.abs(e.gradient - np.ravel(slope)).max() < 1e-8 * np.abs(slope).max()
    assert new._likelihood(34 / 5).evaluate(x, False).value == e.value and new._likelihood(34 / 5).evaluate(x, False).gradient is None


def test_trains_as_sdegp():
    old, new = pair()
    x = old.optimize_hyperparameters()
    new.fit(points_per_group=34 / 5)
    assert abs(old.optimizer.nll_wrapper(new.hyperparameters) - old.optimizer.nll_wrapper(x)) < 0.01


@pytest.fixture
def mixed():
    """Values at most points, one ray per point, second derivatives, a point given twice."""
    X = points(24, 1)
    X[23] = X[4]
    rng = np.random.default_rng(2)
    at, some, rays = np.arange(24), [1, 4, 8, 15, 20], rng.standard_normal((24, 3)) * WIDTH
    return GP(X, [Data(f(X[:23]), at=at[:23]), Data(f(X, rays), along=[rays]), Data(f(X[some], AXES[0], AXES[2]), along=[AXES[0], AXES[2]], at=some, noise=0.1)])


def test_any_data(mixed):
    """The gradient is the slope of the value, every observation is counted once in all, and training learns the function."""
    parts = groups.blocks(*groups.split(mixed._X, mixed._lines, 6))
    counted = np.zeros(24)
    for weight, at in parts:
        counted[at] += weight
    assert np.array_equal(counted, np.ones(24))
    L, x, h = mixed._likelihood(4), np.array([-0.3, 0.1, -0.2, 0.4, -3.0]), 1e-5
    numeric = [(L.evaluate(x + h * e, False).value - L.evaluate(x - h * e, False).value) / (2 * h) for e in np.eye(5)]
    assert np.allclose(L.evaluate(x).gradient, numeric, rtol=1e-6, atol=1e-6 * np.abs(numeric).max())
    Z = points(300, 3)
    mean = mixed.fit(points_per_group=4).predict(Z).mean
    assert np.sqrt(np.mean((mean - f(Z)) ** 2)) < 0.02 * f(Z).std()


def test_independent_groups_lose_nothing():
    """Two far clusters say nothing about each other, and a third one near the first: then the sum is the likelihood of all the data."""
    X = np.concatenate([points(5, 4), points(5, 5), points(5, 6) + 1000 * WIDTH])
    model = GP(X, [Data(f(X)), Data(f(X, AXES[1]), along=[AXES[1]])])
    x = np.array([2.0, 2.0, 2.0, 0.0, -3.0])
    links = [(0, 1), (1, 2)]
    parts = groups.blocks([np.arange(5), np.arange(5, 10), np.arange(10, 15)], links)
    make = lambda at: module.Likelihood(*(lambda d: (d.observations, d.y))(module._Normalized(X[at], groups.lines_at(model._lines, at, 15), like=model._data)), **model._options)
    total = groups.GroupedLikelihood([(w, make(at)) for w, at in parts]).evaluate(x).value
    whole = model._likelihood().evaluate(x).value
    pair_lost = make(np.arange(10)).evaluate(x).value - make(np.arange(5)).evaluate(x).value - make(np.arange(5, 10)).evaluate(x).value
    assert np.isclose(total, whole, rtol=1e-9) and np.isfinite(pair_lost)


def test_few_points_train_on_everything(mixed):
    for size in (10, 23, 1000):
        assert isinstance(mixed._likelihood(size), module.Likelihood)
    assert isinstance(mixed._likelihood(8), groups.GroupedLikelihood)
    if _core.backend() != "Cuda":
        assert np.array_equal(mixed.fit(1000, n_restart_optimizer=1).hyperparameters, mixed.fit(n_restart_optimizer=1).hyperparameters)
    for wrong in (0, -3, 0.5, np.nan):
        with pytest.raises(ValueError, match="points_per_group"):
            mixed.fit(points_per_group=wrong)


def test_rough_first_descents_use_groups_of_three(mixed, monkeypatch):
    seen, search = {}, module.lbfgs

    def spy(function, lower, upper, **options):
        seen.update(options)
        return search(function, lower, upper, **options)
    monkeypatch.setattr(module, "lbfgs", spy)
    x = np.array([-0.3, 0.1, -0.2, 0.4, -3.0])
    right = mixed._likelihood(3).evaluate(x).value
    values = []
    evaluate = groups.GroupedLikelihood.evaluate
    monkeypatch.setattr(groups.GroupedLikelihood, "evaluate", lambda self, y, gradient=True: values.append(len(self._weighted)) or evaluate(self, y, gradient))
    mixed.fit(rough_iterations=5, n_restart_optimizer=3)
    assert callable(seen["rough_func_and_grad"]) and values and len(set(values)) == 1 and np.isfinite(right)
    mine = lambda y: (0.0, np.zeros(5))
    mixed.fit(rough_iterations=5, n_restart_optimizer=2, rough_func_and_grad=mine)
    assert seen["rough_func_and_grad"] is mine


def test_a_small_likelihood_that_fails_fails_all(mixed, monkeypatch):
    L = mixed._likelihood(4)
    _, last = L._weighted[-1]
    monkeypatch.setattr(last, "evaluate", lambda x, gradient=True: groups.Evaluation(1e6, np.zeros(5), True))
    e = L.evaluate(np.array([-0.3, 0.1, -0.2, 0.4, -3.0]))
    assert e.failed and e.value == 1e6 and not e.gradient.any()


def test_the_memory_is_given_back(mixed, monkeypatch):
    made, make = [], module.Likelihood.__init__

    def watched(self, *args, **options):
        make(self, *args, **options)
        made.append(weakref.ref(self._core))
    monkeypatch.setattr(module.Likelihood, "__init__", watched)
    gc.collect()
    gc.disable()
    try:
        mixed.fit(points_per_group=4, rough_iterations=5, n_restart_optimizer=2)
        assert len(made) > 10 and not any(core() is not None for core in made)
    finally:
        gc.enable()


def test_running_out_of_memory_halfway(mixed, monkeypatch):
    """What was made before is given back at once."""
    made, make = [], module.Likelihood.__init__

    def scarce(self, *args, **options):
        if len(made) == 4:
            raise MemoryError
        make(self, *args, **options)
        made.append(weakref.ref(self._core))
    monkeypatch.setattr(module.Likelihood, "__init__", scarce)
    with pytest.raises(MemoryError) as error:
        mixed.fit(points_per_group=4)
    assert len(made) == 4 and not any(core() is not None for core in made), error


def test_slopes_along_an_idle_input_only():
    """They are all 0 and say nothing about which inputs matter; no warning, no error (Safety_Wren)."""
    X, Z = points(24, 8), points(200, 9)
    X, Z = np.c_[X, np.linspace(0, 1, 24)], np.c_[Z, np.full(200, 0.5)]
    model = GP(X, [Data(f(X[:, :3])), Data(np.zeros(24), along=[np.eye(4)[3]])])
    for options in (dict(points_per_group=4), dict(rough_iterations=10)):
        assert np.sqrt(np.mean((model.fit(**options).predict(Z).mean - f(Z[:, :3])) ** 2)) < 0.1 * f(Z[:, :3]).std()


def test_repeated_measurements_stay_together():
    """Twelve places measured four times: a group is so many different places (Safety_Wren)."""
    P = points(12, 10)
    X = np.concatenate([P] * 4)
    y = f(X) + 0.5 * np.random.default_rng(11).standard_normal(48)
    model = GP(X, [Data(y)])
    found, links = groups.split(model._X, model._lines, 4)
    assert all(len(g) == 12 and len(np.unique(g % 12)) == 3 for g in found) and len(links) == 3
    assert isinstance(model._likelihood(5), module.Likelihood)              # 12 places make two groups of 5
    Z = points(200, 12)
    error = lambda m: np.sqrt(np.mean((m.predict(Z).mean - f(Z)) ** 2))
    assert error(model.fit(points_per_group=3)) < 2 * error(GP(X, [Data(y)]).fit())
