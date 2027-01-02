"""jetgp.core's public class, GP: the same answers as today's models in the units of the data, training, and what it refuses. Needs the compiled part
(python -m jetgp.core.build); skipped without it."""
import gc
import threading
import warnings
import weakref
from copy import copy

import numpy as np
import pytest

pytest.importorskip("jetgp.core._core", reason="jetgp.core is not built: python -m jetgp.core.build", exc_type=ImportError)
from jetgp.core import GP, Data, _core, gradient, hessian, main_terms  # noqa: E402
from jetgp.core import gp as module  # noqa: E402
from jetgp.core.likelihood import PENALTY, Evaluation  # noqa: E402

LOW, WIDTH = np.array([-5.0, 100.0]), np.array([15.0, 800.0])          # two inputs in very different units
E1, E2 = np.eye(2)


def f(X, *along):
    """1000 sin(u) + 50 u + 7 with u linear in the inputs, or its derivative along the directions given (each of shape (d,) or one row per point)."""
    w = np.array([2.1, -1.3]) / WIDTH
    u, k = (X - LOW) @ w, len(along)
    wave = [np.sin, np.cos, lambda t: -np.sin(t), lambda t: -np.cos(t)][k](u)
    return 1000 * wave * np.prod([v @ w * np.ones(len(X)) for v in along] or [np.ones(len(X))], axis=0) + (50 * u + 7 if k == 0 else 50 * (along[0] @ w) if k == 1 else 0)


def points(n, seed):
    return LOW + WIDTH * np.random.default_rng(seed).uniform(size=(n, 2))


def todays(name, X, rays, spec, **options):
    """Today's model of values and the derivatives in ``spec``, and its observations as GP's Data."""
    from jetgp.full_ddegp.ddegp import ddegp
    from jetgp.full_degp.degp import degp
    from jetgp.full_gddegp.gddegp import gddegp
    n, flat = len(X), [e for level in spec for e in level]
    lines = [Data(f(X))]
    for e in flat:
        along = [rays[t - 1] for t, times in e for _ in range(times)]
        lines.append(Data(f(X, *along), along=along))
    common = dict(derivative_locations=[list(range(n))] * len(flat), **options)
    Y, order = [line.y[:, None] for line in lines], len(spec)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if name == "degp":
            return degp(X, Y, order, 2, spec, **common), lines
        if name == "ddegp":
            return ddegp(X, Y, order, spec, np.array(rays).T, **common), lines
        return gddegp(X, Y, order, [r.T for r in rays], spec, **common), lines


FIRST = [[[[1, 1]], [[2, 1]]]]
SECOND = FIRST + [[[[1, 2]], [[1, 1], [2, 1]], [[2, 2]]]]


def rays_of(name, n, seed):
    rng = np.random.default_rng(seed)
    return [E1, E2] if name == "degp" else list(rng.standard_normal((2, 2)) * WIDTH) if name == "ddegp" else list(rng.standard_normal((2, n, 2)) * WIDTH)


@pytest.mark.parametrize("kernel", ["SE", "Matern"])
@pytest.mark.parametrize("name", ["degp", "ddegp", "gddegp"])
def test_predicts_as_todays_models(name, kernel):
    """At the same hyperparameters, second order: values and slopes with their variances, in the units of the data."""
    n, m, x = 12, 9, np.array([-0.2, 0.1, 0.3, -3.5])
    X, Z, rays, there = points(n, 0), points(m, 1), rays_of(name, n, 2), rays_of(name, m, 3 if name == "gddegp" else 2)
    model, lines = todays(name, X, rays, SECOND, kernel=kernel, **(dict(smoothness_parameter=2) if kernel == "Matern" else {}))
    new = GP(X, lines, kernel=kernel)
    new.hyperparameters = x
    more = dict(rays_predict=[r.T for r in there]) if name == "gddegp" else {}
    mean, variance = model.predict(Z, x, calc_cov=True, return_deriv=True, derivs_to_predict=[[[1, 1]], [[2, 1]]], **more)
    prior = [new.signal ** 2] + [new.signal ** 2 * np.sum((np.broadcast_to(v, (m, 2)) / new.length_scales) ** 2, axis=1) for v in there]
    for k, along in enumerate([[], [there[0]], [there[1]]]):
        got = new.predict(Z, along=along, variance=True)
        assert np.allclose(got.mean, np.ravel(mean[k]), rtol=0, atol=1e-8 * np.abs(mean[k]).max())
        assert (np.abs(got.variance - np.ravel(variance[k])) < 1e-8 * prior[k]).all()


@pytest.mark.parametrize("name,kernel", [("degp", "SE"), ("degp", "Matern"), ("gddegp", "SE")])
def test_covariances_as_todays_models(name, kernel):
    """Between the values, and between the slopes, at every two new points: today's return_full_cov=True, which has the values first and then each derivative."""
    n, m, x = 12, 7, np.array([-0.2, 0.1, 0.3, -3.5])
    X, Z, there = points(n, 0), points(m, 1), rays_of(name, m, 3)
    model, lines = todays(name, X, rays_of(name, n, 2), FIRST, kernel=kernel, **(dict(smoothness_parameter=2) if kernel == "Matern" else {}))
    new = GP(X, lines, kernel=kernel, smoothness=2 if kernel == "Matern" else None)
    new.hyperparameters = x
    more = dict(rays_predict=[r.T for r in there]) if name == "gddegp" else {}
    _, _, whole = model.predict(Z, x, calc_cov=True, return_deriv=True, return_full_cov=True, derivs_to_predict=[[[1, 1]], [[2, 1]]], **more)
    for k, along in enumerate([[], [there[0]], [there[1]]]):
        got, alone = new.predict(Z, along=along, covariance=True), new.predict(Z, along=along, variance=True)
        sd = new.signal * (np.ones(m) if k == 0 else np.linalg.norm(np.broadcast_to(there[k - 1], (m, 2)) / new.length_scales, axis=1))
        assert (np.abs(got.covariance - whole[k * m:(k + 1) * m, k * m:(k + 1) * m]) < 1e-8 * np.outer(sd, sd)).all()
        assert np.array_equal(got.mean, alone.mean) and (np.abs(got.variance - alone.variance) < 1e-12 * sd ** 2).all() and np.array_equal(np.diag(got.covariance), got.variance)
    assert alone.covariance is None and "covariance=array" in repr(got) and "covariance" not in repr(alone) and new.predict(Z[:0], covariance=True).covariance.shape == (0, 0)


@pytest.mark.parametrize("name,kernel", [("degp", "SE"), ("ddegp", "SE"), ("gddegp", "SE"), ("degp", "Matern")])
def test_trains_as_todays_models(name, kernel):
    """The same search on the same data ends at an equally likely place."""
    X = points(12, 4)
    model, lines = todays(name, X, rays_of(name, 12, 5), FIRST, kernel=kernel)
    old = model.optimize_hyperparameters()
    new = GP(X, lines, kernel=kernel).fit().hyperparameters
    assert abs(model.optimizer.nll_wrapper(new) - model.optimizer.nll_wrapper(old)) < 0.01


@pytest.mark.parametrize("kernel", ["SE", "Matern"])
@pytest.mark.parametrize("isotropic", [False, True])
def test_searches_where_todays_models_do(isotropic, kernel, monkeypatch):
    """The bounds, except for the noise, which may be larger here, and the noise that every descent starts from."""
    X = points(12, 24)
    model, lines = todays("degp", X, [E1, E2], FIRST, kernel=kernel, kernel_type="isotropic" if isotropic else "anisotropic")
    seen, search = {}, module.lbfgs

    def spy(function, lower, upper, **options):
        seen.update(options, bounds=np.c_[lower, upper])
        return search(function, lower, upper, **options)
    monkeypatch.setattr(module, "lbfgs", spy)
    GP(X, lines, kernel=kernel, isotropic=isotropic).fit(n_restart_optimizer=1)
    assert np.array_equal(seen["bounds"][:-1], np.array(model.bounds)[:-1]) and list(seen["bounds"][-1]) == [-16, 0] and list(model.bounds[-1]) == [-16, -3] and seen["start_noise"] == module.START_NOISE == -3.5


@pytest.mark.parametrize("name", ["degp", "gddegp"])
def test_known_noise_as_todays_models(name):
    X, Z, x, rng = points(10, 6), points(5, 7), np.array([-0.2, 0.0, 0.2, -8.0]), np.random.default_rng(8)
    rays = rays_of(name, 10, 9)
    noise = [rng.uniform(1, 30, 10)] + [rng.uniform(0.01, 0.2, 10) * np.abs(f(X, r)).max() for r in rays]
    model, lines = todays(name, X, rays, FIRST, sigma_data=np.concatenate(noise))
    new = GP(X, [line._replace(noise=s) for line, s in zip(lines, noise)])
    new.hyperparameters = x
    mean, variance = model.predict(Z, x, calc_cov=True)
    got = new.predict(Z, variance=True)
    assert np.allclose(got.mean, np.ravel(mean), rtol=1e-8) and np.allclose(got.variance, np.ravel(variance), rtol=1e-7)
    one = GP(X, [lines[0]._replace(noise=5.0)])
    each = GP(X, [lines[0]._replace(noise=np.full(10, 5.0))])
    one.hyperparameters = each.hyperparameters = x
    assert np.array_equal(one.predict(Z).mean, each.predict(Z).mean)


@pytest.fixture
def model():
    """Values everywhere; a slope along one ray per point at four points; a mixed second derivative at three."""
    X, rays, at, some = points(20, 10), np.random.default_rng(11).standard_normal((4, 2)) * WIDTH, [1, 5, 6, 19], [0, 2, 5]
    return GP(X, [Data(f(X)), Data(f(X[at], rays), along=[rays], at=at), Data(f(X[some], E1, E2), along=[E1, E2], at=some)]).fit()


def test_learns_the_function(model):
    Z = points(200, 12)
    mean, variance = model.predict(Z, variance=True)
    assert np.sqrt(np.mean((mean - f(Z)) ** 2)) < 1e-3 * f(Z).std()
    assert mean.shape == variance.shape == (200,) and (variance >= 0).all()
    assert model.predict(Z).variance is None
    for along in ([E1], [E2], [E1, E2]):
        assert np.abs(model.predict(Z, along=along).mean - f(Z, *along)).max() < 0.05 * np.abs(f(Z, *along)).max()


def test_finds_the_noise_nobody_told_it_about():
    """2% noise on values and slopes: nearly as good as a GP that was told (the older models' limit of 0.1% made it several times worse)."""
    X, Z, rng = points(40, 60), points(300, 61), np.random.default_rng(62)
    clean = [f(X), f(X, E1), f(X, E2)]
    size = [0.02 * y.std() for y in clean]
    y = [v + s * rng.standard_normal(40) for v, s in zip(clean, size)]
    error = lambda m: np.sqrt(np.mean((m.fit().predict(Z).mean - f(Z)) ** 2))
    model = GP(X, [Data(y[0]), Data(y[1], along=[E1]), Data(y[2], along=[E2])])
    told = GP(X, [Data(y[0], noise=size[0]), Data(y[1], along=[E1], noise=size[1]), Data(y[2], along=[E2], noise=size[2])])
    assert error(model) < 2 * error(told) and 0.3 < model.fitted_noise / size[0] < 3
    assert GP(X, [Data(clean[0]), Data(clean[1], along=[E1])]).fit().fitted_noise < 1e-3 * clean[0].std()


def test_data_said_to_be_exact(monkeypatch):
    """noise=0 on all the data keeps the older models' limit for the noise; saying nothing is not the same, nor is saying it of some only."""
    X = np.linspace(0, 4, 4)[:, None]                       # so few that training takes the function for noise
    y, g = np.sin(3 * X[:, 0]) + X[:, 0] / 2, 3 * np.cos(3 * X) + 0.5
    most = lambda *data: GP(X, list(data))._bounds[-1, 1]
    assert most(Data(y, noise=0), *gradient(g, noise=0)) == most(Data(y, noise=[0, 0, 0, 0]), *gradient(g, noise=np.zeros((4, 1)))) == -3
    assert most(Data(y), *gradient(g)) == most(Data(y, noise=0), *gradient(g)) == most(Data(y), *gradient(g, noise=0)) == most(Data(y, noise=0), *gradient(g, noise=0.1)) == 0
    assert most(Data(y, noise="0")) == most(Data(y, noise=["0"] * 4)) == -3 and most(Data(y, noise="0.1")) == 0      # as read from a file
    assert GP(X, (Data(v, noise=0) for v in (y, y)))._bounds[-1, 1] == -3                                           # a generator can be read only once
    gap = np.where(np.arange(4)[:, None] == 1, np.nan, g)
    assert most(Data(y, noise=0), *gradient(gap, noise=0)) == -3 and most(Data(y, noise=0), *gradient(gap)) == 0
    assert most(Data(y, noise=0), *hessian(g[:, :, None], noise=0)) == -3 and most(Data(y, noise=0), *hessian(g[:, :, None])) == 0

    said, unsaid = GP(X, [Data(y, noise=0), *gradient(g, noise=0)]).fit(), GP(X, [Data(y), *gradient(g)]).fit()
    assert said.fitted_noise < 2e-3 * y.std() < 0.1 * y.std() < unsaid.fitted_noise
    assert "exact" in str(said) and "exact" not in str(unsaid)
    more = np.array([[5.0]]), np.sin([15.0]) + 2.5
    assert said.add(more[0], [Data(more[1], noise=0)])._bounds[-1, 1] == -3 and said._bounds[-1, 1] == -3
    assert said.add(more[0], [Data(more[1])])._bounds[-1, 1] == 0 and unsaid.add(more[0], [Data(more[1], noise=0)])._bounds[-1, 1] == 0
    monkeypatch.setattr(module, "NOISE", (-16, -3))         # the older models' limit for everybody
    assert np.array_equal(GP(X, [Data(y), *gradient(g)]).fit().hyperparameters, said.hyperparameters)


def test_slopes_belong_to_the_direction_as_given(model):
    Z, v = points(6, 13), np.array([3.0, -200.0])
    one, twice = model.predict(Z, along=[v], variance=True), model.predict(Z, along=[2 * v], variance=True)
    assert np.allclose(twice.mean, 2 * one.mean, rtol=1e-12) and np.allclose(twice.variance, 4 * one.variance, rtol=1e-12)
    each = model.predict(Z, along=[np.tile(v, (6, 1))], variance=True)
    assert np.allclose(each.mean, one.mean, rtol=1e-12) and np.allclose(each.variance, one.variance, rtol=1e-12)
    h = 1e-4 * v
    assert np.allclose((model.predict(Z + h).mean - model.predict(Z - h).mean) / 2e-4, one.mean, rtol=1e-5, atol=1e-5 * np.abs(one.mean).max())


@pytest.mark.parametrize("isotropic", [False, True])
def test_other_units_change_nothing(isotropic):
    """Inputs in other units, and the output too: the same predictions and the same settings, in the new units."""
    X, Z, a, b = points(15, 14), points(8, 15), np.array([1e-3, 40.0]), 1e4
    one = GP(X, [Data(f(X)), Data(f(X, E1), along=[E1])], isotropic=isotropic).fit()
    other = GP(X * a + 5, [Data(b * f(X) - 3), Data(b * f(X, E1) / a[0], along=[E1])], isotropic=isotropic)
    other.hyperparameters = one.hyperparameters
    p, q = one.predict(Z, variance=True), other.predict(Z * a + 5, variance=True)
    assert np.allclose(q.mean, b * p.mean - 3, rtol=0, atol=1e-7 * b * np.abs(p.mean).max())
    assert np.allclose(q.variance, b ** 2 * p.variance, rtol=0, atol=1e-8 * (b * one.signal) ** 2)
    assert np.allclose(other.length_scales, one.length_scales * a) and np.isclose(other.signal, b * one.signal) and np.isclose(other.fitted_noise, b * one.fitted_noise)
    assert one.length_scales.shape == (2,) and one.hyperparameters.shape == ((3,) if isotropic else (4,))


def test_a_variance_below_zero_is_returned_as_zero(model, monkeypatch):
    from jetgp.core import posterior
    raw = posterior.Posterior.predict

    def lowered(self, observations, variance=False, covariance=False):
        p = raw(self, observations, variance, covariance)
        return p._replace(variance=p.variance - p.variance.max() / 2)
    monkeypatch.setattr(posterior.Posterior, "predict", lowered)
    variance = model.predict(points(30, 16), variance=True).variance
    assert variance.min() == 0 and variance.max() > 0


def test_settings(model):
    x = model.hyperparameters
    x[0] = 9.0                                                          # a copy: the model's own are untouched
    assert model.hyperparameters[0] != 9.0
    Z = points(4, 17)
    before = model.predict(Z).mean
    x = model.hyperparameters + 0.1
    model.hyperparameters = x
    assert np.array_equal(model.hyperparameters, x) and not np.array_equal(model.predict(Z).mean, before)
    for wrong in (x[:-1], np.r_[x[:-1], np.nan], x[None]):
        with pytest.raises(ValueError, match="expected 4 finite numbers"):
            model.hyperparameters = wrong
    assert np.array_equal(model.hyperparameters, x)


def test_settings_changed_while_another_thread_predicts(model, monkeypatch):
    """The factorization of the old settings must not outlive them (Safety_Wren)."""
    Z, old, new = points(4, 25), model.hyperparameters, model.hyperparameters + 0.1
    right = {}
    for x in (old, new):
        model.hyperparameters = x
        right[x[0]] = model.predict(Z).mean
    model.hyperparameters = old
    build = module.Posterior

    def meanwhile(*args, **kwargs):
        monkeypatch.setattr(module, "Posterior", build)
        built = build(*args, **kwargs)
        model.hyperparameters = new                                     # as another thread would, before this one has stored what it built
        return built
    monkeypatch.setattr(module, "Posterior", meanwhile)
    assert np.array_equal(model.predict(Z).mean, right[old[0]])         # one or the other, never a mixture
    assert np.array_equal(model.predict(Z).mean, right[new[0]])


def test_training_gives_its_memory_back(monkeypatch):
    """At once, also after an error in the middle: SciPy keeps the functions it minimized, and the matrix with them, until the garbage collector runs (Safety_Wren)."""
    X, seen, limit = points(12, 26), [], [None]
    evaluate = module.Likelihood.evaluate

    def watched(self, x, gradient=True):
        if not seen or seen[-1]() is not self._core:
            seen.append(weakref.ref(self._core))
        if limit[0] is not None:
            limit[0] -= 1
            if limit[0] < 0:
                raise KeyboardInterrupt
        return evaluate(self, x, gradient)
    monkeypatch.setattr(module.Likelihood, "evaluate", watched)
    model = GP(X, [Data(f(X)), Data(f(X, E1), along=[E1])])
    gc.collect()
    gc.disable()
    try:
        model.fit(n_restart_optimizer=2)
        x, limit[0] = model.hyperparameters, 5
        with pytest.raises(KeyboardInterrupt) as error:
            model.fit()
        assert len(seen) == 2 and [core() for core in seen] == [None, None], error       # the traceback is still held here
    finally:
        gc.enable()
    assert np.array_equal(model.hyperparameters, x) and np.isfinite(model.predict(X).mean).all()


def test_threads_that_predict_first_share_one_factorization(model, monkeypatch):
    model.hyperparameters = model.hyperparameters
    build, built, Z = module.Posterior, [], points(5, 27)

    def counted(*args, **kwargs):
        built.append(1)
        return build(*args, **kwargs)
    monkeypatch.setattr(module, "Posterior", counted)
    start, means = threading.Barrier(4), [None] * 4

    def work(k):
        start.wait()
        means[k] = model.predict(Z).mean
    threads = [threading.Thread(target=work, args=(k,)) for k in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(built) == 1 and all(np.array_equal(m, means[0]) for m in means)


def test_the_data_are_copied():
    X = points(8, 18)
    y, rays = f(X), np.tile(E1, (8, 1))
    model = GP(X, [Data(y), Data(f(X, E1), along=[rays])])
    model.hyperparameters = [0.0, 0.0, 0.0, -6.0]
    Z = points(4, 19)
    before = model.predict(Z).mean
    X *= 2
    y += 1
    rays *= 3
    model.hyperparameters = model.hyperparameters                       # factorizes again
    assert np.array_equal(model.predict(Z).mean, before)


def test_options_of_the_training():
    X = points(10, 20)
    model = GP(X, [Data(f(X))])
    assert model.fit(n_restart_optimizer=2, seed=1) is model
    two = model.hyperparameters
    assert np.array_equal(model.fit(n_restart_optimizer=2, seed=1).hyperparameters, two)
    model.fit(rough_iterations=20)
    assert np.isfinite(model.predict(X).mean).all()
    with pytest.warns(UserWarning, match="does not know the option"):
        model.fit(n_restart_optimizer=1, nonsense=1)


def test_a_training_that_fails_says_so(monkeypatch):
    X = points(10, 21)
    model = GP(X, [Data(f(X))])
    monkeypatch.setattr(module.Likelihood, "evaluate", lambda self, x, gradient=True: Evaluation(PENALTY, np.zeros(4), True))
    with pytest.raises(np.linalg.LinAlgError, match="training failed"):
        model.fit()
    with pytest.raises(RuntimeError, match="not trained yet"):
        model.predict(X)


def test_printed(model):
    X = np.c_[points(15, 22), np.linspace(0, 700, 15)]                 # the third input does nothing
    plain = GP(X, [Data(f(X[:, :2]), noise=0.2)] + [Data(f(X[:, :2], e), along=[np.r_[e, 0]]) for e in (E1, E2)] + [Data(np.zeros(4), along=[[0, 0, 1]], at=range(4), noise=[0.1, 0.2, 0.3, 0.4])],
               kernel="Matern", smoothness=2)
    head = "GP, Matern 5/2 kernel: 3 inputs, 15 points, 49 observations\n\n  values   15 at 15 points   known noise 0.2\n  slopes   34 at 15 points   known noise 0 to 0.4\n"
    assert repr(plain) == head + "\n  not trained yet: call fit()"
    plain.hyperparameters = [0.0, 0.3, -2.0, 0.5, 0.0]
    assert repr(plain).startswith(head)
    lines = repr(plain)[len(head):].splitlines()
    assert lines[1].split() == ["input", "length", "scale", "range", "of", "the", "data"]
    assert [line.split()[0] for line in lines[2:5]] == ["1", "2", "3"] and lines[4].split()[2] == "700"
    assert ["limit" in line for line in lines[2:]] == [False, False, True, False, False, True]
    assert float(lines[6].split()[1]) == pytest.approx(plain.signal, rel=0.05) and float(lines[7].split()[2]) == pytest.approx(plain.fitted_noise, rel=0.05)
    assert "SE kernel: 2 inputs, 20 points, 27 observations\n\n  values               20 at 20 points\n  slopes                4 at  4 points\n  second derivatives    3 at  3 points\n".replace("at  ", "at ") in str(model)
    five = GP(X[:5, :2], [Data(f(X[:5, :2])), Data(np.ones(5), along=list(np.random.default_rng(0).standard_normal((5, 2))))])
    assert "fifth derivatives   5 at 5 points" in repr(five)            # one ray per point was meant: along=[rays]


def test_a_prediction_is_not_an_array(model):
    """truth - (mean, variance) would mix the two without a word (docs_wren)."""
    Z = points(7, 46)
    p, truth = model.predict(Z, variance=True), f(Z)
    mean, variance = p
    assert mean is p.mean and variance is p.variance and np.array_equal(p.sd, np.sqrt(variance)) and "variance=array" in repr(p)
    for wrong in (lambda: p - truth, lambda: truth - p, lambda: np.asarray(p), lambda: np.sqrt(p), lambda: np.allclose(p, truth)):
        with pytest.raises(TypeError, match="use .mean, .variance or .sd"):
            wrong()
    assert model.predict(Z).variance is None
    with pytest.raises(AttributeError, match="variance=True"):
        model.predict(Z).sd


def test_refuses_what_does_not_fit():
    X = points(6, 23)
    y, g = f(X), f(X, E1)
    for X_, error in ((X[:, 0], "X needs shape"), (np.where(X == X[0, 0], np.nan, X), "finite"), (np.c_[X, np.ones(6)], "input 3 has the same value"), (X[:0], "a GP needs points")):
        with pytest.raises(ValueError, match=error):
            GP(X_, [Data(y)])
    for lines, kind, error in (
            (Data(y), TypeError, "list of Data"), ([y], TypeError, "list of Data"), ([], ValueError, "no Data has anything at point 0 and 5 more"), ([Data(g, along=[E1])], ValueError, "needs values"),
            ([Data(y[1:], at=range(1, 6))], ValueError, "no Data has anything at point 0: leave out"),
            ([Data(np.ones(6))], ValueError, "not all the same"), ([Data(y[:5])], ValueError, "5 numbers for 6 points"), ([Data(y), Data(g, along=[E1], at=[0, 1])], ValueError, "6 numbers for 2 points"),
            ([Data(np.r_[y[:5], np.nan])], ValueError, "Data 1: the numbers must be finite"), ([Data(y), Data(g, along=E1)], TypeError, "Data 2: along must be a list"),
            ([Data(y), Data(g, along=np.eye(2))], TypeError, "along must be a list"), ([Data(y), Data(g, along=[1.0, 0.0])], ValueError, r"Data 2: .* write along=\[\[1, 0\]\], not along=\[1, 0\]"),
            ([Data(y), Data(np.c_[g, g], along=[E1])], ValueError, r"Data 2 has 12 numbers for 6 points; for a whole gradient use \*gradient\(G\)"),
            ([Data(y), Data(g, along=[np.ones(3)])], ValueError, "a direction needs shape"), ([Data(y), Data(g, along=[np.zeros(2)])], ValueError, "not zero"),
            ([Data(y), Data(g, along=[[np.inf, 1]])], ValueError, "finite"), ([Data(y), Data(g, along=[E1], at=[0, 1, 2, 3, 4, 6])], ValueError, "Data 2: at names a point outside 0 to 5"),
            ([Data(y, at=[0, 1, 2, 3, 4, -1])], ValueError, "Data 1: at names a point outside"), ([Data(y, at=np.arange(6) + 0.5)], TypeError, "row numbers"),
            ([Data(y, at=np.ones(6, dtype=bool))], TypeError, "row numbers"), ([Data(y, noise=-1.0)], ValueError, "standard deviation"),
            ([Data(y, noise=np.ones(5))], ValueError, "standard deviation"), ([Data(y, noise=np.nan)], ValueError, "standard deviation"), ([Data(y, noise=np.inf)], ValueError, "Data 1: noise"),
            ([Data(np.ma.masked_less(y, y.mean()))], TypeError, "Data 1: masked arrays"),
            ([Data(y), Data(g, along=[E1] * 7)], ValueError, "Data 2: derivatives go up to order 6")):
        with pytest.raises(kind, match=error):
            GP(X, lines)
    line = GP(X[:, :1], [Data(y), Data(g, along=[[1.0]])])                # one input: the same form
    for short, right in (([2.0], r"\[\[2\]\]"), ([1.0, 1.0], r"\[\[1\], \[1\]\]")):
        with pytest.raises(ValueError, match="write along=" + right):
            line.add(X[:, :1], [Data(g, along=short)])
    for wrong, base in (([0], line), ([0], GP(X, [Data(y)])), ([1], GP(X, [Data(y)])), ([0, 0], GP(X, [Data(y)]))):         # the number of an input?
        with pytest.raises(ValueError, match=r"such as along=\[\[1(, 0)?\]\] for the first input"):
            base.add(base._X[:1], [Data([1.0], along=wrong)])
    with pytest.raises(ValueError, match="'SE' or 'Matern'"):
        GP(X, [Data(y)], kernel="RQ")
    for smoothness in (0, 1.5, 2.5, 21, -1):                            # 2.5 looks like nu
        with pytest.raises(ValueError, match=r"a whole number, at least the highest derivative order in the data \(1\)"):
            GP(X, [Data(y), Data(g, along=[E1])], kernel="Matern", smoothness=smoothness)
    model = GP(X, [Data(y, noise=np.full((6, 1), 0.1))])               # columns are as good as rows
    with pytest.raises(ValueError, match="at least one start"):
        model.fit(n_restart_optimizer=0)
    for use in (lambda: model.predict(X), lambda: model.hyperparameters, lambda: model.length_scales, lambda: model.signal, lambda: model.fitted_noise):
        with pytest.raises(RuntimeError, match="call fit"):
            use()
    model.hyperparameters = [0.0, 0.0, 0.0, -6.0]
    for Z in (X[:, :1], X[0], np.full((2, 2), np.nan)):
        with pytest.raises(ValueError):
            model.predict(Z)
    with pytest.raises(TypeError, match="along must be a list"):
        model.predict(X, along=E1)
    assert model.predict(X[:0], along=[E1], variance=True).mean.shape == (0,)


def test_needs_no_otilib(tmp_path):
    """The new core works without pyoti, and importing jetgp.core does not need the compiled part."""
    import sys
    from jetgp.kernel_funcs.kernel_funcs import _spawn       # subprocess fails once another test has loaded pyoti
    log = tmp_path / "log"
    _spawn([sys.executable, "-W", "ignore", "-c", f"""
import sys
import jetgp.core
assert 'jetgp.core._core' not in sys.modules
import numpy as np
from jetgp.core import GP, Data, _core
assert _core.__file__ == {_core.__file__!r}
X = np.random.default_rng(0).uniform(size=(9, 2))
model = GP(X, [Data(np.sin(X.sum(axis=1)))]).fit(n_restart_optimizer=2)
model.predict(X, variance=True)
assert not any(name.split('.')[0] == 'pyoti' for name in sys.modules), 'pyoti was loaded'
print('fine')
"""], str(log))
    assert log.read_text().strip().endswith("fine")


def test_added_points_as_todays_models():
    """DEGP's Posterior.add: values and slopes at new points, the old settings in the old normalization."""
    from jetgp.active_learning import Observations, Posterior
    X, N, Z, x = points(12, 30), points(3, 31) + WIDTH, points(6, 32), np.array([-0.2, 0.1, 0.3, -3.5])       # new points outside the old range
    model, lines = todays("degp", X, [E1, E2], FIRST)
    z = Observations.value(N) + Observations.partial(N, ((1, 1),)) + Observations.partial(N, ((2, 1),))
    old = Posterior(model, x).add(z, np.concatenate([f(N), f(N, E1), f(N, E2)]))
    new = GP(X, lines)
    new.hyperparameters = x
    new = new.add(N, [Data(f(N)), Data(f(N, E1), along=[E1]), Data(f(N, E2), along=[E2])])
    mean, variance = old.model.predict(Z, old.params, calc_cov=True)
    got = new.predict(Z, variance=True)
    assert np.allclose(got.mean, np.ravel(mean), rtol=0, atol=1e-8 * np.abs(mean).max())
    assert (np.abs(got.variance - np.ravel(variance)) < 1e-8 * new.signal ** 2).all()


def test_adding_keeps_the_settings_and_the_old_model(model):
    Z, N, v = points(9, 33), points(3, 34) + WIDTH, np.random.default_rng(35).standard_normal((3, 2)) * WIDTH
    before, shown = model.predict(Z, variance=True), repr(model)
    better = model.add(N, [Data(f(N)), Data(f(N, v), along=[v], noise=0.5), Data(f(N[1:], E2, E2), along=[E2, E2], at=[1, 2])])
    assert np.array_equal(better.hyperparameters, model.hyperparameters) and np.array_equal(better.length_scales, model.length_scales)
    assert (better.signal, better.fitted_noise) == (model.signal, model.fitted_noise)
    after = model.predict(Z, variance=True)
    assert np.array_equal(after.mean, before.mean) and np.array_equal(after.variance, before.variance) and repr(model) == shown
    assert "23 points, 35 observations" in repr(better) and repr(better).endswith("3 points added since these settings were chosen")
    assert np.abs(better.predict(N).mean - f(N)).max() < 1e-3 * np.abs(f(N)).max()
    assert (better.predict(Z, variance=True).variance <= before.variance + 1e-9 * model.signal ** 2).all()
    same = better.predict(Z).mean
    better.hyperparameters = better.hyperparameters                     # by hand: they still mean the same
    assert np.array_equal(better.predict(Z).mean, same) and np.array_equal(better.length_scales, model.length_scales)
    kept, was = copy(better), better.predict(Z).mean                    # the way back after a training that changed the units
    assert "added since" not in repr(better.fit())
    assert not np.array_equal(better.predict(Z).mean, was) and np.array_equal(kept.predict(Z).mean, was)


def test_adding_and_training_is_building_from_all_the_data():
    """To the last bit, whatever was trained in between."""
    X, N, M, v = points(9, 36), points(3, 37) + WIDTH, points(2, 38), np.array([3.0, 100.0])
    one = GP(X, [Data(f(X)), Data(f(X[:4], E1), along=[E1], at=range(4))], kernel="Matern", smoothness=2).fit(n_restart_optimizer=2)
    one = one.add(N, [Data(f(N))]).fit(n_restart_optimizer=1).add(M, [Data(f(M, v), along=[v], noise=0.1)]).fit(n_restart_optimizer=2)
    whole = GP(np.concatenate([X, N, M]), [Data(f(X), at=range(9)), Data(f(X[:4], E1), along=[E1], at=range(4)), Data(f(N), at=[9, 10, 11]), Data(f(M, v), along=[v], at=[12, 13], noise=0.1)],
               kernel="Matern", smoothness=2).fit(n_restart_optimizer=2)
    Z = points(5, 39)
    a, b = one._settings.data, whole._settings.data
    assert np.array_equal(a.x_mean, b.x_mean) and np.array_equal(a.x_spread, b.x_spread) and (a.y_mean, a.y_spread) == (b.y_mean, b.y_spread) and np.array_equal(a.y, b.y)
    if _core.backend() == "Cuda":                                      # the last digits of the gradient differ from run to run there, and so does the end of a training
        assert np.allclose(one.predict(Z).mean, whole.predict(Z).mean, rtol=0, atol=1e-3 * f(X).std())
    else:
        assert repr(one) == repr(whole) and np.array_equal(one.hyperparameters, whole.hyperparameters) and np.array_equal(one.predict(Z).mean, whole.predict(Z).mean)


def test_a_point_given_again_does_not_count_twice():
    """A slope added at a point the GP has: as if it had been there from the start (Performance_wren)."""
    X = points(8, 44)
    added = GP(X, [Data(f(X))], isotropic=True).add(X[2:3], [Data(f(X[2:3], E1), along=[E1])])
    whole = GP(X, [Data(f(X)), Data(f(X[2:3], E1), along=[E1], at=[2])], isotropic=True)
    assert np.array_equal(added._data.x_mean, whole._data.x_mean) and np.array_equal(added._data.x_spread, whole._data.x_spread) and np.array_equal(whole._data.x_mean, X.mean(axis=0))
    added.hyperparameters = whole.hyperparameters = [-0.1, 0.3, -4.0]
    Z = points(6, 45)
    assert np.allclose(added.predict(Z).mean, whole.predict(Z).mean, rtol=1e-9)


@pytest.mark.parametrize("isotropic", [False, True])
def test_starting_from_the_present_settings(isotropic, monkeypatch):
    """x0 = hyperparameters means the same Gaussian process, although fit normalizes anew."""
    X, N = points(10, 40), points(4, 41) + 3 * WIDTH * (1 if isotropic else np.array([1, 0]))
    model = GP(X, [Data(f(X)), Data(f(X, E1), along=[E1])], isotropic=isotropic).fit().add(N, [Data(f(N))])
    seen, search = {}, module.lbfgs

    def spy(function, lower, upper, **options):
        seen.update(options)
        return search(function, lower, upper, **options)
    monkeypatch.setattr(module, "lbfgs", spy)
    scales, signal, noise = model.length_scales, model.signal, model.fitted_noise
    given = model.hyperparameters
    model.fit(x0=given, n_restart_optimizer=1)
    now, raised = model._settings.data, seen["x0"]
    assert raised[-1] >= module.START_NOISE                            # a smaller noise is raised: descents get stuck there (Performance_wren)
    model.hyperparameters = given                                       # in the new units now: x0 is taken as it is
    model.fit(x0=given, n_restart_optimizer=1, start_noise=None)
    assert np.array_equal(seen["x0"], given)
    model = GP(X, [Data(f(X)), Data(f(X, E1), along=[E1])], isotropic=isotropic)
    model.hyperparameters = given
    model = model.add(N, [Data(f(N))])
    model.fit(x0=given, n_restart_optimizer=1, start_noise=None)
    start = seen["x0"]
    assert np.array_equal(start[:-1], raised[:-1]) and start[-1] <= raised[-1]
    if not isotropic:                                                  # one length scale for inputs whose spreads changed differently can only be close
        assert np.allclose(now.x_spread / 10 ** start[:-2], scales, rtol=1e-12)
    assert np.isclose(now.y_spread * 10 ** start[-2], signal, rtol=1e-12) and np.isclose(now.y_spread * 10 ** start[-1], noise, rtol=1e-12)
    for wrong in ([0.0], np.full(len(start), np.nan)):
        with pytest.raises(ValueError, match="x0 needs"):
            model.fit(x0=wrong)


def test_adding_before_training_and_refusals(model):
    X, N = points(6, 42), points(2, 43)
    new = GP(X, [Data(f(X))]).add(N, [Data(f(N))])
    with pytest.raises(RuntimeError, match="call fit"):
        new.predict(X)
    again = new.add(X[:1], [Data(f(X[:1], E1), along=[E1])])             # a slope at a point it has already
    assert "9 points, 9 observations" in repr(again.fit()) and np.isclose(again.predict(X[:1], along=[E1]).mean[0], f(X[:1], E1)[0], rtol=1e-3)
    for wrong, lines, kind, error in ((N[:, :1], [Data(f(N))], ValueError, "X_new needs shape"), (N * np.nan, [Data(f(N))], ValueError, "X_new: the points must be finite"),
                                      (N, [Data(f(X))], ValueError, "Data 1 has 6 numbers for 2 points"), (N, [Data(f(N), at=[0, 2])], ValueError, "Data 1: at names a point outside 0 to 1"),
                                      (N, Data(f(N)), TypeError, "list of Data"), (N, [], ValueError, "no Data has anything at point 0 and 1 more")):
        with pytest.raises(kind, match=error):
            model.add(wrong, lines)
    rough = GP(X, [Data(f(X))], kernel="Matern")
    with pytest.raises(ValueError, match="build the GP with smoothness=2 or more"):
        rough.add(N, [Data(f(N, E1, E1), along=[E1, E1])])


def tables(X):
    """G[point, input], H[point, input, input] and the pure third derivatives of f."""
    axes = [E1, E2]
    third = np.stack([-1000 * np.cos((X - LOW) @ (np.array([2.1, -1.3]) / WIDTH)) * (np.array([2.1, -1.3])[i] / WIDTH[i]) ** 3 for i in range(2)], axis=1)
    return np.stack([f(X, e) for e in axes], axis=1), np.stack([np.stack([f(X, a, b) for b in axes], axis=1) for a in axes], axis=1), third


def same_lines(one, other):
    noise = lambda line: np.broadcast_to(0.0 if line.noise is None else line.noise, np.shape(line.y))
    return len(one) == len(other) and all(np.allclose(a.y, b.y, rtol=1e-14) and np.array_equal(np.array(a.along), np.array(b.along)) and np.array_equal(a.at, b.at)
                                          and np.array_equal(noise(a), noise(b)) for a, b in zip(one, other))


def test_whole_tables():
    """They write the Data one would write by hand."""
    X = points(5, 50)
    G, H, T = tables(X)
    assert same_lines(gradient(G), [Data(G[:, 0], along=[E1]), Data(G[:, 1], along=[E2])])
    assert same_lines(hessian(H, noise=0.1), [Data(H[:, 0, 0], along=[E1, E1], noise=0.1), Data(H[:, 0, 1], along=[E1, E2], noise=0.1), Data(H[:, 1, 1], along=[E2, E2], noise=0.1)])
    assert same_lines(main_terms(T, 3, at=[0, 1, 2, 4, 3]), [Data(T[:, 0], along=[E1] * 3, at=[0, 1, 2, 4, 3]), Data(T[:, 1], along=[E2] * 3, at=[0, 1, 2, 4, 3])])
    assert same_lines(main_terms(G, 1), gradient(G))
    each = np.arange(10.0).reshape(5, 2), np.arange(20.0).reshape(5, 2, 2)
    assert [list(line.noise) for line in gradient(G, noise=each[0])] == [list(each[0][:, 0]), list(each[0][:, 1])]
    assert [list(line.noise) for line in gradient(G, noise=[0.1, 0.2])] == [[0.1] * 5, [0.2] * 5]                                     # one per input
    assert [list(line.noise) for line in hessian(H, noise=each[1])] == [list(each[1][:, 0, 0]), list(each[1][:, 0, 1]), list(each[1][:, 1, 1])]
    rough = H.copy()
    rough[:, 0, 1] *= 1.005                                             # as finite differences make them
    assert np.allclose(hessian(rough)[1].y, (rough[:, 0, 1] + rough[:, 1, 0]) / 2)


def test_tables_with_gaps():
    """nan means not measured: such an entry is left out, with its noise (Sammie, docs_wren)."""
    X = points(5, 57)
    G, H, _ = tables(X)
    noise = np.arange(1.0, 11).reshape(5, 2)
    G[1, 0] = G[3, 0] = G[4, 1] = np.nan
    left, right = gradient(G, noise=noise)
    assert np.array_equal(left.y, G[[0, 2, 4], 0]) and list(left.at) == [0, 2, 4] and list(left.noise) == [1, 5, 9]
    assert np.array_equal(right.y, G[:4, 1]) and list(right.at) == [0, 1, 2, 3] and list(right.noise) == [2, 4, 6, 8]
    assert list(gradient(G[1:], at=[7, 5, 3, 9])[0].at) == [5, 9]
    half = H.copy()
    half[2, 0, 1] = half[3, 1, 0] = np.nan                                 # the mirrored entry is there
    assert same_lines(hessian(half), hessian(H))
    half[2] = np.nan
    lines = hessian(half)
    assert [list(line.at) for line in lines] == [[0, 1, 3, 4]] * 3 and np.array_equal(lines[0].y, H[[0, 1, 3, 4], 0, 0])
    each = np.arange(1.0, 21).reshape(5, 2, 2)                             # the noise of the entry that was measured counts (Safety_Wren)
    lower, unknown = H.copy(), each.copy()
    lower[:, 0, 1] = unknown[:, 0, 1] = np.nan
    assert list(hessian(lower, noise=unknown)[1].noise) == list(each[:, 1, 0]) and list(hessian(H, noise=each)[1].noise) == list(each[:, 0, 1])
    for empty in (lambda: gradient(np.full((5, 2), np.nan)), lambda: hessian(np.full((5, 2, 2), np.nan))):
        with pytest.raises(ValueError, match="no number at all, only nan"):
            empty()
    with pytest.raises(TypeError, match="gradient: at must be a list"):
        gradient(G[:1], at=3)
    G[:, 0] = np.nan                                                       # nothing at all along the first input
    assert "slopes   4 at 4 points" in repr(GP(X, [Data(f(X)), *gradient(G)]))
    with pytest.raises(ValueError, match="no Data has anything at point 4"):
        GP(X, [Data(f(X)[:4], at=range(4)), *gradient(G)])


def test_symmetric_whatever_the_units():
    """A mix-up between two inputs shows, however large the numbers of a third; the noise of finite differences does not."""
    X, w = np.random.default_rng(55).uniform(size=(6, 3)), np.array([1.0, 2.0, 0.0])
    H = -np.sin(X @ w)[:, None, None] * np.outer(w, w)                       # the third input does nothing
    H[:, 2, 2] = 1.0
    H += 1e-6 * np.random.default_rng(56).standard_normal(H.shape)
    for units in (np.ones(3), np.array([1e-3, 1.0, 1e5])):
        scaled = H / np.outer(units, units)
        assert len(hessian(scaled)) == 6
        scaled[:, 0, 1] *= 1.5
        with pytest.raises(ValueError, match="not symmetric in inputs 1 and 2"):
            hessian(scaled)


def test_a_gp_of_whole_tables():
    X, Z = points(6, 51), points(100, 52)
    G, H, T = tables(X)
    model = GP(X, [Data(f(X)), *gradient(G), *hessian(H), *main_terms(T, 3)]).fit()
    assert "observations\n\n  values                6 at 6 points\n  slopes               12 at 6 points\n  second derivatives   18 at 6 points\n  third derivatives    12 at 6 points" in repr(model)
    assert np.sqrt(np.mean((model.predict(Z).mean - f(Z)) ** 2)) < 0.01 * f(Z).std()
    N = points(2, 53)
    more = model.add(N, [*gradient(tables(N)[0], at=[1, 0])])
    assert "slopes               16 at 8 points" in repr(more)


def test_tables_of_the_wrong_kind():
    X = points(5, 54)
    G, H, _ = tables(X)
    crossed = np.stack([H[:, :, 0], G], axis=1)
    for wrong, kind, error in ((lambda: gradient(G[:, 0]), ValueError, "gradient needs a table with one row per point"), (lambda: gradient(H), ValueError, "gradient needs a table"),
                               (lambda: hessian(G), ValueError, "hessian needs shape"), (lambda: hessian(crossed), ValueError, "not symmetric"),
                               (lambda: main_terms(G, 0), ValueError, "from 1 to 6"), (lambda: main_terms(G, 2.5), ValueError, "from 1 to 6"), (lambda: main_terms(G, 7), ValueError, "from 1 to 6"),
                               (lambda: gradient(G, noise=np.ones(5)), ValueError, r"one number, 2 numbers, one per input, or a table of shape \(5, 2\)"), (lambda: hessian(H, noise=np.ones((5, 2))), ValueError, "one number or a table"),
                               (lambda: GP(X, [Data(f(X)), gradient(G)]), TypeError, "put a star before them"), (lambda: GP(X, [Data(f(X)), *gradient(G.T)]), ValueError, "Data 2 has 2 numbers for 5 points; a table needs one row per point"),
                               (lambda: gradient(G, at=[0, 1, 2]), ValueError, "gradient: the table has 5 rows for 3 points in at"), (lambda: hessian(H, at=[0, 1]), ValueError, "hessian: the table has 5 rows"),
                               (lambda: GP(X, Data(f(X)), *gradient(G)), TypeError, "in square brackets"), (lambda: GP(X, [Data(np.r_[f(X)[:4], np.nan])]), ValueError, "leave missing ones out"),
                               (lambda: gradient(np.where(G > 0, G, np.inf)), ValueError, "gradient: the table has infinite entries"), (lambda: hessian(np.full((5, 2, 2), np.inf)), ValueError, "hessian: the table has infinite"),
                               (lambda: gradient(np.ma.masked_less(G, 0)), TypeError, "masked arrays")):
        with pytest.raises(kind, match=error):
            wrong()


def test_many_inputs():
    """With 50 inputs, points drawn at random are far apart in some of them for most length scales, and training must still find the six that matter."""
    w = np.zeros(50)
    w[[3, 11, 19, 27, 35, 43]] = [3, 2.5, 2, 1.5, 1, 1]
    rng = np.random.default_rng(0)
    X, T = rng.random((200, 50)), rng.random((500, 50))
    g = lambda X: np.sin((X - 0.5) @ w)
    model = GP(X, [Data(g(X), noise=0)]).fit(n_restart_optimizer=2)
    assert np.sqrt(np.mean((model.predict(T).mean - g(T)) ** 2)) < 0.3 * g(T).std()
    assert set(np.argsort(model.length_scales)[:6]) == {3, 11, 19, 27, 35, 43}
    for options in (dict(isotropic=True), dict(kernel="Matern")):               # the first start fits every kernel's settings, also alone, and a noise of the user's
        assert np.isfinite(GP(X[:20, :3], [Data(g(X[:20]))], **options).fit(n_restart_optimizer=1, start_noise=None).hyperparameters).all()
