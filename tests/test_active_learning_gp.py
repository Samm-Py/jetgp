"""Active learning on a GP of the new core: the same scores as on today's models with the same data and hyperparameters, and adding what was measured. Needs the
compiled part (python -m jetgp.core.build); skipped without it."""
import sys
import warnings

import numpy as np
import pytest
from threadpoolctl import threadpool_info

pytest.importorskip("jetgp.core._core", reason="jetgp.core is not built: python -m jetgp.core.build", exc_type=ImportError)
from jetgp.active_learning import Action, Observations, Posterior  # noqa: E402
from jetgp.active_learning.gp_adapter import GPAdapter  # noqa: E402
from jetgp.core import GP, Data  # noqa: E402

LOW, WIDTH = np.array([-5.0, 100.0]), np.array([15.0, 800.0])
AXES, W = np.eye(2), np.array([2.1, -1.3]) / WIDTH
BOX = np.c_[LOW, LOW + WIDTH]
X_REF = LOW + WIDTH * np.random.default_rng(100).uniform(size=(40, 2))
SETTINGS = np.array([-0.2, 0.1, 0.3, -3.5])


def f(X, *along):
    u, k = (X - LOW) @ W, len(along)
    return 100 * [np.sin, np.cos, lambda t: -np.sin(t)][k](u) * np.prod([v @ W * np.ones(len(X)) for v in along] or [np.ones(len(X))], axis=0)


def points(n, seed):
    return LOW + WIDTH * np.random.default_rng(seed).uniform(size=(n, 2))


def measure(obs):
    """What a simulation returns for a bundle whose observations have known directions."""
    return np.array([f(x[None], *[v for v, times in factors for _ in range(times)])[0] for x, factors in zip(obs.points, obs.factors)])


@pytest.fixture(params=[("degp", "SE"), ("degp", "Matern"), ("gddegp", "SE")], ids="-".join)
def pair(request):
    """Posteriors of one of today's models and of a GP with the same data and hyperparameters: values, and slopes at five of ten points."""
    from jetgp.full_degp.degp import degp
    from jetgp.full_gddegp.gddegp import gddegp
    name, kernel = request.param
    X, some = points(10, 0), [0, 2, 3, 7, 9]
    rays = [np.tile(e, (5, 1)) for e in AXES] if name == "degp" else list(np.random.default_rng(1).standard_normal((2, 5, 2)) * WIDTH)
    y, noise = [f(X)] + [f(X[some], r) for r in rays], np.r_[np.full(10, 2.0), np.full(10, 0.01)]
    options = dict(derivative_locations=[some, some], kernel=kernel, sigma_data=noise, **(dict(smoothness_parameter=3) if kernel == "Matern" else {}))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if name == "degp":
            old = degp(X, [v[:, None] for v in y], 1, 2, [[[[1, 1]], [[2, 1]]]], **options)
        else:
            old = gddegp(X, [v[:, None] for v in y], 1, [r.T for r in rays], [[[[1, 1]], [[2, 1]]]], **options)
    new = GP(X, [Data(y[0], noise=2.0)] + [Data(v, along=[r], at=some, noise=0.01) for v, r in zip(y[1:], rays)], kernel=kernel, smoothness=3 if kernel == "Matern" else None)
    new.hyperparameters = SETTINGS
    return Posterior(old, SETTINGS), Posterior(new)


def everything(n=3):
    """Values, slopes and second derivatives, partial and along rays, with and without known noise."""
    X, V = points(n, 2), np.random.default_rng(3).standard_normal((n, 2)) * WIDTH
    return (Observations.value(X, noise=0.5) + Observations.gradient(X) + Observations.hessian(X) + Observations.directional(X, V, noise=0.2)
            + Observations.directional(X, V, order=2))


def close(a, b, digits=8):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and np.abs(a - b).max() < 10.0 ** -digits * np.abs(a).max()


def test_covariances(pair):
    old, new = pair
    z = everything()
    scale = np.sqrt(np.diag(old.prior_cov(z)))
    for a, b in ((old.prior_cov(z), new.prior_cov(z)), (old.cov(z), new.cov(z)), (old.condition(z[:4]).cov(z), new.condition(z[:4]).cov(z))):
        assert np.abs((a - b) / np.outer(scale, scale)).max() < 1e-8
    assert np.abs((old.var(z) - new.var(z)) / scale ** 2).max() < 1e-8
    assert np.allclose(old.noise(z), new.noise(z), rtol=1e-10)
    assert np.allclose(old.mse(z), new.mse(z), rtol=0, atol=1e-8)


def test_scores(pair):
    old, new = (p.reference(X_REF) for p in pair)
    C = points(12, 4)
    bundles = [Observations.value(c[None]) + Observations.gradient(c[None]) for c in C] + [everything(1)]
    assert np.isclose(old.imse(), new.imse(), rtol=1e-8)
    assert close(old.imse_reductions(bundles), new.imse_reductions(bundles))
    for order in (1, 2):
        (V, gains), (V2, gains2) = old.best_directions(C[:4], order=order), new.best_directions(C[:4], order=order)
        assert close(gains, gains2, 6)
    a, b = (r.select_greedy(Observations.value(C) + Observations.gradient(C), k=4) for r in (old, new))
    assert list(a.indices) == list(b.indices) and close(a.gains, b.gains)
    actions = [Action("value", Observations.value, cost=1.0, bounds=BOX), Action("slopes", Observations.gradient, cost=0.7, candidates=C)]
    a, b = (r.best_action(actions, n_screen=32, n_refine=1).best for r in (old, new))
    assert a["action"] == b["action"] and np.isclose(a["gain"], b["gain"], rtol=1e-6)


def test_many_candidates_at_once(pair, monkeypatch):
    """The blocks are only about memory."""
    from jetgp.active_learning.gp_adapter import GPAdapter
    new, z = pair[1], everything(6)
    bundles = [Observations.value(c[None]) + Observations.hessian(c[None]) for c in points(15, 5)]
    whole = new.cov(z), new.var(z), new.reference(X_REF).imse_reductions(bundles)
    monkeypatch.setattr(GPAdapter, "_CHUNK", 9)
    for a, b in zip(whole, (new.cov(z), new.var(z), new.reference(X_REF).imse_reductions(bundles))):
        assert close(a, b, 9)


def test_lists_of_any_sizes_at_once(pair):
    """Lists of one and of several points, short and long, scored together: each as on its own, before and after conditioning."""
    X, z = points(9, 5), everything()
    lists = [Observations.value(X[:1]), Observations.gradient(X[1:2]), z, Observations.value(X[2:3], noise=4.0), Observations.gradient(X[3:4], noise=1e-3), z[:4], z[5:6],
             Observations.value(X[4:6]), Observations.value(X[6:7]) + Observations.gradient(X[6:7]), Observations.gradient(X[7:]),
             Observations(X[:2], [{(0, 0): 2.0, (1, 0): -30.0}, {(1, 1): 5e3, (0, 1): 700.0}], ["from coefficients"] * 2, [np.nan, 0.3])]
    for post in pair:
        for p in (post, post.condition(z[1:3] + Observations.value(X[8:9]))):
            ref = p.reference(X_REF)
            np.testing.assert_allclose(ref.imse_reductions(lists), [ref.imse_reduction(one) for one in lists], rtol=1e-9)
            together = lists[0] + lists[1] + lists[7]
            np.testing.assert_allclose(p.var(together), np.diag(p.cov(together)), rtol=1e-9)
            np.testing.assert_allclose(p.cov(z, together), p.cov(together, z).T, rtol=1e-9, atol=1e-12 * np.abs(p.prior_cov(together)).max())
    np.testing.assert_allclose(pair[1].reference(X_REF).imse_reductions(lists), pair[0].reference(X_REF).imse_reductions(lists), rtol=1e-6)
    assert pair[1].reference(X_REF).imse_reductions([]).shape == (0,)


def test_add_is_what_condition_promised(pair):
    """Any mixture at new points, at points it has, with noise: the covariances of condition, the values in the mean."""
    new = pair[1]
    z = everything() + Observations.gradient(new.model._X[1:2]) + Observations.jet(points(1, 6), np.random.default_rng(7).standard_normal((1, 2, 2)) * WIDTH, 2)
    more, a = new.add(z, measure(z)), everything(2)
    scale = np.sqrt(np.diag(new.prior_cov(a)))
    assert np.abs((more.cov(a) - new.condition(z).cov(a)) / np.outer(scale, scale)).max() < 1e-8
    assert np.array_equal(more.params, new.params) and "added since" in repr(more.model) and "added since" not in repr(new.model)
    where = z.points[-1:]
    assert abs(more.model.predict(where, along=[AXES[0]]).mean - f(where, AXES[0])) < 1e-2 * abs(f(where, AXES[0]))


def test_add_as_todays_models(pair):
    old, new = pair
    if not hasattr(old.model, "rays_list"):
        z = Observations.value(points(2, 8), noise=0.3) + Observations.partial(points(2, 8), [[1, 1]])
        Z = points(6, 9)
        a, b = old.add(z, measure(z)), new.add(z, measure(z))
        assert close(np.ravel(a.model.predict(Z, a.params)), b.model.predict(Z).mean)


def test_a_gp_of_exact_data_stays_one():
    """An observation without a noise has the model's, which is next to none here. GP.add wants to be told."""
    X, x = points(8, 30), points(1, 31)
    model = GP(X, [Data(f(X), noise=0)])
    model.hyperparameters = SETTINGS
    exact = lambda posterior: "exact" in str(posterior.model)
    assert exact(Posterior(model).add(Observations.value(x), f(x))) and not exact(Posterior(model).add(Observations.value(x, noise=0.1), f(x)))
    assert "exact" not in str(model.add(x, [Data(f(x))]))


def test_training_the_gp_later_leaves_the_posterior_alone(pair):
    new, z = pair[1], everything()
    before = new.cov(z), new.reference(X_REF).imse()
    post = Posterior(new.model)
    new.model.fit(n_restart_optimizer=1)
    assert np.array_equal(post.cov(z), before[0]) and post.reference(X_REF).imse() == before[1]
    assert not np.allclose(Posterior(new.model).reference(X_REF).imse(), before[1], rtol=1e-3)


def test_a_gp_trained_while_a_posterior_is_made(pair, monkeypatch):
    """Data and settings come from one state of the GP (Safety_Wren)."""
    from jetgp.active_learning import gp_adapter
    model, z = pair[1].model, everything()
    copy = gp_adapter.copy

    def meanwhile(gp):
        copied = copy(gp)
        gp.hyperparameters = SETTINGS + 0.3                             # as another thread would, in the middle of making the posterior
        return copied
    monkeypatch.setattr(gp_adapter, "copy", meanwhile)
    post = Posterior(model)
    assert np.array_equal(post.params, SETTINGS) and np.array_equal(post.cov(z), pair[1].cov(z))


@pytest.mark.parametrize("which", ["today", "gp"])
def test_two_reference_sets_at_once(pair, which):
    """Another thread asks for its own reference points just as one's are stored: neither may keep the other's (Safety_Wren). Today's models share this code."""
    post, other, bundle = pair[which == "gp"], points(40, 13), everything(1)
    right = [post.reference(X).imse_reduction(bundle) for X in (X_REF, other)]
    adapter = post._adapter

    class Interrupted(type(adapter)):
        armed = False

        def __setattr__(self, name, value):
            super().__setattr__(name, value)
            if self.armed and name.startswith("_ref"):
                super().__setattr__("armed", False)
                self._reference_V(other)
    fresh = Interrupted(adapter.model) if which == "gp" else Interrupted(adapter.model, adapter.params)
    fresh.armed, post._adapter = True, fresh
    for _ in range(2):
        assert np.allclose([post.reference(X).imse_reduction(bundle) for X in (X_REF, other)], right, rtol=1e-10)
    assert not fresh.armed


def test_a_loop_learns(pair):
    """Score, act, add, train: slopes along the best direction at points of its choice."""
    post, Z = pair[1], points(300, 10)
    error = [np.sqrt(np.mean((post.model.predict(Z).mean - f(Z)) ** 2))]
    for _ in range(4):
        best = post.reference(X_REF).best_action([Action("value", Observations.value, cost=1.0, bounds=BOX)], n_screen=32, n_refine=1).best
        v = post.condition(best["bundle"]).reference(X_REF).best_direction(best["x"])[0]
        z = best["bundle"] + Observations.directional(best["x"], np.reshape(v, (1, 2)))
        post = post.add(z, measure(z))
    post = Posterior(post.model.fit())
    error.append(np.sqrt(np.mean((post.model.predict(Z).mean - f(Z)) ** 2)))
    assert error[1] < 0.1 * f(Z).std() and error[1] < error[0]


def test_refusals(pair):
    old, new = pair
    with pytest.raises(TypeError, match="remembers its hyperparameters"):
        Posterior(new.model, SETTINGS)
    with pytest.raises(TypeError, match="needs its hyperparameters"):
        Posterior(old.model)
    with pytest.raises(RuntimeError, match="call fit"):
        Posterior(GP(points(5, 11), [Data(f(points(5, 11)))]))
    x = points(1, 12)
    with pytest.raises(ValueError, match="coefficients alone"):
        new.add(Observations(x, [{(1, 0): 1.0, (0, 1): 1.0}], ["sum"], [np.nan]), [1.0])
    for noise in (-1.0, np.inf):
        with pytest.raises(ValueError, match="noise is a variance"):
            Observations.value(x, noise=noise)
    with pytest.raises(ValueError, match="one value per observation"):
        new.add(Observations.value(x), [1.0, 2.0])
    assert new.add(Observations.value(x)[:0], []) is new
    rough = GP(points(5, 11), [Data(f(points(5, 11)))], kernel="Matern")
    rough.hyperparameters = SETTINGS
    with pytest.raises(ValueError, match="build the GP with smoothness=2 or more"):
        Posterior(rough).cov(Observations.hessian(x))


def test_every_score_limits_the_blas_threads_and_frees_them_after(monkeypatch):
    """With nothing set, BLAS starts two threads per core, which made scores up to ten times slower; training and prediction had the limit already."""
    monkeypatch.setenv("JETGP_BLAS_THREADS", "1")
    threads, seen = lambda: [i["num_threads"] for i in threadpool_info() if i["user_api"] == "blas"], []
    for name in ("_covariance", "value_variance"):
        original = getattr(GPAdapter, name)
        monkeypatch.setattr(GPAdapter, name, lambda *a, original=original, **k: (seen.extend(threads()), original(*a, **k))[1])
    gp, x, before = GP(points(8, 0), [Data(f(points(8, 0)))]), points(1, 5), threads()
    gp.hyperparameters = SETTINGS
    z, actions = Observations.value(x) + Observations.gradient(x), [Action("value", Observations.value, 1.0)]
    own = lambda gains, costs: (seen.extend(threads()), gains)[1]
    calls = [("condition", z), ("cov", z), ("prior_cov", z), ("var", z), ("mse", z), ("best_direction", x)]
    calls += [("imse",), ("imse_reduction", z), ("imse_reductions", [z]), ("select_greedy", z), ("best_direction", x), ("best_action", actions, x, own)]
    for i, (name, *given) in enumerate(calls):
        seen.clear()
        post = Posterior(gp)
        getattr(post if i < 6 else post.reference(X_REF), name)(*given)
        assert seen and set(seen) == {1} and threads() == before, name
    with pytest.raises(ZeroDivisionError):
        Posterior(gp).reference(X_REF).best_action(actions, x, lambda *_: 1 / 0)
    assert threads() == before


WITHOUT_OTILIB = """
import sys

class Forbidden:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] == "pyoti":
            raise ImportError(name)

sys.meta_path.insert(0, Forbidden())
import numpy as np
from jetgp.active_learning import Action, Observations, Posterior
from jetgp.core import GP, Data

rng = np.random.default_rng(0)
f = lambda X: np.sin(3 * X[:, 0]) + X[:, 1] ** 2
X, C, V = rng.uniform(size=(12, 2)), rng.uniform(size=(5, 2)), rng.standard_normal((5, 2))
posterior = Posterior(GP(X, [Data(f(X)), Data(3 * np.cos(3 * X[:, 0]), along=[[1.0, 0.0]])]).fit(n_restart_optimizer=2))
every = (Observations.value(C, noise=0.1) + Observations.gradient(C) + Observations.hessian(C) + Observations.directional(C, V, order=2) + Observations.jet(C, V[:, None], 2)
         + Observations.main_terms(C, 2))
for one in (posterior, posterior.condition(Observations.value(C[:2]))):
    reference = one.reference(rng.uniform(size=(20, 2)))
    numbers = [one.cov(every), one.prior_cov(every), one.var(every), one.mse(every), one.noise(every), reference.imse(), reference.imse_reductions([every, Observations.value(C)]),
               reference.select_greedy(every).gains, reference.best_directions(C)[1], one.best_directions(C)[1], reference.best_direction(C[:1], order=2)[1]]
    assert all(np.isfinite(n).all() for n in numbers)
    reference.best_action([Action("value", Observations.value, 1.0, bounds=np.array([[0.0, 1.0]] * 2))], n_screen=8, n_refine=1)
more = posterior.add(Observations.value(C), f(C))
assert len(more.model.fit(n_restart_optimizer=2).predict(C).mean) == 5
assert "pyoti" not in sys.modules
"""


def test_a_gp_needs_no_otilib(tmp_path):
    from jetgp.kernel_funcs.kernel_funcs import _spawn       # a fresh process: another test has loaded it here
    _spawn([sys.executable, "-W", "ignore", "-c", WITHOUT_OTILIB], str(tmp_path / "output.txt"))     # raises if the process fails
