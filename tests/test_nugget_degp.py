"""The relative nugget K + EPS diag(K) (jetgp.nugget): DEGP and the active-learning rules.

The shipped ``nugget.EPS`` is 1e-12. These tests set their own value for their duration (a
large one where a missing nugget term has to show). With a nugget:

- the likelihood's gradient must still match finite differences (a large EPS, so a missing
  nugget term shows far above the differencing error);
- cond(D^-1/2 K D^-1/2) <= 1 + n / EPS at hyperparameters where K is numerically singular;
- prediction must factor the same K as training;
- the fast scoring adapter must give the covariances of the predict-based one;
- adding observations to a model must equal conditioning on them, and the gain of a direction
  must equal the IMSE reduction of that directional derivative (a new observation's noise
  includes EPS times its prior variance).

The last three run for SE, RQ and SineExp, anisotropic and isotropic; the others use the
anisotropic SE (``test_nugget_kernels.py`` has the gradient and the bound for every kernel).
"""
import warnings

import numpy as np
import pytest

from jetgp import nugget
from jetgp.active_learning import Observations, Posterior
from jetgp.active_learning.adapters import FastDEGPAdapter, PredictAdapter
from jetgp.full_degp.degp import degp
from jetgp.threads import limit_blas_threads

warnings.filterwarnings("ignore")
from nugget_kernels import CHEAP, SMOOTHNESS, point  # noqa: E402

D, N = 2, 10
GRAD_AT = list(range(0, N, 2))                   # gradients at half the points
P = np.array([0.2, 0.1, 0.0, -3.0])              # log10: two length parameters, sigma_f, sigma_n
P_SINGULAR = np.array([-1.5, -1.5, 2.0, -16.0])  # long lengths, large sigma_f, noise at its floor


@pytest.fixture
def set_eps(monkeypatch):
    return lambda value: monkeypatch.setattr(nugget, "EPS", value)


def _points():
    return np.random.default_rng(0).uniform(0, 1, (N, D))


def _model(kernel="SE", smooth=None, order=1, kernel_type="anisotropic"):
    X = _points()
    rng = np.random.default_rng(1)
    y = [(np.sin(3 * X[:, 0]) + np.cos(2 * X[:, 1]))[:, None],
         (3 * np.cos(3 * X[GRAD_AT, 0]))[:, None], (-2 * np.sin(2 * X[GRAD_AT, 1]))[:, None]]
    der = [[[[1, 1]], [[2, 1]]]]
    locs = [GRAD_AT, GRAD_AT]
    if order == 2:                               # xx, xy, yy at every third point
        der = der + [[[[1, 2]], [[1, 1], [2, 1]], [[2, 2]]]]
        third = list(range(0, N, 3))
        locs = locs + [third] * 3
        y = y + [rng.normal(size=(len(third), 1)) for _ in range(3)]
    return degp(X, y, order, D, der, derivative_locations=locs, normalize=True, kernel=kernel,
                kernel_type=kernel_type, smoothness_parameter=smooth)


def test_add_scales_the_diagonal_only(set_eps):
    K = np.random.default_rng(0).normal(size=(5, 5))
    K0 = K.copy()
    assert nugget.EPS == 1e-12                    # the shipped value
    set_eps(0.0)                                  # switched off: K is left as it is
    assert nugget.add(K) is K and np.array_equal(K, K0)
    assert nugget.weight_gradient(K) is K and np.array_equal(K, K0)
    set_eps(1e-3)
    nugget.add(K)
    np.testing.assert_array_equal(np.diag(K), np.diag(K0) * (1 + 1e-3))
    off = ~np.eye(5, dtype=bool)
    np.testing.assert_array_equal(K[off], K0[off])


@pytest.mark.parametrize("kernel, smooth, order, p", [
    ("SE", None, 1, P),
    ("Matern", 2, 1, np.array([0.1, 0.0, 0.1, -2.5])),
    ("SE", None, 2, P),
])
def test_gradient_matches_finite_differences(set_eps, kernel, smooth, order, p):
    set_eps(1e-2)
    m = _model(kernel, smooth, order)
    with limit_blas_threads():
        _, grad = m.optimizer.nll_and_grad(p)
        grad_only = m.optimizer.nll_grad(p)
        fd = np.zeros_like(p)
        for j in range(len(p)):
            e = np.zeros_like(p)
            e[j] = 1e-5
            fd[j] = (m.optimizer.nll_wrapper(p + e) - m.optimizer.nll_wrapper(p - e)) / 2e-5
    scale = np.abs(fd).max()
    assert np.abs(grad - fd).max() < 1e-7 * scale
    assert np.abs(grad_only - fd).max() < 1e-7 * scale
    set_eps(0.0)
    m0 = _model(kernel, smooth, order)            # keep it: the optimizer holds a weak reference
    with limit_blas_threads():
        _, grad0 = m0.optimizer.nll_and_grad(p)
    assert np.abs(grad - grad0).max() > 1e-3 * scale     # the test can see a missing term


@pytest.mark.parametrize("eps", [1e-12, 1e-10, 1e-8])
@pytest.mark.parametrize("order", [1, 2])
def test_condition_number_stays_under_the_bound(set_eps, eps, order):
    set_eps(eps)
    m = _model(order=order)
    with limit_blas_threads():
        nll = m.optimizer.nll_wrapper(P_SINGULAR)
    assert nll != 1e6                             # DEGP's failure penalty: K factorized
    L = np.tril(m._cached_L)
    Ls = L / np.linalg.norm(L, axis=1, keepdims=True)    # D^-1/2 L, D = diag(L L^T)
    s = np.linalg.svd(Ls, compute_uv=False)
    cond = (s[0] / s[-1]) ** 2
    n = len(m.y_train)
    assert cond <= 1 + n / eps
    assert cond > 1e-3 * n / eps                  # and the point really is near singular


def test_predict_factors_the_same_matrix_as_training(set_eps):
    set_eps(1e-2)
    Xt = np.random.default_rng(2).uniform(0, 1, (7, D))
    m = _model()
    with limit_blas_threads():
        m.optimizer.nll_wrapper(P)                # caches training's factor at P
    mean_cached, var_cached = m.predict(Xt, P, calc_cov=True)
    m._cached_params = None                       # predict now builds and factors K itself
    mean_own, var_own = m.predict(Xt, P, calc_cov=True)
    np.testing.assert_allclose(mean_own, mean_cached, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(var_own, var_cached, rtol=1e-9, atol=1e-12)
    set_eps(0.0)
    mean_none, _ = _model().predict(Xt, P, calc_cov=True)
    assert np.abs(np.ravel(mean_own) - np.ravel(mean_none)).max() > 1e-4


@pytest.mark.parametrize("kernel, kernel_type", CHEAP)
def test_fast_adapter_matches_predict_adapter(set_eps, kernel, kernel_type):
    X = _points()
    rng = np.random.default_rng(5)
    R = rng.uniform(0, 1, (30, D))
    xn = rng.uniform(0, 1, (2, D))
    groups = [Observations.value(xn[:1]),
              Observations.value(xn[1:]) + Observations.gradient(xn[1:]),
              Observations.gradient(X[[1]])]

    kw = dict(kernel=kernel, smooth=SMOOTHNESS[kernel], kernel_type=kernel_type)
    p = point(kernel, kernel_type, D)

    def covariances(adapter):
        cross, within = adapter(_model(**kw), p).cross_values(R, groups)
        return cross + within

    set_eps(1e-2)
    slow, fast = covariances(PredictAdapter), covariances(FastDEGPAdapter)
    for a, b in zip(slow, fast):
        np.testing.assert_allclose(b, a, rtol=1e-9, atol=1e-11 * np.abs(a).max())
    set_eps(0.0)
    plain = covariances(FastDEGPAdapter)
    assert max(np.abs(a - b).max() / np.abs(b).max() for a, b in zip(fast, plain)) > 1e-4


@pytest.mark.parametrize("kernel, kernel_type", CHEAP)
@pytest.mark.parametrize("eps", [1e-8, 1e-4])
def test_add_equals_condition(set_eps, eps, kernel, kernel_type):
    X = _points()
    rng = np.random.default_rng(3)
    p = point(kernel, kernel_type, D, sigma_n=-6.0)
    kw = dict(kernel=kernel, smooth=SMOOTHNESS[kernel], kernel_type=kernel_type)
    xn = np.array([[0.45, 0.55], [0.9, 0.2]])
    obs = (Observations.value(xn) + Observations.gradient(xn[:1])
           + Observations.gradient(X[[1]]))       # X[1] has no gradient yet
    probe = Observations.value(rng.uniform(0, 1, (6, D))) + Observations.gradient(X[:2])
    set_eps(eps)
    post = Posterior(_model(**kw), p)
    added = post.add(obs, rng.normal(size=len(obs))).cov(probe)
    conditioned = post.condition(obs).cov(probe)
    scale = np.abs(conditioned).max()
    assert np.abs(added - conditioned).max() < 1e-10 * scale
    set_eps(0.0)
    plain = Posterior(_model(**kw), p).condition(obs).cov(probe)
    assert np.abs(added - plain).max() > 0.01 * eps * np.abs(plain).max()


@pytest.mark.parametrize("kernel, kernel_type", CHEAP)
@pytest.mark.parametrize("order", [1, 2])
def test_direction_gain_equals_imse_reduction(set_eps, order, kernel, kernel_type):
    X = _points()
    rng = np.random.default_rng(4)
    set_eps(1e-3)
    kw = dict(kernel=kernel, smooth=SMOOTHNESS[kernel], kernel_type=kernel_type)
    ref = Posterior(_model(**kw), point(kernel, kernel_type, D, sigma_n=-2.0)).reference(
        rng.uniform(0, 1, (200, D)))
    dirs = rng.normal(size=(6, D))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    for x in (np.array([[0.45, 0.55]]), X[[1]]):  # a new point, a value-only training point
        for u in dirs:
            _, gain = ref.best_direction(x, order=order, allowed=u[None])
            direct = ref.imse_reduction(Observations.directional(x, u[None], order=order))
            np.testing.assert_allclose(gain, direct, rtol=1e-8)
        if order == 1:
            v, gain = ref.best_direction(x)
            direct = ref.imse_reduction(Observations.directional(x, v[None]))
            np.testing.assert_allclose(gain, direct, rtol=1e-8)
            assert direct >= max(ref.imse_reduction(Observations.directional(x, u[None]))
                                 for u in dirs) * (1 - 1e-9)
