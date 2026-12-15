"""The relative nugget K + EPS diag(K) (jetgp.nugget) in GDDEGP.

``nugget.EPS`` is 0 for now, so these tests set it for their duration (see
``test_nugget_degp.py``). The model: gradient-direction rays at every point plus an orthogonal
second ray type at half the points, normalize=True, badly scaled inputs (x2 in [0, 10]). With a
nugget:

- both gradient paths (``nll_and_grad``, ``nll_grad``) must match finite differences;
- cond(D^-1/2 K D^-1/2) <= 1 + n / EPS at hyperparameters where K is numerically singular;
- prediction must factor the same K as training, and the fast scoring adapter must give the
  covariances of the predict-based one;
- adding directional observations must equal conditioning on them, and a direction's gain the
  IMSE reduction of that directional derivative.

The adapter, adding and direction tests run for SE, RQ and SineExp, anisotropic and isotropic;
the others use the anisotropic SE (``test_nugget_kernels.py`` has the gradient and the bound
for every kernel).
"""
import warnings

import numpy as np
import pytest

from jetgp import nugget
from jetgp.active_learning import Observations, Posterior
from jetgp.active_learning.adapters import FastGDDEGPAdapter, GDDEGPAdapter
from jetgp.full_gddegp.gddegp import gddegp
from jetgp.threads import limit_blas_threads

warnings.filterwarnings("ignore")
from nugget_kernels import CHEAP, SMOOTHNESS, point  # noqa: E402

D, N = 2, 10
SCALE = np.array([1.0, 10.0])                    # badly scaled inputs
SECOND = list(range(0, N, 2))                    # the second ray type: half the points
P = np.array([0.2, 0.1, 0.0, -3.0])              # log10: two length parameters, sigma_f, sigma_n
P_SINGULAR = np.array([-1.5, -1.5, 2.0, -16.0])  # long lengths, large sigma_f, noise at its floor


@pytest.fixture
def set_eps(monkeypatch):
    return lambda value: monkeypatch.setattr(nugget, "EPS", value)


def _points():
    return np.random.default_rng(0).uniform(0, 1, (N, D)) * SCALE


def _model(kernel="SE", smooth=None, order=1, kernel_type="anisotropic"):
    X = _points()
    rng = np.random.default_rng(1)
    G = np.column_stack([3 * np.cos(3 * X[:, 0]), -0.2 * np.sin(0.2 * X[:, 1])])
    R1 = (G / np.linalg.norm(G, axis=1, keepdims=True)).T          # gradient directions (D, N)
    R2 = np.vstack([-R1[1, SECOND], R1[0, SECOND]])                # orthogonal, half the points
    y = [(np.sin(3 * X[:, 0]) + np.cos(0.2 * X[:, 1]))[:, None],
         np.sum(G * R1.T, axis=1)[:, None], np.sum(G[SECOND] * R2.T, axis=1)[:, None]]
    der = [[[[1, 1]], [[2, 1]]]]
    locs = [list(range(N)), SECOND]
    if order == 2:                               # second order along the gradient rays
        third = list(range(0, N, 3))
        der = der + [[[[1, 2]]]]
        locs = locs + [third]
        y = y + [rng.normal(size=(len(third), 1))]
    return gddegp(X, y, order, [R1, R2], der, derivative_locations=locs, normalize=True,
                  kernel=kernel, kernel_type=kernel_type, smoothness_parameter=smooth)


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
        m.optimizer.nll_wrapper(P_SINGULAR)
    assert not m.optimizer._failed               # K factorized (the NLL itself can pass 1e6 here)
    L = np.tril(m._cached_L)
    Ls = L / np.linalg.norm(L, axis=1, keepdims=True)    # D^-1/2 L, D = diag(L L^T)
    s = np.linalg.svd(Ls, compute_uv=False)
    cond = (s[0] / s[-1]) ** 2
    n = len(m.y_train)
    assert cond <= 1 + n / eps
    assert cond > 1e-3 * n / eps                  # and the point really is near singular


def test_predict_factors_the_same_matrix_as_training(set_eps):
    set_eps(1e-2)
    Xt = np.random.default_rng(2).uniform(0, 1, (7, D)) * SCALE
    m = _model()
    with limit_blas_threads():
        m.optimizer.nll_and_grad(P)               # caches training's factor at P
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
    R = rng.uniform(0, 1, (30, D)) * SCALE
    xn = rng.uniform(0, 1, (2, D)) * SCALE
    v = rng.normal(size=(2, D))
    groups = [Observations.value(xn[:1]),
              Observations.value(xn[1:]) + Observations.directional(xn[1:], v[1:]),
              Observations.directional(X[[1]], v[:1]),
              Observations.directional(X[[3]], v[:1], order=2)]

    kw = dict(kernel=kernel, smooth=SMOOTHNESS[kernel], kernel_type=kernel_type)
    p = point(kernel, kernel_type, D)

    def covariances(adapter):
        cross, within = adapter(_model(**kw), p).cross_values(R, groups)
        return cross + within

    set_eps(1e-2)
    slow, fast = covariances(GDDEGPAdapter), covariances(FastGDDEGPAdapter)
    for a, b in zip(slow, fast):
        np.testing.assert_allclose(b, a, rtol=1e-9, atol=1e-11 * np.abs(a).max())
    set_eps(0.0)
    plain = covariances(FastGDDEGPAdapter)
    assert max(np.abs(a - b).max() / np.abs(b).max() for a, b in zip(fast, plain)) > 1e-4


@pytest.mark.parametrize("kernel, kernel_type", CHEAP)
@pytest.mark.parametrize("eps", [1e-8, 1e-4])
def test_add_equals_condition(set_eps, eps, kernel, kernel_type):
    X = _points()
    rng = np.random.default_rng(3)
    p = point(kernel, kernel_type, D, sigma_n=-6.0)
    kw = dict(kernel=kernel, smooth=SMOOTHNESS[kernel], kernel_type=kernel_type)
    xn = np.array([[0.45, 5.5], [0.9, 2.0]])
    v = np.array([[0.6, 0.8], [1.0, -0.3]])
    w = np.array([[0.3, -1.0]])                   # a new direction at a training point
    obs = (Observations.value(xn) + Observations.directional(xn, v)
           + Observations.directional(X[[1]], w))             # X[1]: in the first ray type only
    probe = (Observations.value(rng.uniform(0, 1, (6, D)) * SCALE) + Observations.gradient(X[:2])
             + Observations.directional(xn[:1], v[1:], order=2))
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
        rng.uniform(0, 1, (200, D)) * SCALE)
    dirs = rng.normal(size=(6, D))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    for x in (np.array([[0.45, 5.5]]), X[[1]]):   # a new point, a training point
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
