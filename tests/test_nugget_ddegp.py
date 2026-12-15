"""The relative nugget K + EPS diag(K) (jetgp.nugget) in DDEGP.

``nugget.EPS`` is 0 for now, so these tests set it for their duration (see
``test_nugget_degp.py``). The model: d = 3 with two global rays that are neither unit length
nor orthogonal (so ``noise_scale`` is not 1), the second ray's derivative at half the points,
normalize=True, badly scaled inputs (x2 in [0, 10]). With a nugget:

- both gradient paths (``nll_and_grad``, ``nll_grad``) must match finite differences;
- cond(D^-1/2 K D^-1/2) <= 1 + n / EPS at hyperparameters where K is numerically singular;
- prediction must factor the same K as training.
"""
import warnings

import numpy as np
import pytest

from jetgp import nugget
from jetgp.full_ddegp.ddegp import ddegp
from jetgp.threads import limit_blas_threads

warnings.filterwarnings("ignore")

D, N = 3, 12
SCALE = np.array([1.0, 10.0, 1.0])               # badly scaled inputs
RAYS = np.array([[1.0, 2.0, 0.5], [0.3, -1.0, 1.0]]).T      # (D, 2): not unit, not orthogonal
SECOND = list(range(0, N, 2))                    # the second ray's derivative: half the points
P = np.array([0.2, 0.1, 0.15, 0.0, -3.0])        # log10: three length parameters, sigma_f, sigma_n
P_SINGULAR = np.array([-1.5, -1.5, -1.5, 2.0, -16.0])   # long lengths, large sigma_f, noise floor


@pytest.fixture
def set_eps(monkeypatch):
    return lambda value: monkeypatch.setattr(nugget, "EPS", value)


def _points():
    return np.random.default_rng(0).uniform(0, 1, (N, D)) * SCALE


def _model(kernel="SE", smooth=None, order=1, kernel_type="anisotropic"):
    X = _points()
    r1, r2 = RAYS[:, 0], RAYS[:, 1]
    G = np.column_stack([3 * np.cos(3 * X[:, 0]) + 0.5 * X[:, 2],
                         -0.2 * np.sin(0.2 * X[:, 1]), 0.5 * X[:, 0]])
    y = [(np.sin(3 * X[:, 0]) + np.cos(0.2 * X[:, 1]) + 0.5 * X[:, 0] * X[:, 2])[:, None],
         (G @ r1)[:, None], (G[SECOND] @ r2)[:, None]]
    der = [[[[1, 1]], [[2, 1]]]]
    locs = [list(range(N)), SECOND]
    if order == 2:                               # second order along ray 1, and the mixed one
        pure, mixed = list(range(0, N, 3)), list(range(1, N, 3))
        H = np.zeros((N, D, D))
        H[:, 0, 0] = -9 * np.sin(3 * X[:, 0])
        H[:, 1, 1] = -0.04 * np.cos(0.2 * X[:, 1])
        H[:, 0, 2] = H[:, 2, 0] = 0.5
        der = der + [[[[1, 2]], [[1, 1], [2, 1]]]]
        locs = locs + [pure, mixed]
        y = y + [np.einsum("i,nij,j->n", r1, H[pure], r1)[:, None],
                 np.einsum("i,nij,j->n", r1, H[mixed], r2)[:, None]]
    return ddegp(X, y, order, der, RAYS, derivative_locations=locs, normalize=True,
                 kernel=kernel, kernel_type=kernel_type, smoothness_parameter=smooth)


@pytest.mark.parametrize("kernel, smooth, order, p", [
    ("SE", None, 1, P),
    ("Matern", 2, 1, np.array([0.1, 0.0, 0.1, 0.1, -2.5])),
    ("SE", None, 2, P),
    ("SE", None, 1, np.array([0.2, 0.1, 0.15, 0.0, -1.0])),   # noise as large as the nugget:
])                                                             # their order in K and W matters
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
    assert nll != 1e6                             # DDEGP's failure penalty: K factorized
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
