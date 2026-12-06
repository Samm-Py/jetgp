"""SDEGP: anisotropic length-scale gradients from the structure of the differences
(jetgp.full_degp.structured) must match fused_grad_all_dims, on the per-block views and on the
global path, in both nll_grad and nll_and_grad.
"""
import warnings

import numpy as np
import pytest

from jetgp.full_degp.structured import DegpStructuredGradient
from jetgp.sdegp.optimizer import Optimizer
from jetgp.sdegp.sdegp import sdegp
from sdegp_lists import as_list  # noqa: E402

warnings.filterwarnings("ignore")


def _f(X):
    return np.sin(3 * X[:, 0]) * np.cos(2 * X[:, 1:]).sum(axis=1) + X.sum(axis=1) ** 2


def _grad(X, h=1e-6):
    eye = np.eye(X.shape[1])
    return np.array([(_f(X + h * eye[k]) - _f(X - h * eye[k])) / (2 * h)
                     for k in range(X.shape[1])]).T


def _model(kernel="SE", d=4, n=30, m=3):
    X = np.random.default_rng(7).uniform(-1, 1, (n, d))
    kw = dict(smoothness_parameter=2) if kernel == "Matern" else {}
    model = sdegp(X, as_list(_f(X), _grad(X)), n_order=1, m=m, kernel=kernel, kernel_type="anisotropic", **kw)
    lo, hi = np.array(model.bounds).T
    x0 = lo + np.random.default_rng(5).uniform(0.3, 0.7, len(lo)) * (hi - lo)
    x0[-2:] = 0.0, -1.0
    return model, x0


def _set(opt, flag):
    opt.use_structured_gradient = flag
    for o in opt._inner or []:
        o.use_structured_gradient = flag


@pytest.mark.parametrize("kernel", ["SE", "RQ", "Matern"])
@pytest.mark.parametrize("path", ["views", "global"])
def test_structured_matches_fused(kernel, path):
    model, x0 = _model(kernel)
    if path == "global":
        model.submodel_views = None
    opt = Optimizer(model)
    assert (opt._inner is None) == (path == "global")
    nll_s, g_s = opt.nll_and_grad(x0)
    g_s2 = opt.nll_grad(x0)
    used = [o._structured for o in (opt._inner or [opt])]
    assert all(u is not None for u in used)
    _set(opt, False)
    nll_f, g_f = opt.nll_and_grad(x0)
    g_f2 = opt.nll_grad(x0)
    assert nll_s == nll_f
    for a, b in ((g_s, g_f), (g_s2, g_f2)):
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-12 * np.max(np.abs(b)))


def test_vectorized_and_loop_agree():
    rng = np.random.default_rng(0)
    X = rng.random((9, 4))
    S = DegpStructuredGradient(X)
    W = rng.standard_normal((15, 9, 9))
    B = rng.standard_normal((15, 9, 9))
    assert S.vectorized
    a = S.terms(W, B)
    S.vectorized = False
    np.testing.assert_allclose(S.terms(W, B), a, rtol=1e-12)
    np.testing.assert_allclose(DegpStructuredGradient.from_differences(
        [type("D", (), {"real": X[:, k][:, None] - X[:, k][None, :]})() for k in range(4)]).terms(W, B),
        a, rtol=1e-12)
