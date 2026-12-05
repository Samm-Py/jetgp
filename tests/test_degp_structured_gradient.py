"""DEGP: anisotropic length-scale gradients from the structure of the differences (structured.py).

The structured terms must match the fused per-dimension routine they replace (SE, RQ, Matern;
partial derivative coverage; no normalization). Second-order models keep the fused routine.
"""
import warnings

import numpy as np
import pytest

from jetgp.full_degp.degp import degp
from jetgp.full_degp.optimizer import Optimizer

warnings.filterwarnings("ignore")


def _f(X):
    return np.sin(3 * X[:, 0]) * np.cos(2 * X[:, 1:]).sum(axis=1) + X.sum(axis=1) ** 2


def _grad(X, h=1e-6):
    eye = np.eye(X.shape[1])
    return np.array([(_f(X + h * eye[k]) - _f(X - h * eye[k])) / (2 * h)
                     for k in range(X.shape[1])]).T


def _model(d=4, n=14, n_order=1, partial=False, normalize=True, kernel="SE"):
    rng = np.random.default_rng(d + 10 * n_order)
    X = rng.uniform(-1, 1, (n, d))
    G = _grad(X)
    der_indices = [[[[k, 1]] for k in range(1, d + 1)]]
    if n_order == 2:
        der_indices.append([[[k, 2]] for k in range(1, d + 1)])
    flat = [di for grp in der_indices for di in grp]
    locs = [sorted(rng.choice(n, n - 4, replace=False).tolist()) if partial else list(range(n))
            for _ in flat]
    y = [_f(X).reshape(-1, 1)]
    for j, di in enumerate(flat):
        k, p = di[0]
        col = G[:, k - 1] if p == 1 else np.cos(X[:, k - 1])  # any data will do
        y.append(col[locs[j]].reshape(-1, 1))
    kw = dict(smoothness_parameter=2) if kernel == "Matern" else {}
    m = degp(X, y, n_order=n_order, n_bases=d, der_indices=der_indices, derivative_locations=locs,
             normalize=normalize, kernel=kernel, kernel_type="anisotropic", **kw)
    lo, hi = np.array(m.bounds).T
    x0 = lo + np.random.default_rng(5).uniform(0.3, 0.7, len(lo)) * (hi - lo)
    x0[-2:] = 0.0, -1.0
    return m, x0


CASES = [dict(), dict(partial=True), dict(normalize=False), dict(d=6, n=12),
         dict(kernel="RQ"), dict(kernel="RQ", partial=True),
         dict(kernel="Matern"), dict(kernel="Matern", partial=True, normalize=False)]


@pytest.mark.parametrize("case", CASES)
def test_structured_matches_fused(case):
    m, x0 = _model(**case)
    opt = Optimizer(m)
    nll_s, g_s = opt.nll_and_grad(x0)
    assert opt._structured is not None
    opt.use_structured_gradient = False
    nll_f, g_f = opt.nll_and_grad(x0)
    assert nll_s == nll_f
    np.testing.assert_allclose(g_s, g_f, rtol=1e-10, atol=1e-12 * np.max(np.abs(g_f)))


def test_second_order_keeps_fused_routine():
    m, x0 = _model(d=3, n=10, n_order=2)
    opt = Optimizer(m)
    opt.nll_and_grad(x0)
    assert opt._structured is None


def test_differences_match_structure():
    """The structure assumes diff_k = (x_ik - x_jk) + e_{k+1}, as the model builds them."""
    from jetgp.full_gddegp.structured import _slot
    m, _ = _model()
    d = m.x_train.shape[1]
    for k, diff in enumerate(m.differences_by_dim):
        D1 = diff.get_all_derivs(d, 1)
        np.testing.assert_allclose(D1[0], m.x_train[:, k][:, None] - m.x_train[:, k][None, :])
        for a in range(d):
            np.testing.assert_array_equal(D1[_slot((a,), d)], 1.0 if a == k else 0.0)
