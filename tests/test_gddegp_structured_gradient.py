"""GDDEGP: SE length-scale gradients from the structure of the differences (structured.py).

The structured terms must match the per-dimension OTI loop they replace, for any number of
direction types, derivative order, derivative coverage and isotropic or anisotropic kernels.
"""
import warnings

import numpy as np
import pytest

from jetgp.full_gddegp.gddegp import gddegp
from jetgp.full_gddegp.optimizer import Optimizer
from jetgp.full_gddegp.structured import StructuredGradient, _slot

warnings.filterwarnings("ignore")


def _f(X):
    return np.sin(3 * X[:, 0]) * np.cos(2 * X[:, 1:]).sum(axis=1) + X.sum(axis=1) ** 2


def _grad(X, h=1e-6):
    eye = np.eye(X.shape[1])
    return np.array([(_f(X + h * eye[k]) - _f(X - h * eye[k])) / (2 * h)
                     for k in range(X.shape[1])]).T


def _model(d=4, n=14, q=2, n_order=1, partial=False, normalize=True, kernel_type="anisotropic"):
    rng = np.random.default_rng(q + 10 * n_order)
    X = rng.uniform(-1, 1, (n, d))
    G = _grad(X)
    locs = [sorted(rng.choice(n, n - 4, replace=False).tolist()) if partial else list(range(n))
            for _ in range(q)]
    rays = []
    for p in range(q):
        R = rng.standard_normal((d, len(locs[p])))
        rays.append(R / np.linalg.norm(R, axis=0))
    y = [_f(X).reshape(-1, 1)]
    der_indices = [[[[p + 1, 1]] for p in range(q)]]
    for p in range(q):
        y.append(np.sum(G[locs[p]].T * rays[p], axis=0).reshape(-1, 1))
    if n_order == 2:  # second directional derivatives, any data will do
        der_indices.append([[[p + 1, 2]] for p in range(q)])
        for p in range(q):
            y.append(np.cos(X[locs[p], 0]).reshape(-1, 1))
        locs = locs + locs
    m = gddegp(X, y, n_order, rays, der_indices, derivative_locations=locs, normalize=normalize,
               kernel="SE", kernel_type=kernel_type)
    lo, hi = np.array(m.bounds).T
    x0 = lo + np.random.default_rng(5).uniform(0.3, 0.7, len(lo)) * (hi - lo)
    x0[-2:] = 0.0, -1.0
    return m, x0


CASES = [dict(), dict(q=1), dict(q=3, d=3), dict(partial=True), dict(normalize=False),
         dict(kernel_type="isotropic"), dict(n_order=2, q=1, d=3, n=10)]


@pytest.mark.parametrize("case", CASES)
def test_structured_matches_loop(case):
    m, x0 = _model(**case)
    opt = Optimizer(m)
    nll_s, g_s = opt.nll_and_grad(x0)
    assert opt._structured is not None
    opt.use_structured_gradient = False
    nll_l, g_l = opt.nll_and_grad(x0)
    assert nll_s == nll_l
    np.testing.assert_allclose(g_s, g_l, rtol=1e-10, atol=1e-12 * np.max(np.abs(g_l)))


def test_basis_layout_matches_differences():
    """eps in structured.py equals the OTI coefficients the differences actually carry."""
    m, x0 = _model(q=2, partial=True)
    n_bases = 2 * 2
    sg = StructuredGradient(m.x_train, m.rays_list, m.derivative_locations, n_bases, 2)
    for k, diff in enumerate(m.differences_by_dim):
        D1 = diff.get_all_derivs(n_bases, 1)
        np.testing.assert_allclose(D1[0], m.x_train[:, k][:, None] - m.x_train[:, k][None, :])
        for a in range(n_bases):
            E, side = sg.eps[a]
            expected = E[:, k][:, None] if side == 'i' else E[:, k][None, :]
            np.testing.assert_allclose(D1[_slot((a,), n_bases)], np.broadcast_to(expected, D1[0].shape))


def test_slots_match_get_all_derivs():
    oti = _model(q=2)[0].oti
    for b in [(0,), (3,), (1, 1), (0, 2), (2, 3)]:
        u = oti.zeros((1, 1))
        u[0, 0] = np.prod([oti.e(a + 1, order=2) for a in b])
        v = u.get_all_derivs(4, 2)[:, 0, 0]
        assert np.flatnonzero(v).tolist() == [_slot(b, 4)]
