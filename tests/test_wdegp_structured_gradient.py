"""WDEGP with DEGP submodels: anisotropic length-scale gradients from the structure of the
differences (jetgp.full_degp.structured) must match fused_grad_all_dims, in both nll_grad and
nll_and_grad. Other submodel types keep their existing paths.
"""
import warnings

import numpy as np
import pytest

import jetgp.utils as utils
from jetgp.wdegp.optimizer import Optimizer
from jetgp.wdegp.wdegp import wdegp

warnings.filterwarnings("ignore")


def _f(X):
    return np.sin(3 * X[:, 0]) * np.cos(2 * X[:, 1:]).sum(axis=1) + X.sum(axis=1) ** 2


def _grad(X, h=1e-6):
    eye = np.eye(X.shape[1])
    return np.array([(_f(X + h * eye[k]) - _f(X - h * eye[k])) / (2 * h)
                     for k in range(X.shape[1])]).T


def _model(groups="point", kernel="SE", normalize=True, d=3, n=12):
    X = np.random.default_rng(3).uniform(-1, 1, (n, d))
    G = _grad(X)
    y = _f(X).reshape(-1, 1)
    sets = ([[i] for i in range(n)] if groups == "point"
            else [list(range(k, n, 3)) for k in range(3)])
    der = utils.gen_OTI_indices(d, 1)
    kw = dict(smoothness_parameter=2) if kernel == "Matern" else {}
    m = wdegp(X, [[y] + [G[g, j:j + 1] for j in range(d)] for g in sets], 1, d, [der] * len(sets),
              derivative_locations=[[g for _ in range(d)] for g in sets], normalize=normalize,
              kernel=kernel, kernel_type="anisotropic", **kw)
    lo, hi = np.array(m.bounds).T
    x0 = lo + np.random.default_rng(5).uniform(0.3, 0.7, len(lo)) * (hi - lo)
    x0[-2:] = 0.0, -1.0
    return m, x0


CASES = [dict(), dict(groups="grouped"), dict(normalize=False), dict(kernel="RQ"),
         dict(kernel="RQ", groups="grouped"), dict(kernel="Matern"),
         dict(kernel="Matern", groups="grouped", normalize=False)]


@pytest.mark.parametrize("case", CASES)
def test_structured_matches_fused(case):
    m, x0 = _model(**case)
    opt = Optimizer(m)
    nll_s, g_s = opt.nll_and_grad(x0)
    g_s2 = opt.nll_grad(x0)
    assert opt._structured is not None
    opt.use_structured_gradient = False
    nll_f, g_f = opt.nll_and_grad(x0)
    g_f2 = opt.nll_grad(x0)
    assert nll_s == nll_f
    for a, b in ((g_s, g_f), (g_s2, g_f2)):
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-12 * np.max(np.abs(b)))


def test_gddegp_submodels_keep_their_path():
    d, n = 2, 12
    X = np.random.default_rng(11).uniform(-1, 1, (n, d))
    G = _grad(X)
    y = _f(X).reshape(-1, 1)
    r1 = G.T / np.linalg.norm(G, axis=1)
    r2 = np.array([-r1[1], r1[0]])
    groups = [list(range(0, 6)), list(range(6, 12))]
    m = wdegp(X, [[y, np.sum(G[g].T * r1[:, g], 0).reshape(-1, 1),
                   np.sum(G[g].T * r2[:, g], 0).reshape(-1, 1)] for g in groups],
              n_order=1, n_bases=2, der_indices=[[[[[1, 1]], [[2, 1]]]]] * 2,
              derivative_locations=[[g, g] for g in groups], submodel_type='gddegp',
              rays_list=[[r1[:, g], r2[:, g]] for g in groups], kernel='SE',
              kernel_type='anisotropic')
    lo, hi = np.array(m.bounds).T
    opt = Optimizer(m)
    opt.nll_and_grad((lo + hi) / 2)
    assert opt._structured is None
