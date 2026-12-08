"""WDEGP uses its known observation noise (sigma_data); before 2026-12-08 it was stored and ignored.

sigma_data mirrors y_train: for each submodel its function values, then each derivative at its
derivative_locations (standard deviations in original units), or a scalar. Each submodel adds its
block to its own K. Checked against the standalone models, which already use sigma_data.
"""
import warnings

import numpy as np
import pytest

from jetgp.full_ddegp.ddegp import ddegp
from jetgp.full_degp.degp import degp
from jetgp.full_gddegp.gddegp import gddegp
from jetgp.threads import limit_blas_threads
from jetgp.wdegp.wdegp import wdegp

warnings.filterwarnings("ignore")

N, D = 10, 2
FIRST = [[[[1, 1]], [[2, 1]]]]
P = np.array([0.1, -0.2, 0.0, -3.0])


def _data(seed=3):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, (N, D)) * np.array([4.0, 0.5])
    y = (np.sin(3 * X[:, 0]) + np.cos(2 * X[:, 1])).reshape(-1, 1)
    return rng, X, y, rng.normal(size=(N, 2))


def _nll_grad(m):
    with limit_blas_threads():
        return m.optimizer.nll_wrapper(P), m.optimizer.nll_grad(P)


@pytest.mark.parametrize("submodel_type", ["degp", "ddegp", "gddegp"])
@pytest.mark.parametrize("normalize", [True, False])
def test_single_submodel_matches_standalone(submodel_type, normalize):
    rng, X, y, G = _data()
    locs = [list(range(N))] * 2
    sig = np.r_[0.02 + 0.03 * rng.random(N), 0.1 + 0.2 * rng.random(2 * N)]
    ys = [y, G[:, :1], G[:, 1:]]
    kw = dict(normalize=normalize, sigma_data=sig, kernel="SE", kernel_type="anisotropic")
    R = np.linalg.qr(rng.normal(size=(D, D)))[0]
    if submodel_type == "degp":
        w = wdegp(X, [ys], 1, D, [FIRST], derivative_locations=[locs], **kw)
        m = degp(X, ys, 1, D, FIRST, derivative_locations=locs, **kw)
    elif submodel_type == "ddegp":
        w = wdegp(X, [ys], 1, 2, [FIRST], derivative_locations=[locs], submodel_type="ddegp",
                  rays=R, **kw)
        m = ddegp(X, ys, 1, FIRST, R, derivative_locations=locs, **kw)
    else:
        rays = [R[:, [j]] @ np.ones((1, N)) for j in range(2)]
        w = wdegp(X, [ys], 1, 2, [FIRST], derivative_locations=[locs], submodel_type="gddegp",
                  rays_list=[rays], **kw)
        m = gddegp(X, ys, 1, rays, FIRST, derivative_locations=locs, **kw)
    (a, ga), (b, gb) = _nll_grad(w), _nll_grad(m)
    np.testing.assert_allclose(a, b, rtol=1e-12)
    np.testing.assert_allclose(ga, gb, rtol=1e-10, atol=1e-10)
    Xt = rng.uniform(0, 1, (15, D)) * np.array([4.0, 0.5])
    mu_w, var_w = w.predict(Xt, P, calc_cov=True)
    mu_m, var_m = m.predict(Xt, P, calc_cov=True)
    np.testing.assert_allclose(np.ravel(var_w), np.ravel(var_m), rtol=1e-10)
    np.testing.assert_allclose(np.ravel(mu_w), np.ravel(mu_m), rtol=1e-10, atol=1e-12)


def test_two_submodels_nll_is_the_sum_of_their_blocks():
    _, X, y, G = _data()
    groups = [list(range(0, N, 2)), list(range(1, N, 2))]
    yl = [[y, G[g, :1], G[g, 1:]] for g in groups]
    blocks = [np.r_[0.03 * np.ones(N), 0.15 * np.ones(2 * len(g))] * (1 + k)
              for k, g in enumerate(groups)]
    kw = dict(kernel="SE", kernel_type="anisotropic")
    w = wdegp(X, yl, 1, D, [FIRST] * 2, derivative_locations=[[g, g] for g in groups],
              sigma_data=np.concatenate(blocks), **kw)
    total = sum(_nll_grad(degp(X, yl[k], 1, D, FIRST, derivative_locations=[g, g],
                               sigma_data=blocks[k], **kw))[0] for k, g in enumerate(groups))
    np.testing.assert_allclose(_nll_grad(w)[0], total, rtol=1e-12)
    without = wdegp(X, yl, 1, D, [FIRST] * 2, derivative_locations=[[g, g] for g in groups], **kw)
    assert abs(_nll_grad(without)[0] - total) > 1.0          # the noise is not ignored


def test_scalar_and_invalid_sigma_data():
    _, X, y, G = _data()
    groups = [list(range(0, N, 2)), list(range(1, N, 2))]
    yl = [[y, G[g, :1], G[g, 1:]] for g in groups]
    kw = dict(derivative_locations=[[g, g] for g in groups], kernel="SE",
              kernel_type="anisotropic")
    n_rows = 2 * N + 2 * N
    scalar = wdegp(X, yl, 1, D, [FIRST] * 2, sigma_data=0.05, **kw)
    vector = wdegp(X, yl, 1, D, [FIRST] * 2, sigma_data=np.full(n_rows, 0.05), **kw)
    np.testing.assert_allclose(_nll_grad(scalar)[0], _nll_grad(vector)[0], rtol=1e-14)
    with pytest.raises(ValueError, match="one noise standard deviation per training observation"):
        wdegp(X, yl, 1, D, [FIRST] * 2, sigma_data=np.full(n_rows - 1, 0.05), **kw)
    with pytest.raises(ValueError, match="non-negative"):
        wdegp(X, yl, 1, D, [FIRST] * 2, sigma_data=np.full(n_rows, -0.05), **kw)
