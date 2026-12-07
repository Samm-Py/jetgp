"""WDEGP and SDEGP with submodel_type='ddegp': length-scale gradients and training squared distance
from the structure of the differences (jetgp.full_gddegp.structured, global rays), as in full DDEGP.

The structured terms must match the per-dimension loop (anisotropic SE, RQ, Matern; first and
second order; normalized or not; partial derivative coverage), in nll_grad and nll_and_grad, on
SDEGP's per-block views and its global path; the kernels' squared distance must match the fused
OTI path. Isotropic kernels keep the loop, as for DEGP submodels.
"""
import warnings

import numpy as np
import pytest

from jetgp.sdegp.optimizer import Optimizer as SdegpOptimizer
from jetgp.sdegp.sdegp import sdegp
from jetgp.wdegp.optimizer import Optimizer as WdegpOptimizer
from jetgp.wdegp.wdegp import wdegp

warnings.filterwarnings("ignore")

N, D, Q = 30, 4, 2
FIRST = [[[[1, 1]], [[2, 1]]]]
SECOND = [[[[1, 1]], [[2, 1]]], [[[1, 2]], [[1, 1], [2, 1]]]]


def _data(der=FIRST):
    rng = np.random.default_rng(21)
    X = rng.uniform(-1, 1, (N, D))
    w = np.linspace(1.0, 2.0, D)
    g = np.cos(X @ w)[:, None] * w + 0.6 * X
    H = -np.sin(X @ w)[:, None, None] * np.outer(w, w)[None] + 0.6 * np.eye(D)[None]
    R = rng.standard_normal((D, Q))
    R /= np.linalg.norm(R, axis=0)
    cols = []
    for idx in (i for group in der for i in group):
        rays = [R[:, b - 1] for b, p in idx for _ in range(p)]
        cols.append(g @ rays[0] if len(rays) == 1 else np.einsum('nij,i,j->n', H, *rays))
    y = np.sin(X @ w) + 0.3 * np.sum(X ** 2, axis=1)
    return X, y, np.column_stack(cols), R


def _x0(model):
    lo, hi = np.array(model.bounds).T
    x0 = lo + np.random.default_rng(5).uniform(0.3, 0.7, len(lo)) * (hi - lo)
    x0[-2:] = 0.0, -1.0
    return x0


def _sdegp(kernel="SE", normalize=True, der=FIRST, partial=False, kernel_type="anisotropic"):
    X, y, G, R = _data(der)
    n_der = G.shape[1]
    locs = [list(range(0, N, 2)) if (partial and j == 0) else list(range(N)) for j in range(n_der)]
    yl = [y.reshape(-1, 1)] + [G[loc, j].reshape(-1, 1) for j, loc in enumerate(locs)]
    return sdegp(X, yl, n_order=len(der), m=4, submodel_type="ddegp", rays=R, der_indices=der,
                 derivative_locations=locs, normalize=normalize, kernel=kernel, kernel_type=kernel_type,
                 smoothness_parameter=2 if kernel == "Matern" else None)


def _wdegp(kernel="SE", normalize=True, der=FIRST, groups="grouped", kernel_type="anisotropic"):
    X, y, G, R = _data(der)
    sets = [list(range(k, N, 3)) for k in range(3)] if groups == "grouped" else [[i] for i in range(N)]
    n_der = G.shape[1]
    yl = [[y.reshape(-1, 1)] + [G[s, j:j + 1] for j in range(n_der)] for s in sets]
    return wdegp(X, yl, len(der), Q, [der] * len(sets), derivative_locations=[[s] * n_der for s in sets],
                 submodel_type="ddegp", rays=R, normalize=normalize, kernel=kernel,
                 kernel_type=kernel_type, smoothness_parameter=2 if kernel == "Matern" else None)


def _set(opt, flag):
    opt.use_structured_gradient = flag
    for o in getattr(opt, "_inner", None) or []:
        o.use_structured_gradient = flag


def _compare(opt, x0, expect_structured=True):
    nll_s, g_s = opt.nll_and_grad(x0)
    g_s2 = opt.nll_grad(x0)
    used = [o._structured for o in (getattr(opt, "_inner", None) or [opt])]
    assert all((u is not None) == expect_structured for u in used)
    _set(opt, False)
    nll_l, g_l = opt.nll_and_grad(x0)
    g_l2 = opt.nll_grad(x0)
    assert nll_s == nll_l
    for a, b in ((g_s, g_l), (g_s2, g_l2)):
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-12 * np.max(np.abs(b)))


SDEGP_CASES = [dict(), dict(kernel="RQ"), dict(kernel="Matern"), dict(normalize=False),
               dict(der=SECOND), dict(kernel="RQ", der=SECOND), dict(partial=True),
               dict(kernel="Matern", partial=True, normalize=False)]


@pytest.mark.parametrize("case", SDEGP_CASES)
@pytest.mark.parametrize("path", ["views", "global"])
def test_sdegp_structured_matches_loop(case, path):
    model = _sdegp(**case)
    if path == "global":
        model.submodel_views = None
    opt = SdegpOptimizer(model)
    assert (opt._inner is None) == (path == "global")
    _compare(opt, _x0(model))


WDEGP_CASES = [dict(), dict(groups="point"), dict(kernel="RQ"), dict(kernel="Matern"),
               dict(normalize=False), dict(der=SECOND), dict(kernel="Matern", groups="point", normalize=False)]


@pytest.mark.parametrize("case", WDEGP_CASES)
def test_wdegp_structured_matches_loop(case):
    model = _wdegp(**case)
    _compare(WdegpOptimizer(model), _x0(model))


@pytest.mark.parametrize("make", [_sdegp, _wdegp])
def test_isotropic_keeps_the_loop(make):
    model = make(kernel_type="isotropic")
    opt = model.optimizer
    opt.nll_and_grad(_x0(model))
    assert all(o._structured is None for o in (getattr(opt, "_inner", None) or [opt]))


@pytest.mark.parametrize("kernel", ["SE", "Matern"])
def test_wdegp_structured_sqdist_matches_fused(kernel):
    """WDEGP's kernel built from the structure matches the fused OTI path (a copy of the differences)."""
    model = _wdegp(kernel=kernel)
    x0 = _x0(model)
    assert model.kernel_factory.difference_structure is not None
    diffs = model.differences_by_dim
    if not hasattr(model.oti.zeros((1, 1)), "set_all_derivs_fast"):
        pytest.skip("OTI module built without set_all_derivs_fast: the fused path is used")
    phi_s = model.kernel_func(diffs, x0[:-1]).get_all_derivs(Q, 2)
    phi_f = model.kernel_func(list(diffs), x0[:-1]).get_all_derivs(Q, 2)
    assert np.all(np.isfinite(phi_s))
    np.testing.assert_allclose(phi_s, phi_f, rtol=1e-12, atol=1e-14 * np.max(np.abs(phi_f)))


def test_sdegp_blocks_keep_the_fused_squared_distance():
    """SDEGP's blocks are small (10-20 points at 10 per group), where the structured squared
    distance is slower than the fused path (2026-12-07, 20D: crossover ~50-60 points); a size
    rule for every model is the next step."""
    model = _sdegp()
    assert all(v.kernel_factory.difference_structure is None for v in model.submodel_views)
