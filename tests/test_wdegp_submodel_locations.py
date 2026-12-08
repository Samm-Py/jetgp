"""WDEGP derivative locations (2026-12-08): no overlap across submodels; points without derivatives.

Each submodel's prediction weight is the sum of the interpolation (kriging) weights of its
derivative points, and those weights sum to one over all training points. So a point's
derivatives must belong to one submodel (a shared point counted twice: predictions there doubled;
'gddegp' also added its ray twice), and a point without derivatives shares its weight equally
among the submodels (before, its weight was dropped: test RMSE ~100 on a function of size ~3).
"""
import warnings

import numpy as np
import pytest

from jetgp.wdegp.wdegp import wdegp

warnings.filterwarnings("ignore")

D = 2
FIRST = [[[[1, 1]], [[2, 1]]]]
P = np.array([0.0, 0.0, 0.0, -6.0])


def _f(X):
    return np.sin(3 * X[:, 0]) + np.cos(2 * X[:, 1]) + 3.0


def _grad(X):
    return np.c_[3 * np.cos(3 * X[:, 0]), -2 * np.sin(2 * X[:, 1])]


def _model(X, groups, shift=0.0, **kw):
    G = _grad(X)
    y = [[_f(X).reshape(-1, 1) + shift, G[g, :1], G[g, 1:]] for g in groups]
    return wdegp(X, y, 1, D, [FIRST] * len(groups), derivative_locations=[[g, g] for g in groups],
                 kernel="SE", kernel_type="anisotropic", **kw)


@pytest.mark.parametrize("submodel_type", ["degp", "ddegp", "gddegp"])
def test_overlapping_locations_raise(submodel_type):
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (10, D))
    groups = [[0, 1, 2, 3], [3, 4, 5, 6, 7, 8, 9]]           # point 3 in both
    kw = {}
    if submodel_type == "ddegp":
        kw["rays"] = np.eye(D)
    if submodel_type == "gddegp":                           # same rays: still refused
        kw["rays_list"] = [[np.tile(np.eye(D)[:, [j]], (1, len(g))) for j in range(D)]
                           for g in groups]
    with pytest.raises(ValueError, match="point 3 in submodels \\[0, 1\\]"):
        _model(X, groups, submodel_type=submodel_type, **kw)


@pytest.mark.parametrize("groups", [[list(range(0, 8)), list(range(8, 16))],
                                    [list(range(0, 12)), list(range(12, 16))],
                                    [list(range(0, 16))]],
                         ids=["two", "uneven", "single"])
def test_points_without_derivatives(groups):
    """8 of 24 points have no derivatives. The submodel weights sum to one: shifting the data by
    c shifts every prediction by c. At those points the prediction interpolates f."""
    rng = np.random.default_rng(1)
    X = rng.uniform(0, 1, (24, D))
    Xt = rng.uniform(0, 1, (200, D))
    m = _model(X, groups)
    shifted = _model(X, groups, shift=10.0)
    np.testing.assert_allclose(np.ravel(shifted.predict(Xt, P)) - np.ravel(m.predict(Xt, P)),
                               10.0, rtol=1e-8)
    np.testing.assert_allclose(np.ravel(m.predict(X[16:], P)), _f(X[16:]), rtol=1e-6)


def test_partition_weights_sum_to_one():
    """Every point with derivatives in exactly one submodel (the usual case): unchanged, and the
    same shift property holds."""
    rng = np.random.default_rng(2)
    X = rng.uniform(0, 1, (12, D))
    Xt = rng.uniform(0, 1, (100, D))
    groups = [list(range(0, 12, 3)), list(range(1, 12, 3)), list(range(2, 12, 3))]
    m, shifted = _model(X, groups), _model(X, groups, shift=-4.0)
    np.testing.assert_allclose(np.ravel(shifted.predict(Xt, P)) - np.ravel(m.predict(Xt, P)),
                               -4.0, rtol=1e-8)
