"""GDDEGP places ray type t at the points of derivative_locations[t - 1]; a derivative along ray
type t listed at another point got no ray, silently (2026-12-08): its covariance row was ~0, the
NLL 1,010,809 instead of 21,589 (DEGP twin), and training shrank the length scales up to ~500x.
Such input is now refused at construction (GDDEGP, so also SDEGP 'gddegp'; WDEGP 'gddegp').
"""
import warnings

import numpy as np
import pytest

from jetgp.full_degp.degp import degp
from jetgp.full_gddegp.gddegp import gddegp
from jetgp.threads import limit_blas_threads
from jetgp.wdegp.wdegp import wdegp

warnings.filterwarnings("ignore")

N, D = 8, 2
E1, E2 = np.array([[1.0], [0.0]]), np.array([[0.0], [1.0]])
SECOND = [[[[1, 1]]], [[[1, 2]]]]                         # D_r f and D_r^2 f, one ray type


def _data(seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, (N, D))
    return rng, X, (np.sin(3 * X[:, 0]) + np.cos(2 * X[:, 1])).reshape(-1, 1)


def test_second_derivatives_where_the_ray_is_placed_match_degp():
    rng, X, y = _data()
    A, B = [0, 1, 2, 3], [2, 3]
    ys = [y, rng.normal(size=(len(A), 1)), rng.normal(size=(len(B), 1))]
    kw = dict(derivative_locations=[A, B], normalize=False, kernel="SE", kernel_type="anisotropic")
    g = gddegp(X, ys, 2, [np.tile(E1, (1, len(A)))], SECOND, **kw)
    m = degp(X, ys, 2, D, SECOND, **kw)
    p = np.array([0.0, 0.0, 0.0, -3.0])
    with limit_blas_threads():
        np.testing.assert_allclose(g.optimizer.nll_wrapper(p), m.optimizer.nll_wrapper(p), rtol=1e-10)


def test_second_derivatives_outside_the_ray_are_refused():
    rng, X, y = _data()
    A, B = [0, 1, 2, 3], [2, 3, 4, 5]
    ys = [y, rng.normal(size=(len(A), 1)), rng.normal(size=(len(B), 1))]
    with pytest.raises(ValueError, match=r"derivative 1 \(\[\[1, 2\]\]\) is listed at points \[4, 5\] "
                                         r"where ray type 1 is not placed"):
        gddegp(X, ys, 2, [np.tile(E1, (1, len(A)))], SECOND, derivative_locations=[A, B],
               normalize=False)


def test_first_order_specs_out_of_order_are_refused():
    """Derivative 0 along ray type 2, at points where ray type 2 (placed by derivative 1) is not."""
    rng, X, y = _data()
    A, B = [0, 1, 2], [3, 4, 5]
    ys = [y, rng.normal(size=(len(A), 1)), rng.normal(size=(len(B), 1))]
    with pytest.raises(ValueError, match="ray type 2 is not placed"):
        gddegp(X, ys, 1, [np.tile(E1, (1, len(A))), np.tile(E2, (1, len(B)))],
               [[[[2, 1]], [[1, 1]]]], derivative_locations=[A, B], normalize=False)
    # the usual layout (derivative t along ray type t) is fine whatever the point sets
    gddegp(X, ys, 1, [np.tile(E1, (1, len(A))), np.tile(E2, (1, len(B)))],
           [[[[1, 1]], [[2, 1]]]], derivative_locations=[A, B], normalize=False)


def test_wdegp_gddegp_refuses_per_submodel():
    rng, X, y = _data()
    groups = [[0, 1, 2, 3], [4, 5, 6, 7]]
    ok_b = [[4, 5, 6, 7], [6, 7]]
    bad_b = [[4, 5], [4, 5, 6, 7]]                         # second derivatives at 6, 7: no ray
    for locs_b, fails in [(ok_b, False), (bad_b, True)]:
        y_sub = [[y, rng.normal(size=(4, 1)), rng.normal(size=(2, 1))],
                 [y, rng.normal(size=(len(locs_b[0]), 1)), rng.normal(size=(len(locs_b[1]), 1))]]
        kw = dict(derivative_locations=[[groups[0], groups[0][2:]], locs_b], submodel_type="gddegp",
                  rays_list=[[np.tile(E1, (1, 4))], [np.tile(E1, (1, len(locs_b[0])))]],
                  normalize=False)
        if fails:
            with pytest.raises(ValueError, match="submodel 1: derivative 1"):
                wdegp(X, y_sub, 2, 1, [SECOND] * 2, **kw)
        else:
            wdegp(X, y_sub, 2, 1, [SECOND] * 2, **kw)


def test_sdegp_gddegp_refuses_on_global_points():
    from jetgp.sdegp.sdegp import sdegp
    rng = np.random.default_rng(0)
    n = 12
    X = rng.uniform(0, 1, (n, D))
    y = (np.sin(3 * X[:, 0]) + np.cos(2 * X[:, 1])).reshape(-1, 1)
    r = np.array([[0.6], [0.8]])
    A, B = list(range(0, 8)), list(range(4, 12))          # second derivatives at 8-11: no ray
    with pytest.raises(ValueError, match=r"listed at points \[8, 9, 10, 11\]"):
        sdegp(X, [y, rng.normal(size=(len(A), 1)), rng.normal(size=(len(B), 1))], n_order=2, m=4,
              submodel_type="gddegp", rays_list=[np.tile(r, (1, len(A)))],
              der_indices=SECOND, derivative_locations=[A, B], normalize=False)
