"""DDEGP: length-scale gradients and training squared distance from the structure of the differences.

DDEGP is GDDEGP's structure with global rays (one OTI basis per ray, the same ray at every point,
first point only; jetgp.full_gddegp.structured, ``for_global_rays``). The structured terms must
match the per-dimension OTI loop they replace (SE, RQ, Matern; isotropic or anisotropic; any
number of rays; first and second order; partial derivative coverage), and DDEGP must equal
GDDEGP given the same ray at every point.
"""
import warnings

import numpy as np
import pytest

from jetgp.full_ddegp.ddegp import ddegp
from jetgp.full_ddegp.optimizer import Optimizer
from jetgp.full_gddegp.gddegp import gddegp
from jetgp.full_gddegp.structured import StructuredGradient, _slot

warnings.filterwarnings("ignore")


def _f(X):
    return np.sin(3 * X[:, 0]) * np.cos(2 * X[:, 1:]).sum(axis=1) + X.sum(axis=1) ** 2


def _grad(X, h=1e-6):
    eye = np.eye(X.shape[1])
    return np.array([(_f(X + h * eye[k]) - _f(X - h * eye[k])) / (2 * h)
                     for k in range(X.shape[1])]).T


def _data(d=4, n=14, q=2, n_order=1, partial=False):
    rng = np.random.default_rng(q + 10 * n_order)
    X = rng.uniform(-1, 1, (n, d))
    G = _grad(X)
    R = rng.standard_normal((d, q))
    R /= np.linalg.norm(R, axis=0)
    locs = [sorted(rng.choice(n, n - 4, replace=False).tolist()) if partial else list(range(n))
            for _ in range(q)]
    y = [_f(X).reshape(-1, 1)] + [(G[locs[p]] @ R[:, p]).reshape(-1, 1) for p in range(q)]
    der_indices = [[[[p + 1, 1]] for p in range(q)]]
    if n_order == 2:  # second directional derivatives, any data will do
        der_indices.append([[[p + 1, 2]] for p in range(q)])
        y += [np.cos(X[locs[p], 0]).reshape(-1, 1) for p in range(q)]
        locs = locs + locs
    return X, y, R, der_indices, locs


def _model(d=4, n=14, q=2, n_order=1, partial=False, normalize=True, kernel_type="anisotropic",
           kernel="SE"):
    X, y, R, der_indices, locs = _data(d, n, q, n_order, partial)
    kw = dict(smoothness_parameter=2) if kernel == "Matern" else {}
    m = ddegp(X, y, n_order, der_indices, R, derivative_locations=locs, normalize=normalize,
              kernel=kernel, kernel_type=kernel_type, **kw)
    lo, hi = np.array(m.bounds).T
    x0 = lo + np.random.default_rng(5).uniform(0.3, 0.7, len(lo)) * (hi - lo)
    x0[-2:] = 0.0, -1.0
    return m, x0


CASES = [dict(), dict(q=1), dict(q=3, d=3), dict(partial=True), dict(normalize=False),
         dict(kernel_type="isotropic"), dict(n_order=2, q=1, d=3, n=10), dict(n_order=2, q=2, d=3, n=10),
         dict(kernel="RQ"), dict(kernel="RQ", kernel_type="isotropic"), dict(kernel="RQ", partial=True),
         dict(kernel="Matern"), dict(kernel="Matern", kernel_type="isotropic"),
         dict(kernel="Matern", partial=True, normalize=False)]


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


@pytest.mark.parametrize("case", [dict(), dict(kernel="RQ", partial=True),
                                  dict(kernel="Matern", kernel_type="isotropic"),
                                  dict(n_order=2, q=1, d=3, n=10)])   # q = 2 needs GDDEGP's onumm8n4
def test_equals_gddegp_with_the_same_ray_at_every_point(case):
    kernel = case.get("kernel", "SE")
    kw = dict(kernel=kernel, kernel_type=case.get("kernel_type", "anisotropic"),
              smoothness_parameter=2 if kernel == "Matern" else None)
    X, y, R, der_indices, locs = _data(**{k: v for k, v in case.items() if k in ("d", "n", "q", "n_order", "partial")})
    q = R.shape[1]
    a = ddegp(X, y, len(der_indices), der_indices, R, derivative_locations=locs, **kw)
    rays_list = [np.tile(R[:, [p % q]], (1, len(loc))) for p, loc in enumerate(locs[:q])]
    b = gddegp(X, y, len(der_indices), rays_list, der_indices, derivative_locations=locs, **kw)
    lo, hi = np.array(a.bounds).T
    x0 = lo + np.random.default_rng(5).uniform(0.3, 0.7, len(lo)) * (hi - lo)
    x0[-2:] = 0.0, -1.0
    (na, ga), (nb, gb) = a.optimizer.nll_and_grad(x0), b.optimizer.nll_and_grad(x0)
    assert na == pytest.approx(nb, rel=1e-12)
    np.testing.assert_allclose(ga, gb, rtol=1e-9, atol=1e-11 * np.max(np.abs(gb)))


def test_basis_layout_matches_differences():
    """eps for global rays equals the OTI coefficients DDEGP's differences actually carry."""
    m, x0 = _model(q=3, d=4)
    sg = StructuredGradient.for_global_rays(m.x_train, m.rays, 3, 2)
    for k, diff in enumerate(m.differences_by_dim):
        D1 = diff.get_all_derivs(3, 1)
        np.testing.assert_allclose(D1[0], m.x_train[:, k][:, None] - m.x_train[:, k][None, :])
        for a in range(3):
            E, side = sg.eps[a]
            assert side == 'i'
            np.testing.assert_allclose(D1[_slot((a,), 3)], np.broadcast_to(E[:, k][:, None], D1[0].shape))
            np.testing.assert_array_equal(E[:, k], m.rays[k, a])


@pytest.mark.parametrize("case", CASES)
def test_structured_sqdist_matches_fused(case):
    """sum_k w_k diff_k**2 and the kernel built from it match the fused OTI path."""
    m, x0 = _model(**case)
    diffs = m.differences_by_dim
    assert m.kernel_factory.difference_structure is m.difference_structure is not None
    sq = m.oti.zeros(diffs[0].shape)
    if not hasattr(sq, "set_all_derivs_fast"):
        pytest.skip("OTI module built without set_all_derivs_fast: the fused path is used")
    order = 2 * m.n_order
    w = np.random.default_rng(1).uniform(0.2, 3.0, len(diffs))
    m.difference_structure.write_sqdist(w, sq)
    ref = m.oti.zeros(diffs[0].shape)
    ref.fused_sqdist_linear(diffs, w)
    a, b = sq.get_all_derivs(m.n_rays, order), ref.get_all_derivs(m.n_rays, order)
    np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-14 * np.max(np.abs(b)))
    phi_s = m.kernel_func(diffs, x0[:-1]).get_all_derivs(m.n_rays, order)
    phi_f = m.kernel_func(list(diffs), x0[:-1]).get_all_derivs(m.n_rays, order)  # a copy: no structure
    np.testing.assert_allclose(phi_s, phi_f, rtol=1e-12, atol=1e-14 * np.max(np.abs(phi_f)))


@pytest.mark.parametrize("kernel", ["SE", "Matern", "RQ"])
def test_coincident_points_exact(kernel):
    """Real and first-order parts of the squared distance are exactly zero on the diagonal
    (coincident points), as with the difference arrays: Matern's square root is singular there."""
    m, x0 = _model(kernel=kernel)
    D = m.difference_structure.sqdist_derivs(np.random.default_rng(2).uniform(0.1, 2.0, 4))
    for k in range(1 + m.n_rays):
        assert np.all(np.diag(D[k]) == 0.0)
    sq = m.oti.zeros(m.differences_by_dim[0].shape)
    if not hasattr(sq, "set_all_derivs_fast"):
        pytest.skip("OTI module built without set_all_derivs_fast")
    phi_s = m.kernel_func(m.differences_by_dim, x0[:-1]).get_all_derivs(m.n_rays, 2)
    phi_f = m.kernel_func(list(m.differences_by_dim), x0[:-1]).get_all_derivs(m.n_rays, 2)
    assert np.all(np.isfinite(phi_s))
    np.testing.assert_allclose(phi_s, phi_f, rtol=1e-10, atol=1e-12 * np.max(np.abs(phi_f)))
