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


def _model(d=4, n=14, q=2, n_order=1, partial=False, normalize=True, kernel_type="anisotropic",
           kernel="SE"):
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
    kw = dict(smoothness_parameter=2) if kernel == "Matern" else {}
    m = gddegp(X, y, n_order, rays, der_indices, derivative_locations=locs, normalize=normalize,
               kernel=kernel, kernel_type=kernel_type, **kw)
    lo, hi = np.array(m.bounds).T
    x0 = lo + np.random.default_rng(5).uniform(0.3, 0.7, len(lo)) * (hi - lo)
    x0[-2:] = 0.0, -1.0
    return m, x0


CASES = [dict(), dict(q=1), dict(q=3, d=3), dict(partial=True), dict(normalize=False),
         dict(kernel_type="isotropic"), dict(n_order=2, q=1, d=3, n=10),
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
    a, b = sq.get_all_derivs(m.n_bases, order), ref.get_all_derivs(m.n_bases, order)
    np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-14 * np.max(np.abs(b)))
    phi_s = m.kernel_func(diffs, x0[:-1]).get_all_derivs(m.n_bases, order)
    phi_f = m.kernel_func(list(diffs), x0[:-1]).get_all_derivs(m.n_bases, order)  # a copy: no structure
    np.testing.assert_allclose(phi_s, phi_f, rtol=1e-12, atol=1e-14 * np.max(np.abs(phi_f)))


@pytest.mark.parametrize("kernel", ["SE", "Matern", "RQ"])
def test_coincident_points_exact(kernel):
    """Real and first-order parts are exactly zero where points coincide (the diagonal), as with
    the difference arrays: Matern's square root is singular there, and rounding residue of
    ~1e-16 broke its derivative covariances (GDDEGP unit tests, 2026-12-05)."""
    m, x0 = _model(kernel=kernel)
    D = m.difference_structure.sqdist_derivs(np.random.default_rng(2).uniform(-2.0, -0.1, 4))
    for k in range(1 + m.n_bases):
        assert np.all(np.diag(D[k]) == 0.0)
    sq = m.oti.zeros(m.differences_by_dim[0].shape)
    if not hasattr(sq, "set_all_derivs_fast"):
        pytest.skip("OTI module built without set_all_derivs_fast")
    phi_s = m.kernel_func(m.differences_by_dim, x0[:-1]).get_all_derivs(m.n_bases, 2)
    phi_f = m.kernel_func(list(m.differences_by_dim), x0[:-1]).get_all_derivs(m.n_bases, 2)
    assert np.all(np.isfinite(phi_s))
    np.testing.assert_allclose(phi_s, phi_f, rtol=1e-10, atol=1e-12 * np.max(np.abs(phi_f)))


def _structures(n=60, d=5):
    """A per-point (GDDEGP) and a global-ray (DDEGP) TrainingStructure on data with a duplicated point."""
    from jetgp.full_gddegp.structured import TrainingStructure
    rng = np.random.default_rng(8)
    X = rng.standard_normal((n, d))
    X[11] = X[4]
    R = rng.standard_normal((d, 2))
    per_point = TrainingStructure(X, [rng.standard_normal((d, n)) for _ in range(2)], [list(range(n))] * 2, 4)
    return X, {"per-point": per_point, "global": TrainingStructure.for_global_rays(X, R)}


def test_training_structure_stores_no_pairwise_arrays():
    """Only O(n d) arrays are kept (2026-12-07: the n x n x d differences took 320 MB at n = 1000, 20D)."""
    X, structures = _structures()
    n = len(X)
    for ts in structures.values():
        sizes = [a.size for a in vars(ts).values() if isinstance(a, np.ndarray)]
        sizes += [E.size for E, _ in ts.eps if E.base is None]
        assert max(sizes) < n * n


def test_orders_0_and_1_match_the_pairwise_formula_and_vanish_at_duplicates():
    X, structures = _structures()
    w = np.random.default_rng(9).uniform(0.2, 3.0, X.shape[1])
    delta = X[:, None, :] - X[None, :, :]
    for name, ts in structures.items():
        D = ts.sqdist_derivs(w)
        np.testing.assert_allclose(D[0], (delta * delta) @ w, rtol=1e-14, atol=1e-14)
        for m, k in zip(ts.multis, ts.slots):
            if len(m) != 1 or m[0] not in ts.active:
                continue
            E, side = ts.eps[m[0]]
            prod = np.matmul(delta, (2 * (E * w))[:, :, None])[:, :, 0]
            np.testing.assert_allclose(D[k], prod if side == 'i' else -prod.T, rtol=1e-13,
                                       atol=1e-14 * np.abs(prod).max(), err_msg=name)
        first = [k for m, k in zip(ts.multis, ts.slots) if len(m) == 1 and m[0] in ts.active]
        for k in [0] + first:
            assert np.all(np.diag(D[k]) == 0.0) and D[k][4, 11] == 0.0 and D[k][11, 4] == 0.0, name
