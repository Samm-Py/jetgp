"""predict in blocks for sparse DEGP, DDEGP, sparse DDEGP, GDDEGP and sparse GDDEGP.

Each model splits test points into blocks (utils.predict_in_blocks) and computes variances from
the diagonal of the test covariance only: at one point, or in sub-blocks when GDDEGP's
per-point rays differ (test_constant_prior). Checked here: one point per block
matches one block; each test point's variance matches predicting that point alone (which also
checks that per-point rays in GDDEGP get their own prior variance); GDDEGP's diagonal variances
match its full-covariance path; with cho_factor forced to fail, the LU fallback matches the
Cholesky results (all six models, DEGP included). Models are well conditioned (signal std 1, noise std 0.1), so a
mistake in the blocking shows as an O(1) error while rounding stays far below the tolerances.
"""
import warnings

import numpy as np
import pytest

import jetgp.utils as utils
from jetgp.full_ddegp.ddegp import ddegp
from jetgp.full_ddegp_sparse.ddegp import ddegp as ddegp_sparse
from jetgp.full_degp_sparse.degp import degp as degp_sparse
from jetgp.full_gddegp.gddegp import gddegp
from jetgp.full_gddegp_sparse.gddegp import gddegp as gddegp_sparse

warnings.filterwarnings("ignore")


def _f(X):
    return np.sin(3 * X[:, 0]) * np.cos(2 * X[:, 1:]).sum(axis=1) + X.sum(axis=1) ** 2


def _grad(X, h=1e-6):
    eye = np.eye(X.shape[1])
    return np.array([(_f(X + h * eye[k]) - _f(X - h * eye[k])) / (2 * h)
                     for k in range(X.shape[1])]).T


def _params(m, seed):
    lo, hi = np.array(m.bounds).T
    p = lo + np.random.default_rng(seed).uniform(0.3, 0.7, len(lo)) * (hi - lo)
    p[-2:] = 0.0, -1.0  # signal std 1, noise std 0.1 (log10, normalized units)
    return p


def _degp_sparse(normalize=True, kernel="SE"):
    d, n = 3, 16
    X = np.random.default_rng(1).uniform(-1, 1, (n, d))
    G = _grad(X)
    locs = [sorted(np.random.default_rng(2 + k).choice(n, n // 2, replace=False).tolist())
            for k in range(d)]
    y = [_f(X).reshape(-1, 1)] + [G[locs[k], k].reshape(-1, 1) for k in range(d)]
    m = degp_sparse(X, y, 1, d, [[[[k, 1]] for k in range(1, d + 1)]],
                    derivative_locations=locs, normalize=normalize, kernel=kernel)
    return m, _params(m, 3), np.random.default_rng(4).uniform(-1, 1, (17, d)), {}


def _ddegp(cls, normalize=True, kernel="SE"):
    d, n = 3, 16
    X = np.random.default_rng(5).uniform(-1, 1, (n, d))
    R = np.linalg.qr(np.random.default_rng(6).standard_normal((d, 2)))[0]
    D = _grad(X) @ R
    locs = [sorted(np.random.default_rng(7 + k).choice(n, n // 2, replace=False).tolist())
            for k in range(2)]
    y = [_f(X).reshape(-1, 1)] + [D[locs[k], k].reshape(-1, 1) for k in range(2)]
    kw = dict(smoothness_parameter=2) if kernel == "Matern" else {}
    m = cls(X, y, 1, [[[[1, 1]], [[2, 1]]]], R, derivative_locations=locs,
            normalize=normalize, kernel=kernel, **kw)
    return m, _params(m, 8), np.random.default_rng(9).uniform(-1, 1, (17, d)), {}


def _gddegp(cls, normalize=True, kernel="SE"):
    d, n, n_test = 3, 16, 17
    X = np.random.default_rng(10).uniform(-1, 1, (n, d))
    G = _grad(X)
    R = G.T / np.linalg.norm(G, axis=1)  # gradient-aligned rays, one per point
    y = [_f(X).reshape(-1, 1), np.sum(G.T * R, axis=0).reshape(-1, 1)]
    kw = dict(smoothness_parameter=2) if kernel == "Matern" else {}
    m = cls(X, y, 1, [R], [[[[1, 1]]]], derivative_locations=[list(range(n))],
            normalize=normalize, kernel=kernel, **kw)
    R_test = np.random.default_rng(13).standard_normal((d, n_test))
    R_test /= np.linalg.norm(R_test, axis=0)
    return m, _params(m, 11), np.random.default_rng(12).uniform(-1, 1, (n_test, d)), {"rays": R_test}


BUILDERS = {
    "degp_sparse": lambda **kw: _degp_sparse(**kw),
    "ddegp": lambda **kw: _ddegp(ddegp, **kw),
    "ddegp_sparse": lambda **kw: _ddegp(ddegp_sparse, **kw),
    "gddegp": lambda **kw: _gddegp(gddegp, **kw),
    "gddegp_sparse": lambda **kw: _gddegp(gddegp_sparse, **kw),
}
VARIANTS = [dict(), dict(normalize=False), dict(kernel="Matern")]


def _predict(m, p, X, extra, rows=slice(None), **kw):
    if kw.get("return_deriv") and "rays" in extra:
        kw["rays_predict"] = [extra["rays"][:, rows]]
    return m.predict(X[rows], p, **kw)


@pytest.mark.parametrize("name", list(BUILDERS))
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("return_deriv", [False, True])
def test_blocks_match_one_block(name, variant, return_deriv, monkeypatch):
    if name == "degp_sparse" and variant.get("kernel") == "Matern":
        pytest.skip("covered by the SE and unnormalized cases")
    m, p, X, extra = BUILDERS[name](**variant)
    mean1, var1 = _predict(m, p, X, extra, calc_cov=True, return_deriv=return_deriv)
    monkeypatch.setattr(utils, "PREDICT_MEMORY_BYTES", 1)  # one test point per block
    mean_b, var_b = _predict(m, p, X, extra, calc_cov=True, return_deriv=return_deriv)
    np.testing.assert_allclose(mean_b, mean1, rtol=1e-10, atol=1e-12 * np.max(np.abs(mean1)))
    np.testing.assert_allclose(var_b, var1, rtol=1e-10)
    assert np.array_equal(_predict(m, p, X, extra, return_deriv=return_deriv), mean_b)


@pytest.mark.parametrize("name", list(BUILDERS))
@pytest.mark.parametrize("return_deriv", [False, True])
def test_each_point_alone(name, return_deriv):
    m, p, X, extra = BUILDERS[name]()
    mean, var = _predict(m, p, X, extra, calc_cov=True, return_deriv=return_deriv)
    for j in (0, 5, X.shape[0] - 1):
        rows = slice(j, j + 1)
        mean_j, var_j = _predict(m, p, X, extra, rows=rows, calc_cov=True,
                                 return_deriv=return_deriv)
        np.testing.assert_allclose(mean_j[:, 0], mean[:, j], rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(var_j[:, 0], var[:, j], rtol=1e-10)


@pytest.mark.parametrize("variant", VARIANTS)
def test_gddegp_diagonal_matches_full_covariance(variant):
    m, p, X, extra = _gddegp(gddegp, **variant)
    kw = dict(rays_predict=[extra["rays"]], calc_cov=True, return_deriv=True)
    mean, var = m.predict(X, p, **kw)
    mean_f, var_f, cov_f = m.predict(X, p, return_full_cov=True, **kw)
    assert np.array_equal(mean, mean_f)
    np.testing.assert_allclose(var, var_f, rtol=1e-10)
    # Per-point rays: the derivative prior variance differs between test points.
    prior = np.diag(m.predict(X + 1e3, p, return_full_cov=True, **kw)[2])
    assert np.ptp(prior[X.shape[0]:]) > 1e-3 * np.max(prior)


def _degp(normalize=True, kernel="SE"):
    from jetgp.full_degp.degp import degp
    d, n = 3, 16
    X = np.random.default_rng(14).uniform(-1, 1, (n, d))
    G = _grad(X)
    y = [_f(X).reshape(-1, 1)] + [G[:, k].reshape(-1, 1) for k in range(d)]
    m = degp(X, y, n_order=1, n_bases=d, der_indices=[[[[k, 1]] for k in range(1, d + 1)]],
             normalize=normalize, kernel=kernel)
    return m, _params(m, 15), np.random.default_rng(16).uniform(-1, 1, (17, d)), {}


FALLBACK = {
    "jetgp.full_degp.degp": _degp,
    "jetgp.full_degp_sparse.degp": BUILDERS["degp_sparse"],
    "jetgp.full_ddegp.ddegp": BUILDERS["ddegp"],
    "jetgp.full_ddegp_sparse.ddegp": BUILDERS["ddegp_sparse"],
    "jetgp.full_gddegp.gddegp": BUILDERS["gddegp"],
    "jetgp.full_gddegp_sparse.gddegp": BUILDERS["gddegp_sparse"],
}


@pytest.mark.parametrize("module", list(FALLBACK))
@pytest.mark.parametrize("return_deriv", [False, True])
def test_fallback_matches_cholesky(module, return_deriv):
    """When cho_factor fails, the LU fallback gives the same mean and variances."""
    from unittest.mock import patch
    from numpy.linalg import LinAlgError
    m, p, X, extra = FALLBACK[module]()
    # Fallback first: the sparse models cache a successful factorization for later calls.
    with patch(f"{module}.cho_factor", side_effect=LinAlgError("mocked")):
        mean_f, var_f = _predict(m, p, X, extra, calc_cov=True, return_deriv=return_deriv)
    mean, var = _predict(m, p, X, extra, calc_cov=True, return_deriv=return_deriv)
    np.testing.assert_allclose(mean_f, mean, rtol=1e-9, atol=1e-11 * np.max(np.abs(mean)))
    np.testing.assert_allclose(var_f, var, rtol=1e-9)
