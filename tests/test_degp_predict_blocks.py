"""DEGP predict in blocks of test points, with variances from the diagonal only.

predict splits the test points into blocks sized by utils.PREDICT_MEMORY_BYTES, and computes
variances from the prior variance at one point (the kernels are stationary) instead of the full
test-test covariance. These tests check both against the unblocked, full-covariance results. The models are
well conditioned (noise std 0.1 in normalized units), so rounding stays far below the tolerances;
a mistake in the blocking would show as an O(1) error. With ill-conditioned K the results agree
to rounding relative to the prior variance (checked separately, 2026-12-05: at most 6e-16).
"""
import warnings

import numpy as np
import pytest

import jetgp.utils as utils
from jetgp.full_degp.degp import degp

warnings.filterwarnings("ignore")


def _f(X):
    return np.sin(3 * X[:, 0]) * np.cos(2 * X[:, 1:]).sum(axis=1) + X.sum(axis=1) ** 2


def _grad(X, h=1e-6):
    cols = []
    for k in range(X.shape[1]):
        E = np.zeros_like(X)
        E[:, k] = h
        cols.append((_f(X + E) - _f(X - E)) / (2 * h))
    return np.array(cols).T


def _model(d=2, n=10, n_order=1, kernel="SE", kernel_type="anisotropic", locations=False,
           normalize=True, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, (n, d))
    der_indices = [[[[k, 1]] for k in range(1, d + 1)]]
    if n_order == 2:
        der_indices.append([[[k, 2]] for k in range(1, d + 1)])
    flat = [di for group in der_indices for di in group]
    locs = None
    if locations:
        locs = [sorted(rng.choice(n, n // 2, replace=False).tolist()) for _ in flat]
    G = _grad(X)
    y = [_f(X).reshape(-1, 1)]
    for j, di in enumerate(flat):
        k, p = di[0]
        col = G[:, k - 1] if p == 1 else np.cos(X[:, k - 1])  # any data will do
        rows = locs[j] if locs else list(range(n))
        y.append(col[rows].reshape(-1, 1))
    kw = dict(n_order=n_order, n_bases=d, der_indices=der_indices, normalize=normalize,
              kernel=kernel, kernel_type=kernel_type)
    if locs:
        kw["derivative_locations"] = locs
    if kernel == "Matern":
        kw["smoothness_parameter"] = 2
    m = degp(X, y, **kw)
    lo, hi = np.array(m.bounds).T
    params = lo + np.random.default_rng(seed + 1).uniform(0.3, 0.7, len(lo)) * (hi - lo)
    params[-2:] = 0.0, -1.0  # signal std 1, noise std 0.1 (log10, normalized units)
    X_test = np.random.default_rng(seed + 2).uniform(-1, 1, (23, d))
    return m, params, X_test


CASES = [
    dict(),
    dict(n_order=2),
    dict(d=3, n=14, locations=True),
    dict(normalize=False),
    dict(kernel="Matern"),
    dict(kernel="RQ", kernel_type="isotropic"),
    dict(kernel="SineExp"),
]
PREDICT = [
    dict(),
    dict(return_deriv=True),
    dict(return_deriv=True, derivs_to_predict=[[[2, 1]]]),
]


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("pkw", PREDICT)
def test_blocks_match_one_block(case, pkw, monkeypatch):
    m, params, X_test = _model(**case)
    mean1, var1 = m.predict(X_test, params, calc_cov=True, **pkw)
    monkeypatch.setattr(utils, "PREDICT_MEMORY_BYTES", 1)  # one test point per block
    mean_b, var_b = m.predict(X_test, params, calc_cov=True, **pkw)
    np.testing.assert_allclose(mean_b, mean1, rtol=1e-10, atol=1e-12 * np.max(np.abs(mean1)))
    np.testing.assert_allclose(var_b, var1, rtol=1e-10)
    assert np.array_equal(m.predict(X_test, params, **pkw), mean_b)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("pkw", PREDICT)
def test_diagonal_variance_matches_full_covariance(case, pkw):
    m, params, X_test = _model(**case)
    mean, var = m.predict(X_test, params, calc_cov=True, **pkw)
    mean_f, var_f, cov_f = m.predict(X_test, params, calc_cov=True, return_full_cov=True, **pkw)
    assert np.array_equal(mean, mean_f)
    np.testing.assert_allclose(var, var_f, rtol=1e-10)
    np.testing.assert_allclose(np.abs(np.diag(cov_f)), var_f.ravel(), rtol=1e-12)


def test_order_above_training_order():
    m, params, X_test = _model()
    pkw = dict(return_deriv=True, derivs_to_predict=[[[1, 2]], [[1, 1], [2, 1]]])
    mean, var = m.predict(X_test, params, calc_cov=True, **pkw)
    _, var_f, _ = m.predict(X_test, params, calc_cov=True, return_full_cov=True, **pkw)
    assert mean.shape == var.shape == (3, X_test.shape[0])
    np.testing.assert_allclose(var, var_f, rtol=1e-10)


def test_full_cov_requires_calc_cov():
    m, params, X_test = _model()
    with pytest.raises(ValueError, match="requires calc_cov"):
        m.predict(X_test, params, return_full_cov=True)


def test_block_size():
    # Morris 20D, n = 200, second-order OTI module: about 9.3 MB per test point.
    assert utils.n_oti_coefficients(20, 2) == 231
    assert utils.predict_block_size(200, 231, 20, 4200, 1, budget=2 ** 28) == 28
    assert utils.predict_block_size(200, 231, 20, 4200, 1, budget=1) == 1
    assert utils.predict_block_size(10, 6, 2, 30, 3, budget=2 ** 28) == 2 ** 28 // 4800
    assert utils.diag_block_size(231, 20, 21, budget=2 ** 28) == 73  # 49,728 bytes per pair
