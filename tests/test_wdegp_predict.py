"""WDEGP weighted-mode predict: blocks of test points, and units of derivative variances."""
import warnings

import numpy as np
import pytest

import jetgp.utils as utils
from jetgp.wdegp.wdegp import wdegp

warnings.filterwarnings("ignore")


def _f(X):
    return np.sin(3 * X[:, 0]) * np.cos(2 * X[:, 1:]).sum(axis=1) + X.sum(axis=1) ** 2


def _grad(X, h=1e-6):
    eye = np.eye(X.shape[1])
    return np.array([(_f(X + h * eye[k]) - _f(X - h * eye[k])) / (2 * h)
                     for k in range(X.shape[1])]).T


def _degp_submodels(X, G, groups, normalize=True, y=None):
    d = X.shape[1]
    y = _f(X).reshape(-1, 1) if y is None else y
    der = utils.gen_OTI_indices(d, 1)
    return wdegp(X, [[y] + [G[g, j:j + 1] for j in range(d)] for g in groups], 1, d,
                 [der] * len(groups), derivative_locations=[[g for _ in range(d)] for g in groups],
                 normalize=normalize)


def _params(m, seed=1):
    lo, hi = np.array(m.bounds).T
    p = lo + np.random.default_rng(seed).uniform(0.3, 0.7, len(lo)) * (hi - lo)
    p[-2:] = 0.0, -1.0  # signal std 1, noise std 0.1 (log10, normalized units)
    return p


def _setup(groups=None, normalize=True):
    X = np.random.default_rng(2).uniform(-1, 1, (12, 2))
    groups = groups or [list(range(0, 4)), list(range(4, 8)), list(range(8, 12))]
    m = _degp_submodels(X, _grad(X), groups, normalize)
    return m, _params(m), np.random.default_rng(3).uniform(-1, 1, (19, 2))


@pytest.mark.parametrize("groups", [None, [[i] for i in range(12)], [list(range(12))]])
@pytest.mark.parametrize("return_deriv", [False, True])
def test_blocks_match_one_block(groups, return_deriv, monkeypatch):
    m, p, X_test = _setup(groups)
    mean1, var1 = m.predict(X_test, p, calc_cov=True, return_deriv=return_deriv)
    monkeypatch.setattr(utils, "PREDICT_MEMORY_BYTES", 1)  # one test point per block
    mean_b, var_b = m.predict(X_test, p, calc_cov=True, return_deriv=return_deriv)
    np.testing.assert_allclose(mean_b, mean1, rtol=1e-10, atol=1e-12 * np.max(np.abs(mean1)))
    np.testing.assert_allclose(var_b, var1, rtol=1e-10)


def test_submodels_match_one_block(monkeypatch):
    m, p, X_test = _setup()
    out1 = m.predict(X_test, p, calc_cov=True, return_submodels=True)
    monkeypatch.setattr(utils, "PREDICT_MEMORY_BYTES", 1)
    out_b = m.predict(X_test, p, calc_cov=True, return_submodels=True)
    for a, b in zip(out1[2] + out1[3], out_b[2] + out_b[3]):
        np.testing.assert_allclose(b, a, rtol=1e-10, atol=1e-12 * np.max(np.abs(a)))


def test_each_point_alone():
    m, p, X_test = _setup()
    mean, var = m.predict(X_test, p, calc_cov=True, return_deriv=True)
    for j in (0, 7, X_test.shape[0] - 1):
        mean_j, var_j = m.predict(X_test[j:j + 1], p, calc_cov=True, return_deriv=True)
        np.testing.assert_allclose(mean_j[:, 0], mean[:, j], rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(var_j[:, 0], var[:, j], rtol=1e-10)


def test_derivative_units():
    """x -> a x: derivative means scale by 1/a and derivative variances by 1/a**2.

    With normalization the scaled problem is identical in normalized units, so this holds
    exactly up to rounding (the units-invariance check from the DEGP noise fix, #16).
    """
    a = 3.0
    X = np.random.default_rng(2).uniform(-1, 1, (12, 2))
    G = _grad(X)
    groups = [list(range(0, 6)), list(range(6, 12))]
    m1 = _degp_submodels(X, G, groups)
    m2 = _degp_submodels(a * X, G / a, groups, y=_f(X).reshape(-1, 1))  # g(x) = f(x / a)
    p = _params(m1)
    X_test = np.random.default_rng(3).uniform(-1, 1, (9, 2))
    mean1, var1 = m1.predict(X_test, p, calc_cov=True, return_deriv=True)
    mean2, var2 = m2.predict(a * X_test, p, calc_cov=True, return_deriv=True)
    np.testing.assert_allclose(mean2[0], mean1[0], rtol=1e-8)
    np.testing.assert_allclose(mean2[1:], mean1[1:] / a, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(var2[0], var1[0], rtol=1e-8)
    np.testing.assert_allclose(var2[1:], var1[1:] / a ** 2, rtol=1e-8)
