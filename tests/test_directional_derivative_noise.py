"""Noise on directional derivatives scales like the derivative (GDDEGP, DDEGP, SDEGP, WDEGP; 2026-12-08).

The noise hyperparameter is the noise of a value, and of a derivative along unit directions in
the model's inputs (scaled by the training spread when normalize=True): a derivative along
rays r_t of orders a_t has noise sigma_n^2 * prod_t |r_t|^(2 a_t). Before, every row got
sigma_n^2 whatever its rays, so GDDEGP on coordinate-axis rays disagreed with DEGP on the same
data (variances by 31-83% at noise std 1e-2 to 1e-1) and its posterior changed with the units
of the inputs (variances by 3-8x).
"""
import warnings

import numpy as np
import pytest

from jetgp.full_ddegp.ddegp import ddegp
from jetgp.full_degp.degp import degp
from jetgp.full_gddegp.gddegp import gddegp
from jetgp.sdegp.sdegp import sdegp
from jetgp.threads import limit_blas_threads
from jetgp.wdegp.wdegp import wdegp

warnings.filterwarnings("ignore")

N = 10
D = 2


def _f(X):
    return np.sin(3 * X[:, 0]) + np.cos(2 * X[:, 1])


def _unit_cols(R):
    return R / np.linalg.norm(R, axis=0, keepdims=True)


def _nll(m, p):
    with limit_blas_threads():
        return m.optimizer.nll_wrapper(p)


def _grad(m, p):
    with limit_blas_threads():
        return m.optimizer.nll_grad(p)


FIRST = [[[[1, 1]], [[2, 1]]]]
MIXED = [[[[1, 1]], [[2, 1]]], [[[1, 1], [2, 1]]]]


@pytest.mark.parametrize("model", ["gddegp", "ddegp"])
@pytest.mark.parametrize("der", [FIRST, MIXED], ids=["first", "mixed-second"])
@pytest.mark.parametrize("log_noise", [-2.0, -1.0])
def test_matches_degp_on_coordinate_rays(model, der, log_noise):
    """Same data, same hyperparameters: same posterior and NLL up to a constant."""
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (N, D)) * np.array([5.0, 0.2])       # input spreads differ
    n_der = sum(len(o) for o in der)
    y = [_f(X)[:, None]] + [rng.normal(size=(N, 1)) for _ in range(n_der)]
    locs = [list(range(N))] * n_der
    axes = [np.tile(np.eye(D)[:, [j]], (1, N)) for j in range(D)]
    kw = dict(derivative_locations=locs, normalize=True, kernel="SE", kernel_type="anisotropic")
    m_degp = degp(X, y, len(der), D, der, **kw)
    if model == "gddegp":
        m_gddegp = gddegp(X, y, len(der), axes, der, **kw)
    else:
        m_gddegp = ddegp(X, y, len(der), der, np.eye(D), **kw)
    p = np.array([0.1, -0.2, 0.0, log_noise])
    q = p + np.array([0.2, 0.1, -0.1, 0.3])
    Xt = rng.uniform(0, 1, (20, D)) * np.array([5.0, 0.2])
    mu_a, var_a = m_degp.predict(Xt, p, calc_cov=True)
    mu_b, var_b = m_gddegp.predict(Xt, p, calc_cov=True)
    np.testing.assert_allclose(var_b, var_a, rtol=1e-9)
    np.testing.assert_allclose(mu_b, mu_a, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(_grad(m_gddegp, p), _grad(m_degp, p), rtol=1e-8, atol=1e-8)
    # The data are normalized differently (partials by sigma_x / sigma_y, directional ones by
    # 1 / sigma_y): the NLLs differ by a constant log-Jacobian.
    np.testing.assert_allclose(_nll(m_gddegp, p) - _nll(m_gddegp, q),
                               _nll(m_degp, p) - _nll(m_degp, q), rtol=1e-9)


@pytest.mark.parametrize("log_noise", [-2.0, -1.0])
def test_input_units_do_not_change_the_model(log_noise):
    """Inputs x * s with the same physical rays (unit in the new units) give the same model."""
    rng = np.random.default_rng(1)
    X = rng.uniform(0, 1, (N, D))
    R = _unit_cols(rng.normal(size=(D, N)))
    G = rng.normal(size=(N, 1))                       # D_v f along the unit rays R
    s = np.array([100.0, 0.01])
    c = np.linalg.norm(s[:, None] * R, axis=0)        # length of each ray in the new units
    kw = dict(derivative_locations=[list(range(N))], normalize=True, kernel="SE",
              kernel_type="anisotropic")
    m1 = gddegp(X, [_f(X)[:, None], G], 1, [R], [[[[1, 1]]]], **kw)
    m2 = gddegp(X * s, [_f(X)[:, None], G / c[:, None]], 1, [s[:, None] * R / c],
                [[[[1, 1]]]], **kw)
    p = np.array([0.1, -0.2, 0.0, log_noise])
    q = p + np.array([0.0, 0.0, 0.0, 0.1])
    Xt = rng.uniform(0, 1, (20, D))
    mu1, var1 = m1.predict(Xt, p, calc_cov=True)
    mu2, var2 = m2.predict(Xt * s, p, calc_cov=True)
    np.testing.assert_allclose(var2, var1, rtol=1e-9)
    np.testing.assert_allclose(mu2, mu1, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(_grad(m2, p), _grad(m1, p), rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(_nll(m2, p) - _nll(m2, q), _nll(m1, p) - _nll(m1, q), rtol=1e-9)


def test_unit_rays_without_normalization_unchanged():
    """normalize=False with unit rays: every factor is 1 to round-off (the model is as before)."""
    rng = np.random.default_rng(2)
    X = rng.uniform(0, 1, (N, D))
    R1, R2 = _unit_cols(rng.normal(size=(D, N))), _unit_cols(rng.normal(size=(D, N)))
    y = [_f(X)[:, None]] + [rng.normal(size=(N, 1)) for _ in range(3)]
    m = gddegp(X, y, 2, [R1, R2], MIXED, derivative_locations=[list(range(N))] * 3,
               normalize=False, kernel="SE", kernel_type="anisotropic")
    np.testing.assert_allclose(m.noise_scale, np.ones(4 * N), rtol=1e-14)
    m2 = gddegp(X, y, 2, [2 * R1, R2], MIXED, derivative_locations=[list(range(N))] * 3,
                normalize=False, kernel="SE", kernel_type="anisotropic")
    np.testing.assert_allclose(m2.noise_scale, np.r_[np.ones(N), 4 * np.ones(N), np.ones(N),
                                                     4 * np.ones(N)])


def test_noise_gradient_matches_finite_differences():
    rng = np.random.default_rng(3)
    X = rng.uniform(0, 1, (8, D)) * np.array([3.0, 0.3])
    R1, R2 = _unit_cols(rng.normal(size=(D, 8))), _unit_cols(rng.normal(size=(D, 8)))
    y = [_f(X)[:, None]] + [rng.normal(size=(8, 1)) for _ in range(3)]
    m = gddegp(X, y, 2, [R1, R2], MIXED, derivative_locations=[list(range(8))] * 3,
               normalize=True, kernel="SE", kernel_type="anisotropic")
    assert np.ptp(m.noise_scale) > 1.0
    p = np.array([0.1, -0.2, 0.0, -1.5])
    h = 1e-5
    e = np.zeros_like(p)
    e[-1] = h
    fd = (_nll(m, p + e) - _nll(m, p - e)) / (2 * h)
    np.testing.assert_allclose(_grad(m, p)[-1], fd, rtol=1e-6)
    with limit_blas_threads():
        value, grad = m.optimizer.nll_and_grad(p)
    np.testing.assert_allclose(value, _nll(m, p), rtol=1e-12)
    np.testing.assert_allclose(grad, _grad(m, p), rtol=1e-9, atol=1e-9)


def test_sdegp_gddegp_trains_and_predicts_with_the_same_noise():
    """SDEGP 'gddegp' blocks (normalize=False, normalized rays) and its full prediction model
    (normalize=True) give each derivative the same factor."""
    rng = np.random.default_rng(4)
    n = 16
    X = rng.uniform(0, 1, (n, D)) * np.array([4.0, 0.5])
    R = _unit_cols(rng.normal(size=(D, n)))
    model = sdegp(X, [_f(X)[:, None], rng.normal(size=(n, 1))], n_order=1, m=4,
                  submodel_type='gddegp', rays_list=[R], normalize=True)
    expected = np.sum((R / np.ravel(model.sigmas_x)[:, None]) ** 2, axis=0)   # |r(p)|^2
    for block, S, locs in zip(model.block_models, model.function_locations,
                              model.derivative_locations):
        np.testing.assert_allclose(block.noise_scale[len(S):], expected[locs[0]], rtol=1e-12)
    full = model._build_full_predict_model()
    np.testing.assert_allclose(full.noise_scale[n:], expected[full.derivative_locations[0]],
                               rtol=1e-12)


def test_ddegp_input_units_do_not_change_the_model():
    """DDEGP: inputs x * s with the same physical global ray (unit in the new units)."""
    rng = np.random.default_rng(5)
    X = rng.uniform(0, 1, (N, D))
    r = _unit_cols(rng.normal(size=(D, 1)))
    G = rng.normal(size=(N, 1))
    s = np.array([100.0, 0.01])
    c = float(np.linalg.norm(s[:, None] * r))
    kw = dict(derivative_locations=[list(range(N))], normalize=True, kernel="SE",
              kernel_type="anisotropic")
    m1 = ddegp(X, [_f(X)[:, None], G], 1, [[[[1, 1]]]], r, **kw)
    m2 = ddegp(X * s, [_f(X)[:, None], G / c], 1, [[[[1, 1]]]], s[:, None] * r / c, **kw)
    p = np.array([0.1, -0.2, 0.0, -1.5])
    Xt = rng.uniform(0, 1, (20, D))
    mu1, var1 = m1.predict(Xt, p, calc_cov=True)
    mu2, var2 = m2.predict(Xt * s, p, calc_cov=True)
    np.testing.assert_allclose(var2, var1, rtol=1e-9)
    np.testing.assert_allclose(mu2, mu1, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(_grad(m2, p), _grad(m1, p), rtol=1e-7, atol=1e-7)


def test_sdegp_ddegp_noise_gradient_and_full_model():
    """SDEGP 'ddegp': noise gradient vs finite differences (views and global paths), and the
    submodels give each derivative the factor of the full DDEGP used for prediction."""
    rng = np.random.default_rng(6)
    n = 16
    X = rng.uniform(0, 1, (n, D)) * np.array([4.0, 0.5])
    r = _unit_cols(rng.normal(size=(D, 1)))
    model = sdegp(X, [_f(X)[:, None], rng.normal(size=(n, 1))], n_order=1, m=4,
                  submodel_type='ddegp', rays=r, normalize=True)
    factor = float(np.sum((r[:, 0] / np.ravel(model.sigmas_x)) ** 2))
    for scale, S in zip(model.submodel_noise_scale, model.function_locations):
        np.testing.assert_allclose(scale[:len(S)], 1.0)
        np.testing.assert_allclose(scale[len(S):], factor, rtol=1e-12)
    full = model._build_full_predict_model()
    np.testing.assert_allclose(full.noise_scale[n:], factor, rtol=1e-12)
    p = np.array([0.0, 0.0, 0.0, -1.5])      # well conditioned (the bounds' midpoint is not)
    h = 1e-4
    e = np.zeros_like(p)
    e[-1] = h
    fd = (_nll(model, p + e) - _nll(model, p - e)) / (2 * h)
    with limit_blas_threads():
        value, grad = model.optimizer.nll_and_grad(p)
    np.testing.assert_allclose(grad[-1], fd, rtol=1e-6)
    np.testing.assert_allclose(_grad(model, p), grad, rtol=1e-9, atol=1e-9)


# ------------------------------------------------------------------ WDEGP directional variants
def _wdegp_twins(submodel_type, der, seed=7):
    rng = np.random.default_rng(seed)
    n = 12
    X = rng.uniform(0, 1, (n, D)) * np.array([5.0, 0.2])
    groups = [list(range(0, n, 2)), list(range(1, n, 2))]
    n_der = sum(len(o) for o in der)
    G = rng.normal(size=(n, n_der))
    y = [[_f(X)[:, None]] + [G[g, j:j + 1] for j in range(n_der)] for g in groups]
    kw = dict(derivative_locations=[[g] * n_der for g in groups], normalize=True, kernel="SE",
              kernel_type="anisotropic")
    m_degp = wdegp(X, y, len(der), D, [der] * 2, submodel_type="degp", **kw)
    if submodel_type == "ddegp":
        kw["rays"] = np.eye(D)
    else:
        kw["rays_list"] = [[np.tile(np.eye(D)[:, [j]], (1, len(g))) for j in range(D)]
                           for g in groups]
    m_dir = wdegp(X, y, len(der), D, [der] * 2, submodel_type=submodel_type, **kw)
    return rng, m_degp, m_dir


@pytest.mark.parametrize("submodel_type", ["ddegp", "gddegp"])
@pytest.mark.parametrize("der", [FIRST, MIXED], ids=["first", "mixed-second"])
def test_wdegp_directional_matches_degp(submodel_type, der):
    rng, m_degp, m_dir = _wdegp_twins(submodel_type, der)
    p = np.array([0.1, -0.2, 0.0, -2.0])
    q = p + np.array([0.2, 0.1, -0.1, 0.3])
    Xt = rng.uniform(0, 1, (20, D)) * np.array([5.0, 0.2])
    mu_a, var_a = m_degp.predict(Xt, p, calc_cov=True)
    mu_b, var_b = m_dir.predict(Xt, p, calc_cov=True)
    np.testing.assert_allclose(var_b, var_a, rtol=1e-9)
    np.testing.assert_allclose(mu_b, mu_a, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(_grad(m_dir, p), _grad(m_degp, p), rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(_nll(m_dir, p) - _nll(m_dir, q), _nll(m_degp, p) - _nll(m_degp, q),
                               rtol=1e-9)


def test_wdegp_factors_and_noise_gradient():
    """Unit rays without normalization: factors 1; 'degp': none; noise gradient vs finite
    differences with non-trivial factors (normalize=True, mixed second order)."""
    rng = np.random.default_rng(9)
    n = 10
    X = rng.uniform(0, 1, (n, D)) * np.array([3.0, 0.3])
    groups = [list(range(0, n, 2)), list(range(1, n, 2))]
    r1, r2 = _unit_cols(rng.normal(size=(D, n))), _unit_cols(rng.normal(size=(D, n)))
    y = [[_f(X)[:, None]] + [rng.normal(size=(len(g), 1)) for _ in range(3)] for g in groups]
    kw = dict(derivative_locations=[[g] * 3 for g in groups], submodel_type="gddegp",
              rays_list=[[r1[:, g], r2[:, g]] for g in groups], kernel="SE",
              kernel_type="anisotropic")
    plain = wdegp(X, y, 2, D, [MIXED] * 2, normalize=False, **kw)
    for scale in plain.submodel_noise_scale:
        np.testing.assert_allclose(scale, 1.0, rtol=1e-14)
    m = wdegp(X, y, 2, D, [MIXED] * 2, normalize=True, **kw)
    assert max(np.ptp(s) for s in m.submodel_noise_scale) > 1.0
    assert all(len(s) == len(yk) for s, yk in zip(m.submodel_noise_scale, m.y_train_normalized))
    p = np.array([0.1, -0.2, 0.0, -1.0])
    h = 1e-4
    e = np.zeros_like(p)
    e[-1] = h
    fd = (_nll(m, p + e) - _nll(m, p - e)) / (2 * h)
    np.testing.assert_allclose(_grad(m, p)[-1], fd, rtol=1e-6)
    with limit_blas_threads():
        value, grad = m.optimizer.nll_and_grad(p)
    np.testing.assert_allclose(grad, _grad(m, p), rtol=1e-9, atol=1e-9)
    G = rng.normal(size=(n, 2))
    m_degp = wdegp(X, [[_f(X)[:, None]] + [G[g, j:j + 1] for j in range(2)] for g in groups], 1, D,
                   [FIRST] * 2, derivative_locations=[[g, g] for g in groups], kernel="SE",
                   kernel_type="anisotropic")
    assert m_degp.submodel_noise_scale is None
