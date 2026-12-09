"""GDDEGP sizes its OTI space by ray types (2 bases per type) and predict grows it when a call
needs more ray slots (2026-12-08; before: 2 bases per derivative entry, the same model up to 18x
slower to train with second-order data)."""
import warnings

import numpy as np

from jetgp.full_gddegp.gddegp import gddegp

warnings.filterwarnings("ignore")


def _model(n_bases=None):
    rng = np.random.default_rng(0)
    n, d = 12, 2
    X = rng.uniform(0, 1, (n, d))
    rays = rng.normal(size=(n, d))
    rays = (rays / np.linalg.norm(rays, axis=1, keepdims=True)).T
    y = [np.sin(3 * X[:, :1]) + X[:, 1:]] + [rng.normal(size=(n, 1)) for _ in range(2)]
    return gddegp(X, y, 2, [rays], [[[[1, 1]]], [[[1, 2]]]],     # D_r f and D_r^2 f, one type
                  derivative_locations=[list(range(n))] * 2, n_bases=n_bases, normalize=True,
                  kernel="SE", kernel_type="anisotropic"), X


def test_training_space_is_two_bases_per_ray_type():
    m, _ = _model()
    assert m.n_bases == 2
    big, _ = _model(n_bases=4)                                  # the old default (2 x entries)
    p = np.array([0.2, 0.1, 0.0, -1.0])
    (n1, g1), (n2, g2) = m.optimizer.nll_and_grad(p), big.optimizer.nll_and_grad(p)
    np.testing.assert_allclose(n1, n2, rtol=1e-12)
    np.testing.assert_allclose(g1, g2, rtol=1e-10, atol=1e-12 * np.abs(g2).max())


def test_predict_grows_the_space_for_more_ray_slots():
    m, X = _model()
    big, _ = _model(n_bases=4)
    p = np.array([0.2, 0.1, 0.0, -1.0])
    Xt = np.array([[0.3, 0.4], [0.7, 0.2]])
    # default rays: one coordinate axis per derivative entry (2 slots: needs 4 bases)
    a = m.predict(Xt, p, calc_cov=True, return_deriv=True)
    b = big.predict(Xt, p, calc_cov=True, return_deriv=True)
    for u, v in zip(a, b):
        np.testing.assert_allclose(u, v, rtol=1e-10, atol=1e-12)
    # two explicit prediction rays (slot t sits at the points of predicted entry t, so both
    # entries are listed), and a mixed second derivative along both
    rays = [np.tile([[1.0], [0.0]], (1, 2)), np.tile([[0.6], [0.8]], (1, 2))]
    derivs = [[[1, 1]], [[2, 1]], [[1, 1], [2, 1]]]
    a = m.predict(Xt, p, rays_predict=rays, return_deriv=True, derivs_to_predict=derivs)
    b = big.predict(Xt, p, rays_predict=rays, return_deriv=True, derivs_to_predict=derivs)
    np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-12)
