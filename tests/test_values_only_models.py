"""Models trained on function values only (n_order=0), however "no derivatives" is written.

Until 2026-12-28 DDEGP could not predict at all in this case, and DEGP, DDEGP and GDDEGP crashed in training with
der_indices=[] and no derivative_locations (GDDEGP in predict too).
"""
import numpy as np
import pytest

from jetgp.full_ddegp.ddegp import ddegp
from jetgp.full_degp.degp import degp
from jetgp.full_gddegp.gddegp import gddegp

rng = np.random.default_rng(0)
X, XT = rng.random((12, 2)) * [4.0, 0.5], rng.random((5, 2)) * [4.0, 0.5]
Y = (np.sin(X[:, :1]) + 3 * X[:, 1:] ** 2)
R = np.linalg.qr(rng.normal(size=(2, 2)))[0]
P = np.array([0.1, -0.2, 0.0, -4.0])
PARTIALS = [[[1, 1]], [[2, 1]]]

MODELS = {
    "degp": lambda **kw: degp(X, [Y], 0, 2, **kw),
    "ddegp": lambda **kw: ddegp(X, [Y], 0, rays=R.copy(), **kw),
    "gddegp": lambda **kw: gddegp(X, [Y], 0, rays_list=None, **kw),
}
WAYS = [dict(der_indices=None), dict(der_indices=[]), dict(der_indices=None, derivative_locations=[]),
        dict(der_indices=[], derivative_locations=[])]


@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("way", WAYS, ids=str)
@pytest.mark.parametrize("kind", MODELS)
def test_values_only_models_train_and_predict_alike(kind, way, normalize):
    model = MODELS[kind](normalize=normalize, **way)
    reference = degp(X, [Y], 0, 2, der_indices=None, normalize=normalize)
    fresh = model.predict(XT, P, calc_cov=True)
    trained = model.optimize_hyperparameters(n_restart_optimizer=1, maxiter=5)
    # the gradients differ in rounding, which the steps of the descent amplify
    np.testing.assert_allclose(trained, reference.optimize_hyperparameters(n_restart_optimizer=1, maxiter=5), rtol=1e-5)
    for got, params in ((fresh, P), (model.predict(XT, trained, calc_cov=True), trained)):
        for a, b in zip(got, reference.predict(XT, params, calc_cov=True)):
            np.testing.assert_allclose(np.ravel(a), np.ravel(b), rtol=1e-10)


@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("after_training", [False, True])
def test_a_values_only_ddegp_predicts_derivatives_along_its_rays(after_training, normalize):
    model = MODELS["ddegp"](der_indices=None, normalize=normalize)
    params = model.optimize_hyperparameters(n_restart_optimizer=1, maxiter=5) if after_training else P
    kw = dict(return_deriv=True, derivs_to_predict=PARTIALS)
    mean, var = model.predict(XT, params, calc_cov=True, **kw)
    partials = degp(X, [Y], 0, 2, der_indices=None, normalize=normalize).predict(XT, params, **kw)
    np.testing.assert_allclose(mean[0], partials[0], rtol=1e-9)
    np.testing.assert_allclose(mean[1:], R.T @ partials[1:], rtol=1e-8, atol=1e-10)
    assert np.all(var > 0)
    h = 1e-5                                                      # and the mean's own slope along each ray
    for j in range(2):
        slope = np.ravel(model.predict(XT + h * R[:, j], params) - model.predict(XT - h * R[:, j], params)) / (2 * h)
        np.testing.assert_allclose(mean[1 + j], slope, rtol=1e-4, atol=1e-4)
