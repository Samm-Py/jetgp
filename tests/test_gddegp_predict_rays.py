"""GDDEGP.predict places one ray array per ray type, however many derivatives are requested."""
import numpy as np
import pytest

from jetgp.full_gddegp.gddegp import gddegp

N, M = 14, 6
RNG = np.random.default_rng(0)
X, X_TEST = RNG.random((N, 2)), RNG.random((M, 2))
RAYS = [np.tile([[1.0], [0.0]], M), np.tile([[0.0], [1.0]], M)]
PARAMS = np.array([-0.2, -0.1, 0.3, -5.0])


def f(X):
    return np.sin(3 * X[:, 0]) * np.cos(2 * X[:, 1])


def d1(X):
    return 3 * np.cos(3 * X[:, 0]) * np.cos(2 * X[:, 1])


@pytest.fixture(scope="module", params=[True, False], ids=["normalized", "raw"])
def model(request):
    """Trained on values and derivatives along x1 only (ray type 1)."""
    return gddegp(X, [f(X)[:, None], d1(X)[:, None]], n_order=1, n_bases=2,
                  rays_list=[np.tile([[1.0], [0.0]], N)], der_indices=[[[[1, 1]]]],
                  derivative_locations=[list(range(N))], normalize=request.param)


def ask(model, derivs, rays, **kw):
    return model.predict(X_TEST, PARAMS, rays_predict=rays, return_deriv=True, calc_cov=True,
                         derivs_to_predict=derivs, **kw)


@pytest.mark.parametrize("spec, row", [([[1, 1]], 1), ([[2, 1]], 2)])
def test_one_of_two_ray_types(model, spec, row):
    """Asking for one derivative gives the same numbers as asking for both (it raised IndexError)."""
    mean, var = ask(model, [spec], RAYS)
    both_mean, both_var = ask(model, [[[1, 1]], [[2, 1]]], RAYS)
    np.testing.assert_allclose(mean, both_mean[[0, row]], rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(var, both_var[[0, row]], rtol=1e-6, atol=1e-10)


def test_second_type_is_the_first_type_turned(model):
    """The derivative along x2 is the same whichever ray type carries the direction."""
    second, _ = ask(model, [[[2, 1]]], RAYS)
    turned, _ = ask(model, [[[1, 1]]], [RAYS[1]])
    np.testing.assert_allclose(second, turned, rtol=1e-8, atol=1e-9)


def test_missing_ray_array_is_refused(model):
    with pytest.raises(ValueError, match="ray type 2 was requested, but rays_predict has 1"):
        ask(model, [[[2, 1]]], RAYS[:1])
