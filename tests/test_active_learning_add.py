"""jetgp.active_learning: Posterior.add, rebuilding a model with new observations at their values.

Covariances do not depend on values, so the rebuilt posterior must equal ``condition``, with
normalize=True too (the rebuilt model keeps the old normalization). Means are checked against a
model built by hand on the combined data.
"""
import warnings

import numpy as np
import pytest

import jetgp.utils as utils
from jetgp.active_learning import Observations, Posterior
from jetgp.full_degp.degp import degp
from jetgp.full_gddegp.gddegp import gddegp
from jetgp.sdegp.sdegp import sdegp

warnings.filterwarnings("ignore")

D = 2
N = 8
KERNELS = {"SE": ([0.3, 0.1], None), "RQ": ([0.3, 0.1, 0.2], None),
           "Matern": ([0.3, 0.1], 2), "SineExp": ([-0.3, -0.2, 0.6, 0.5], None)}


def _f(X):
    return np.sin(3 * X[:, 0]) + np.cos(2 * X[:, 1])


def _params(kernel, log_noise):
    core, _ = KERNELS[kernel]
    return np.array(core + [0.0, log_noise])


def _base(kernel="SE", normalize=False, seed=0, kernel_type="anisotropic"):
    """Values everywhere, df/dx1 at every point."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, (N, D))
    y = [_f(X)[:, None], rng.normal(size=(N, 1))]
    m = degp(X, y, 1, D, [[[[1, 1]]]], derivative_locations=[list(range(N))],
             normalize=normalize, kernel=kernel, kernel_type=kernel_type,
             smoothness_parameter=KERNELS[kernel][1])
    return X, y, rng, m


def _new_obs(X, rng):
    """Two new points (values; df/dx2 at the first, with known noise), d2f/dx1dx2 at training
    point 2, and D_v f with v = (0, 2) at training point 3 (= 2 df/dx2)."""
    xn = np.array([[0.45, 0.55], [1.2, 0.3]])            # the second widens x1's spread
    obs = (Observations.value(xn) + Observations.partial(xn[:1], [[2, 1]], noise=0.1 ** 2)
           + Observations.partial(X[2:3], [[1, 1], [2, 1]])
           + Observations.directional(X[3:4], np.array([[0.0, 2.0]])))
    return xn, obs, rng.normal(size=len(obs))


def _by_hand(X, y, xn, vals, kernel, normalize, normalization=None):
    """The combined data as a DEGP, built directly."""
    Xa = np.vstack([X, xn])
    ya = [np.vstack([y[0], vals[:2, None]]), y[1],
          np.array([[vals[4] / 2], [vals[2]]]),            # df/dx2 at points 3 and 8
          np.array([[vals[3]]])]                          # d2f/dx1dx2 at point 2
    sigma = np.zeros(N + 2 + N + 2 + 1)
    sigma[N + 2 + N + 1] = 0.1                            # df/dx2 at point 8
    return degp(Xa, ya, 2, D, [[[[1, 1]], [[2, 1]]], [[[1, 1], [2, 1]]]],
                derivative_locations=[list(range(N)), [3, N], [2]], normalize=normalize,
                kernel=kernel, kernel_type="anisotropic", sigma_data=sigma,
                smoothness_parameter=KERNELS[kernel][1], normalization=normalization)


def _probe(rng, X):
    return Observations.value(rng.uniform(0, 1, (6, D))) + Observations.gradient(X[:2])


def _rel(A, B):
    return np.abs(A - B).max() / np.abs(B).max()


# ------------------------------------------------------------------ DEGP
@pytest.mark.parametrize("kernel", list(KERNELS))
def test_add_equals_condition_and_the_model_built_by_hand(kernel):
    X, y, rng, m = _base(kernel)
    p = _params(kernel, -2.0)
    post = Posterior(m, p)
    xn, obs, vals = _new_obs(X, rng)
    post2 = post.add(obs, vals)
    assert isinstance(post2, Posterior) and post2.model is not m
    probe = _probe(rng, X)
    np.testing.assert_allclose(post2.cov(probe), post.condition(obs).cov(probe), rtol=1e-8,
                               atol=1e-12)
    assert m.num_points == N and m.n_order == 1               # the original is untouched
    hand = _by_hand(X, y, xn, vals, kernel, normalize=False)
    Xt = rng.uniform(0, 1, (7, D))
    np.testing.assert_allclose(post2.model.predict(Xt, post2.params),
                               hand.predict(Xt, p), rtol=1e-10, atol=1e-12)
    np.testing.assert_array_equal(post2.params, p)            # normalize=False: unchanged


@pytest.mark.parametrize("kernel", list(KERNELS))
@pytest.mark.parametrize("kernel_type", ["anisotropic", "isotropic"])
def test_add_keeps_the_normalization(kernel, kernel_type):
    X, y, rng, m = _base(kernel, normalize=True, kernel_type=kernel_type)
    p = _params(kernel, -2.0)
    if kernel_type == "isotropic":                           # one length (and period)
        p = np.delete(p, [1, 3] if kernel == "SineExp" else [1])
    post = Posterior(m, p)
    xn, obs, vals = _new_obs(X, rng)                         # widens x1's spread
    post2 = post.add(obs, vals)
    np.testing.assert_array_equal(post2.params, p)
    assert post2.model.normalization.keys() == m.normalization.keys()
    for k in m.normalization:
        np.testing.assert_array_equal(post2.model.normalization[k], m.normalization[k])
    probe = _probe(rng, X)
    np.testing.assert_allclose(post2.cov(probe), post.condition(obs).cov(probe), rtol=1e-8,
                               atol=1e-12 * np.abs(post2.cov(probe)).max())
    if kernel_type == "anisotropic":
        hand = _by_hand(X, y, xn, vals, kernel, normalize=True, normalization=m.normalization)
        Xt = rng.uniform(0, 1, (7, D))
        np.testing.assert_allclose(post2.model.predict(Xt, p), hand.predict(Xt, p),
                                   rtol=1e-10, atol=1e-12)


def test_second_order_data_stays_exact():
    """The case that ruled out converting hyperparameters (design record, 2026-12-08): values,
    gradients and Hessians, a point outside along x1. Converting left a 1e-3 gap at noise std
    1e-3 (a second derivative's noise follows sigma_x^-4); keeping the units leaves round-off."""
    rng = np.random.default_rng(7)
    n = 10
    X = rng.uniform(0, 1, (n, D))
    der = utils.gen_OTI_indices(D, 2)
    nd = len(utils.flatten_der_indices(der))
    y = [_f(X)[:, None]] + [rng.normal(size=(n, 1)) for _ in range(nd)]
    m = degp(X, y, 2, D, der, derivative_locations=[list(range(n))] * nd, normalize=True,
             kernel="SE", kernel_type="anisotropic")
    post = Posterior(m, np.array([0.2, 0.2, 0.0, -3.0]))
    xn = np.array([[1.6, 0.5]])
    obs = Observations.value(xn) + Observations.gradient(xn) + Observations.hessian(xn)
    post2 = post.add(obs, rng.normal(size=len(obs)))
    probe = _probe(rng, X)
    assert _rel(post2.cov(probe), post.condition(obs).cov(probe)) < 1e-8


def test_adding_twice_equals_adding_once():
    X, y, rng, m = _base("SE", normalize=True)
    post = Posterior(m, _params("SE", -2.0))
    xn, obs, vals = _new_obs(X, rng)
    once = post.add(obs, vals)
    twice = post.add(obs[:2], vals[:2]).add(obs[2:], vals[2:])
    np.testing.assert_array_equal(twice.params, once.params)
    probe = _probe(rng, X)
    np.testing.assert_allclose(twice.cov(probe), once.cov(probe), rtol=1e-9,
                               atol=1e-12 * np.abs(once.cov(probe)).max())
    Xt = rng.uniform(0, 1, (5, D))
    np.testing.assert_allclose(twice.model.predict(Xt, twice.params),
                               once.model.predict(Xt, once.params), rtol=1e-9, atol=1e-12)


def test_axis_directional_is_the_partial():
    X, y, rng, m = _base()
    post = Posterior(m, _params("SE", -2.0))
    a = post.add(Observations.directional(X[1:2], np.array([[0.0, -3.0]])), [-3 * 0.7])
    b = post.add(Observations.partial(X[1:2], [[2, 1]]), [0.7])
    assert a.model.der_indices == b.model.der_indices
    np.testing.assert_allclose(np.ravel(a.model.y_train_input[2]), [0.7])


def test_known_noise_becomes_sigma_data():
    X, y, rng, m = _base()
    post = Posterior(m, _params("SE", -2.0))
    plain = post.add(Observations.value(np.array([[0.5, 0.5]])), [0.1])
    assert plain.model.sigma_data_input is None
    noisy = post.add(Observations.directional(X[1:2], np.array([[0.0, 2.0]]), noise=0.3 ** 2),
                     [0.2])
    s = noisy.model.sigma_data_input                         # values, df/dx1, then df/dx2 at 1
    assert s.shape == (N + N + 1,) and np.count_nonzero(s) == 1
    np.testing.assert_allclose(s[-1], 0.3 / 2)                # noise of 2 df/dx2 -> of df/dx2


def test_empty_observations_return_the_same_posterior():
    X, y, rng, m = _base()
    post = Posterior(m, _params("SE", -2.0))
    assert post.add(Observations.value(np.zeros((0, D))), []) is post


@pytest.mark.parametrize("case", ["off_axis", "derivative_without_value", "value_replicate",
                                  "partial_replicate", "duplicate_in_obs", "wrong_length"])
def test_refusals(case):
    X, y, rng, m = _base()
    post = Posterior(m, _params("SE", -2.0))
    xn = np.array([[0.5, 0.5]])
    obs, vals = {
        "off_axis": (Observations.directional(X[:1], np.array([[1.0, 1.0]])), [0.0]),
        "derivative_without_value": (Observations.gradient(xn), [0.0, 0.0]),
        "value_replicate": (Observations.value(X[:1]), [0.0]),
        "partial_replicate": (Observations.partial(X[:1], [[1, 1]]), [0.0]),
        "duplicate_in_obs": (Observations.value(xn) + Observations.value(xn), [0.0, 0.0]),
        "wrong_length": (Observations.value(xn), [0.0, 1.0]),
    }[case]
    with pytest.raises(ValueError):
        post.add(obs, vals)


def test_refuses_conditioned_posteriors():
    X, y, rng, m = _base()
    post = Posterior(m, _params("SE", -2.0))
    xn = np.array([[0.5, 0.5]])
    with pytest.raises(ValueError, match="conditioned"):
        post.condition(Observations.value(xn)).add(Observations.value(xn + 0.1), [0.0])


def test_gddegp_is_not_supported_yet():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (N, D))
    rays = rng.normal(size=(N, D))
    rays = (rays / np.linalg.norm(rays, axis=1, keepdims=True)).T
    m = gddegp(X, [_f(X)[:, None], rng.normal(size=(N, 1))], 1, [rays], [[[[1, 1]]]],
               derivative_locations=[list(range(N))], normalize=False, kernel="SE",
               kernel_type="anisotropic")
    with pytest.raises(NotImplementedError):
        Posterior(m, np.array([0.3, 0.1, 0.0, -2.0])).add(
            Observations.value(np.array([[0.5, 0.5]])), [0.0])


# ------------------------------------------------------------------ SDEGP
def test_sdegp_rebuilds_with_the_same_settings():
    rng = np.random.default_rng(4)
    n = 24
    X = rng.uniform(0, 1, (n, D))
    y = [_f(X)[:, None], rng.normal(size=(n, 1)), rng.normal(size=(n, 1))]
    s = sdegp(X, y, 1, 4, normalize=True, kernel="SE", kernel_type="anisotropic",
              partition_seed=3)
    p = np.array([0.3, 0.1, 0.0, -2.0])
    post = Posterior(s, p)
    xn = np.array([[0.5, 0.45], [1.1, 0.5]])
    obs = (Observations.value(xn) + Observations.gradient(xn[:1])
           + Observations.partial(X[:1], [[1, 2]]))
    vals = rng.normal(size=len(obs))
    post2 = post.add(obs, vals)
    new = post2.model
    assert isinstance(new, sdegp) and new.submodel_type == "degp"
    assert (new.num_points, new.m, new.partition_seed, new.n_order) == (n + 2, 4, 3, 2)
    for k in s.normalization:
        np.testing.assert_array_equal(new.normalization[k], s.normalization[k])
    probe = Observations.value(rng.uniform(0, 1, (6, D))) + Observations.gradient(X[:2])
    assert _rel(post2.cov(probe), post.condition(obs).cov(probe)) < 1e-8
    # prediction is the full DEGP's: the same as adding to that DEGP directly
    full = Posterior(s._full_predict_model, p).add(obs, vals)
    np.testing.assert_array_equal(post2.params, full.params)
    Xt = rng.uniform(0, 1, (5, D))
    np.testing.assert_allclose(new.predict(Xt, post2.params),
                               full.model.predict(Xt, full.params), rtol=1e-8, atol=1e-10)


# ------------------------------------------------------------------ the normalization option
def test_normalization_option_reproduces_a_model():
    """degp(..., normalization=m.normalization) on m's own data is m; on other data it keeps
    m's units; it needs normalize=True and the four statistics."""
    X, y, rng, m = _base(normalize=True)
    p = _params("SE", -2.0)
    same = degp(X, y, 1, D, [[[[1, 1]]]], derivative_locations=[list(range(N))],
                normalize=True, kernel="SE", kernel_type="anisotropic",
                normalization=m.normalization)
    Xt = rng.uniform(0, 1, (5, D))
    np.testing.assert_allclose(same.predict(Xt, p), m.predict(Xt, p), rtol=1e-12, atol=1e-14)
    assert _base(normalize=False)[3].normalization is None
    with pytest.raises(ValueError, match="normalize=True"):
        degp(X, y, 1, D, [[[[1, 1]]]], derivative_locations=[list(range(N))],
             normalize=False, normalization=m.normalization)
    bad = dict(m.normalization)
    del bad["mu_y"]
    with pytest.raises(ValueError, match="keys"):
        degp(X, y, 1, D, [[[[1, 1]]]], derivative_locations=[list(range(N))],
             normalize=True, normalization=bad)


def test_sdegp_normalization_option():
    rng = np.random.default_rng(2)
    n = 18
    X = rng.uniform(0, 1, (n, D))
    y = [_f(X)[:, None], rng.normal(size=(n, 1)), rng.normal(size=(n, 1))]
    s = sdegp(X, y, 1, 3, normalize=True, kernel="SE", kernel_type="anisotropic")
    fixed = {"mu_x": [0.1, 0.2], "sigma_x": [2.0, 0.5], "mu_y": 1.0, "sigma_y": 3.0}
    s2 = sdegp(X, y, 1, 3, normalize=True, kernel="SE", kernel_type="anisotropic",
               normalization=fixed)
    assert s2.normalization["sigma_y"] == 3.0
    np.testing.assert_array_equal(s2._build_full_predict_model().normalization["sigma_x"],
                                  [2.0, 0.5])
    same = sdegp(X, y, 1, 3, normalize=True, kernel="SE", kernel_type="anisotropic",
                 normalization=s.normalization)
    p = np.array([0.3, 0.1, 0.0, -2.0])
    Xt = rng.uniform(0, 1, (5, D))
    np.testing.assert_allclose(same.predict(Xt, p), s.predict(Xt, p), rtol=1e-12, atol=1e-14)
    with pytest.raises(ValueError, match="normalize=True"):
        sdegp(X, y, 1, 3, normalize=False, normalization=s.normalization)


def test_gddegp_normalization_option_and_kept_inputs():
    rng = np.random.default_rng(6)
    X = rng.uniform(0, 1, (N, D))
    rays = rng.normal(size=(N, D))
    rays = (rays / np.linalg.norm(rays, axis=1, keepdims=True)).T
    y = [_f(X)[:, None], rng.normal(size=(N, 1))]
    kw = dict(derivative_locations=[list(range(N))], normalize=True, kernel="SE",
              kernel_type="anisotropic")
    m = gddegp(X, y, 1, [rays], [[[[1, 1]]]], **kw)
    np.testing.assert_array_equal(m.x_train_input, X)            # originals kept
    np.testing.assert_array_equal(m.rays_list_input[0], rays)
    same = gddegp(X, y, 1, [rays], [[[[1, 1]]]], normalization=m.normalization, **kw)
    p = np.array([0.3, 0.1, 0.0, -2.0])
    Xt = rng.uniform(0, 1, (5, D))
    np.testing.assert_allclose(same.predict(Xt, p), m.predict(Xt, p), rtol=1e-12, atol=1e-14)
    with pytest.raises(ValueError, match="normalize=True"):
        gddegp(X, y, 1, [rays], [[[[1, 1]]]], derivative_locations=[list(range(N))],
               normalize=False, normalization=m.normalization)
