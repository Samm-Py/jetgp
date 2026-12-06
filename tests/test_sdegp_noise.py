"""SDEGP with known observation noise (sigma_data) and full predictive covariance, as in DEGP.

sigma_data follows DEGP's order (function values at every point, then each derivative at its
derivative_locations, in the order given). Each block adds its observations' noise to its K,
so the sliced NLL must equal a weighted sum of DEGP NLLs on the blocks with their noise
(normalize=False), prediction must equal a DEGP built directly with the same noise, and a
change of units (y -> c y, x -> a x) must leave the normalized NLL unchanged.
Run with: python -m pytest tests/test_sdegp_noise.py
"""
import warnings

import numpy as np
import pytest

warnings.filterwarnings("ignore")
from jetgp.full_degp.degp import degp  # noqa: E402
from jetgp.sdegp.optimizer import Optimizer  # noqa: E402
from jetgp.sdegp.sdegp import sdegp  # noqa: E402
from sdegp_lists import as_list  # noqa: E402

N, D = 30, 3
DER_INDICES = [[[[1, 1]], [[3, 1]]]]
# given out of order on purpose: sigma_data follows the order given
LOCS = [[29, 0, 5] + [i for i in range(1, 29) if i not in (3, 5, 7, 11, 25)], [9, 2, 0, 4, 6, 8, 1]]


def _data(c=1.0, a=1.0):
    rng = np.random.default_rng(3)
    X = rng.random((N, D))
    f = np.sin(3 * X[:, 0]) + X[:, 1] ** 2 + X[:, 0] * X[:, 2]
    cols = [3 * np.cos(3 * X[:, 0]) + X[:, 2], X[:, 0]]
    G = np.full((N, 2), np.nan)
    for j, loc in enumerate(LOCS):
        G[loc, j] = (c / a) * cols[j][loc]
    noise = np.concatenate([0.01 + 0.02 * rng.random(N)]
                           + [0.05 + 0.1 * rng.random(len(loc)) for loc in LOCS])
    noise_units = np.concatenate([c * noise[:N], (c / a) * noise[N:]])
    return a * X, c * f, G, noise_units


def _point(model):
    x0 = np.array([0.5 * (lo + hi) for lo, hi in model.bounds])
    x0[-1] = -3.0
    return x0


@pytest.fixture(params=["balanced_kmeans", "slice"])
def model(request):
    X, y, G, noise = _data()
    return sdegp(X, as_list(y, G, LOCS), n_order=1, m=5, normalize=False, partition=request.param,
                 der_indices=DER_INDICES, derivative_locations=LOCS, sigma_data=noise)


def test_nll_equals_weighted_degp_blocks_with_noise(model):
    X, y, G, noise = _data()
    by_point = model._noise_by_point
    x0 = _point(model)
    flat = DER_INDICES[0]
    ref = 0.0
    for i in range(model.num_submodels):
        S = model.function_locations[i]
        pos = {g: k for k, g in enumerate(S)}
        dl = [[pos[g] for g in locs] for locs in model.derivative_locations[i]]
        keep = [j for j, locs in enumerate(dl) if locs]
        yb = [y[S].reshape(-1, 1)] + [G[[S[k] for k in dl[j]], j].reshape(-1, 1) for j in keep]
        sb = np.concatenate([by_point[S, 0]] + [by_point[[S[k] for k in dl[j]], j + 1] for j in keep])
        block = degp(X[S], yb, n_order=1, n_bases=D, der_indices=[[flat[j] for j in keep]],
                     derivative_locations=[dl[j] for j in keep], normalize=False, sigma_data=sb)
        ref += model.submodel_weights[i] * block.optimizer.nll_wrapper(x0)
    assert model.optimizer.nll_wrapper(x0) == pytest.approx(ref, rel=1e-12)


def test_noise_by_point_follows_the_given_order(model):
    _, _, _, noise = _data()
    np.testing.assert_array_equal(model._noise_by_point[:, 0], noise[:N])
    offset = N
    for j, loc in enumerate(LOCS):
        np.testing.assert_array_equal(model._noise_by_point[loc, j + 1], noise[offset:offset + len(loc)])
        offset += len(loc)


def test_local_and_global_kernel_paths_agree_with_noise(model):
    x0 = _point(model)
    glob = Optimizer(model)
    glob._inner = None
    nll_l, grad_l = model.optimizer.nll_and_grad(x0)
    nll_g, grad_g = glob.nll_and_grad(x0)
    assert nll_l == nll_g
    np.testing.assert_allclose(grad_l, grad_g, rtol=1e-6, atol=1e-10)


@pytest.mark.parametrize("normalize", [False, True])
def test_prediction_equals_direct_degp_with_noise(normalize):
    X, y, G, noise = _data()
    model = sdegp(X, as_list(y, G, LOCS), n_order=1, m=5, normalize=normalize, der_indices=DER_INDICES,
                  derivative_locations=LOCS, sigma_data=noise)
    # the reference DEGP gets each derivative in sorted point order (as SDEGP's prediction model
    # does, so the comparison is exact) with its noise reordered here, independently of SDEGP
    locs_sorted = [sorted(loc) for loc in LOCS]
    noise_sorted, offset = [noise[:N]], N
    for loc in LOCS:
        noise_sorted.append(noise[offset:offset + len(loc)][np.argsort(loc)])
        offset += len(loc)
    full = degp(X, [y.reshape(-1, 1)] + [G[loc, j].reshape(-1, 1) for j, loc in enumerate(locs_sorted)],
                n_order=1, n_bases=D, der_indices=DER_INDICES, derivative_locations=locs_sorted,
                normalize=normalize, sigma_data=np.concatenate(noise_sorted))
    Xt = np.random.default_rng(4).random((15, D))
    x0 = _point(model)
    mean_s, var_s = model.predict(Xt, x0, calc_cov=True)
    mean_f, var_f = full.predict(Xt, x0, calc_cov=True)
    np.testing.assert_array_equal(mean_s, mean_f)
    np.testing.assert_array_equal(var_s, var_f)
    cov_s = model.predict(Xt, x0, calc_cov=True, return_full_cov=True)[2]
    cov_f = full.predict(Xt, x0, calc_cov=True, return_full_cov=True)[2]
    assert np.shape(cov_s) == (15, 15)
    np.testing.assert_array_equal(cov_s, cov_f)


def test_noise_changes_the_likelihood():
    X, y, G, noise = _data()
    kw = dict(n_order=1, m=5, der_indices=DER_INDICES, derivative_locations=LOCS)
    a, b = sdegp(X, as_list(y, G, LOCS), **kw), sdegp(X, as_list(y, G, LOCS), sigma_data=noise, **kw)
    x0 = _point(a)
    assert a.optimizer.nll_wrapper(x0) != b.optimizer.nll_wrapper(x0)


def test_units_invariance_with_noise():
    kw = dict(n_order=1, m=5, der_indices=DER_INDICES, derivative_locations=LOCS)
    X1, y1, G1, s1 = _data()
    X2, y2, G2, s2 = _data(c=10.0, a=3.0)
    m1 = sdegp(X1, as_list(y1, G1, LOCS), sigma_data=s1, **kw)
    m2 = sdegp(X2, as_list(y2, G2, LOCS), sigma_data=s2, **kw)
    x0 = _point(m1)
    for q1, q2 in zip(m1.submodel_noise_sq, m2.submodel_noise_sq):
        np.testing.assert_allclose(q1, q2, rtol=1e-12)
    assert m1.optimizer.nll_wrapper(x0) == pytest.approx(m2.optimizer.nll_wrapper(x0), rel=1e-10)


@pytest.mark.parametrize("bad, match", [
    (np.full(10, 0.1), "one noise standard deviation per observation"),
    ("negative", "non-negative"),
])
def test_invalid_noise_raises(bad, match):
    X, y, G, noise = _data()
    if isinstance(bad, str):
        bad = noise.copy()
        bad[3] = -0.1
    with pytest.raises(ValueError, match=match):
        sdegp(X, as_list(y, G, LOCS), n_order=1, m=5, der_indices=DER_INDICES, derivative_locations=LOCS,
              sigma_data=bad)
