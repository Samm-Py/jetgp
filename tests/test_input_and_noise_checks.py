"""Five places that quietly gave a wrong number until 2026-12-28.

nrmse compared every pair of values when one array was (n, 1) and the other (n,); WDEGP's predict(mode='full') ignored
sigma_data; WDEGP returned standard deviations as variances (values-only models with several submodels, and the
submodels' own with return_submodels=True); and all models but SDEGP accepted derivative data that did not match
derivative_locations, as long as the total length was right.
"""
import warnings

import numpy as np
import pytest

from jetgp import utils
from jetgp.full_ddegp.ddegp import ddegp
from jetgp.full_degp.degp import degp
from jetgp.full_gddegp.gddegp import gddegp
from jetgp.wdegp.wdegp import wdegp

N, D = 12, 2
FIRST = [[[[1, 1]], [[2, 1]]]]
HALVES = [list(range(0, N, 2)), list(range(1, N, 2))]
ALL = list(range(N))
P = np.array([0.1, -0.2, 0.0, -4.0])
R = np.linalg.qr(np.random.default_rng(1).normal(size=(D, D)))[0]


def _data():
    rng = np.random.default_rng(0)
    X, XT = rng.random((N, D)) * [4.0, 0.5], rng.random((7, D)) * [4.0, 0.5]
    y = (np.sin(X[:, 0]) + 3 * X[:, 1] ** 2).reshape(-1, 1)
    G = np.column_stack([np.cos(X[:, 0]), 6 * X[:, 1]])
    return X, XT, y, G


def _quiet(make, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return make(*args, **kw)


# --- nrmse ------------------------------------------------------------------------------------------------------------

def test_nrmse_compares_a_column_with_a_flat_array_value_by_value():
    y = np.array([3.0, 5.0, 2.0, 7.0])
    p = np.array([2.5, 5.5, 2.0, 8.0])
    assert utils.nrmse(y.reshape(-1, 1), y) == 0.0
    for a, b in ((y.reshape(-1, 1), p), (y, p.reshape(1, -1)), (y.reshape(-1, 1), p.reshape(1, -1))):
        assert utils.nrmse(a, b) == utils.nrmse(y, p)
    grid = np.arange(6.0).reshape(2, 3)
    assert utils.nrmse(grid, grid) == 0.0
    assert utils.nrmse(y, y.mean(), norm_type="std") == 1.0         # one number for every value: no ambiguity


@pytest.mark.parametrize("shape", [(3,), (2, 2), (4, 4)])
def test_nrmse_refuses_arrays_of_different_shapes(shape):
    with pytest.raises(ValueError, match="different shapes"):
        utils.nrmse(np.arange(4.0), np.zeros(shape))


# --- WDEGP: known noise -----------------------------------------------------------------------------------------------

def _two_submodels(kind, sigma_data=None, normalize=True):
    X, XT, y, G = _data()
    if kind != "degp":
        G = G @ R                                                  # derivatives along the columns of R
    kw = dict(submodel_type=kind, normalize=normalize, sigma_data=sigma_data)
    if kind == "ddegp":
        kw["rays"] = R.copy()
    elif kind == "gddegp":
        kw["rays_list"] = [[np.tile(R[:, [j]], (1, len(h))) for j in range(D)] for h in HALVES]
    ys = [[y, G[h, :1], G[h, 1:]] for h in HALVES]
    return wdegp(X, ys, 1, D, [FIRST] * 2, derivative_locations=[[h, h] for h in HALVES], **kw)


def _noise():
    """Known noise of the values, the same in both submodels, and of every derivative at every point."""
    rng = np.random.default_rng(2)
    values, derivatives = 0.02 + 0.05 * rng.random(N), 0.1 + 0.3 * rng.random((N, D))
    per_submodel = [np.r_[values, derivatives[h, 0], derivatives[h, 1]] for h in HALVES]
    return values, derivatives, np.concatenate(per_submodel)


@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("kind", ["degp", "ddegp", "gddegp"])
def test_full_mode_uses_the_known_noise(kind, normalize):
    X, XT, y, G = _data()
    values, derivatives, sigma = _noise()
    w = _two_submodels(kind, sigma, normalize)
    got = w.predict(XT, P, calc_cov=True, mode="full")

    kw = dict(normalize=normalize, sigma_data=np.r_[values, derivatives[:, 0], derivatives[:, 1]])
    if kind == "degp":
        m = degp(X, [y, G[:, :1], G[:, 1:]], 1, D, FIRST, [ALL, ALL], **kw)
    else:
        ys = [y, (G @ R)[:, :1], (G @ R)[:, 1:]]
        m = (ddegp(X, ys, 1, FIRST, R.copy(), [ALL, ALL], **kw) if kind == "ddegp" else
             gddegp(X, ys, 1, [np.tile(R[:, [j]], (1, N)) for j in range(D)], FIRST, [ALL, ALL], **kw))
    want = m.predict(XT, P, calc_cov=True)
    for a, b in zip(got, want):
        np.testing.assert_allclose(np.ravel(a), np.ravel(b), rtol=1e-7)

    without = _two_submodels(kind, None, normalize).predict(XT, P, calc_cov=True, mode="full")
    assert np.abs(np.ravel(got[0]) - np.ravel(without[0])).max() > 1e-3


def test_a_value_has_one_noise_in_all_submodels():
    _, _, sigma = _noise()
    _two_submodels("degp", sigma)
    second = N + 2 * len(HALVES[0])                                # where the second submodel's values start
    sigma[second + 3] *= 2
    with pytest.raises(ValueError, match="submodel 1.*training point 3"):
        _two_submodels("degp", sigma)


# --- WDEGP: variances, not standard deviations ------------------------------------------------------------------------

def test_values_only_wdegp_returns_a_variance_for_any_number_of_submodels():
    X, XT, y, _ = _data()
    want = np.ravel(degp(X, [y], 0, D, None).predict(XT, P, calc_cov=True)[1])
    for k in (1, 2, 3):
        got = wdegp(X, [[y]] * k, 0, D, [[]] * k, [[]] * k).predict(XT, P, calc_cov=True)[1]
        np.testing.assert_allclose(np.ravel(got), want, rtol=1e-9)


@pytest.mark.parametrize("return_deriv", [False, True])
def test_the_submodels_come_with_their_variances(return_deriv):
    X, XT, y, G = _data()
    kw = dict(calc_cov=True, return_deriv=return_deriv)
    _, _, _, variances = _two_submodels("degp").predict(XT, P, return_submodels=True, **kw)
    for h, got in zip(HALVES, variances):
        want = degp(X, [y, G[h, :1], G[h, 1:]], 1, D, FIRST, [h, h]).predict(XT, P, **kw)[1]
        np.testing.assert_allclose(np.ravel(got), np.ravel(want), rtol=1e-7)


# --- derivative data that does not match derivative_locations ---------------------------------------------------------

SEVEN = list(range(7))


def _build(kind, ys, locs):
    X = _data()[0]
    if kind == "degp":
        return degp(X, ys, 1, D, FIRST, locs)
    if kind == "ddegp":
        return ddegp(X, ys, 1, FIRST, np.eye(D), locs)
    if kind == "gddegp":
        return gddegp(X, ys, 1, [np.tile(np.eye(D)[:, [j]], (1, len(locs[j]))) for j in range(D)], FIRST, locs)
    return wdegp(X, [ys], 1, D, [FIRST], [locs])


@pytest.mark.parametrize("kind", ["degp", "ddegp", "gddegp", "wdegp"])
def test_derivative_data_must_match_its_locations(kind):
    _, _, y, G = _data()
    locs = [SEVEN, ALL]
    _build(kind, [y, G[:7, :1], G[:, 1:]], locs)
    with pytest.raises(ValueError, match=r"y_train\[1\] has 12 values but derivative_locations\[0\] lists 7 points"):
        _build(kind, [y, G[:, :1], G[:7, 1:]], locs)                # swapped: the total length is right
    with pytest.raises(ValueError, match=r"y_train\[2\] has 5 values"):
        _build(kind, [y, G[:7, :1], G[:5, 1:]], locs)
    with pytest.raises(ValueError, match="one value per training point"):
        _build(kind, [y[:-1], G[:7, :1], G[:, 1:]], locs)
    with pytest.raises(ValueError, match="1 \\+ 2 arrays"):
        _build(kind, [y, G[:7, :1]], locs)
    with pytest.raises(ValueError, match="one list per derivative"):
        _build(kind, [y, G[:7, :1], G[:, 1:]], [SEVEN, ALL, ALL])
