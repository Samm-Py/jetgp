"""DEGP normalization of known observation noise (sigma_data).

Normalized observations are y / std_y (function values) and dy * std_x^p / std_y (derivatives);
each noise standard deviation must scale like its observation. Checked entry by entry, with
derivatives observed at subsets of points, and through units invariance: y -> c y, x -> a x (with
derivatives and noise in matching units) must leave the normalized model, and its NLL, unchanged.
Run with: python -m pytest tests/test_degp_noise_normalization.py
"""
import warnings

import numpy as np
import pytest

warnings.filterwarnings("ignore")
from jetgp.full_degp.degp import degp  # noqa: E402

N, D = 12, 2
DER = [[[[1, 1]], [[2, 1]]]]


def _build(locs, c=1.0, a=1.0, sigma=None):
    rng = np.random.default_rng(0)
    X = rng.random((N, D))
    f = np.sin(3 * X[:, 0]) + X[:, 1] ** 2
    d1, d2 = 3 * np.cos(3 * X[:, 0]), 2 * X[:, 1]
    y = [c * f.reshape(-1, 1), (c / a) * d1[locs[0]].reshape(-1, 1),
         (c / a) * d2[locs[1]].reshape(-1, 1)]
    if sigma is None:
        sigma = np.concatenate([np.full(N, 0.05), np.full(len(locs[0]), 0.2),
                                np.full(len(locs[1]), 0.3)])
    s = np.concatenate([c * sigma[:N], (c / a) * sigma[N:]])
    return degp(a * X, y, n_order=1, n_bases=D, der_indices=DER, derivative_locations=locs,
                sigma_data=s), s


LOCS = {"all points": [list(range(N)), list(range(N))],
        "subsets": [list(range(8)), list(range(4, 12))]}


@pytest.mark.parametrize("locs", LOCS.values(), ids=LOCS.keys())
def test_each_noise_entry_scales_like_its_observation(locs):
    model, s = _build(locs)
    sy, sx = model.sigma_y[0, 0], model.sigmas_x[0]
    n1, n2 = len(locs[0]), len(locs[1])
    expected = np.concatenate([s[:N] / sy, s[N:N + n1] * sx[0] / sy, s[N + n1:] * sx[1] / sy])
    np.testing.assert_allclose(np.sqrt(model.sigma_data_sq_diag), expected, rtol=1e-14)
    assert len(expected) == N + n1 + n2


@pytest.mark.parametrize("locs", LOCS.values(), ids=LOCS.keys())
def test_units_invariance(locs):
    m1, _ = _build(locs)
    m2, _ = _build(locs, c=10.0, a=3.0)
    np.testing.assert_allclose(m1.y_train, m2.y_train, rtol=1e-12)
    np.testing.assert_allclose(m1.sigma_data_sq_diag, m2.sigma_data_sq_diag, rtol=1e-12)
    x0 = np.array([0.5 * (lo + hi) for lo, hi in m1.bounds])
    assert m1.optimizer.nll_wrapper(x0) == pytest.approx(m2.optimizer.nll_wrapper(x0), rel=1e-10)


def test_caller_sigma_data_is_not_modified():
    model, s = _build(LOCS["subsets"])
    s_before = s.copy()
    model, s2 = _build(LOCS["subsets"], sigma=s_before.copy())
    np.testing.assert_array_equal(s2, s_before)


def test_wrong_noise_length_raises():
    with pytest.raises(ValueError, match="one noise standard deviation per observation"):
        _build(LOCS["subsets"], sigma=np.full(3 * N, 0.1))
