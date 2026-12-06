"""SDEGP's y_train is DEGP's list form: [function values, one array per derivative at its locations].

Run with: python -m pytest tests/test_sdegp_list_interface.py
"""
import warnings

import numpy as np
import pytest

warnings.filterwarnings("ignore")
from jetgp.sdegp.sdegp import sdegp  # noqa: E402
from sdegp_lists import as_list  # noqa: E402

N, D = 24, 3


def _data():
    rng = np.random.default_rng(4)
    X = rng.random((N, D))
    y = np.sin(3 * X[:, 0]) + X[:, 1] ** 2 + X[:, 0] * X[:, 2]
    G = np.column_stack([3 * np.cos(3 * X[:, 0]) + X[:, 2], 2 * X[:, 1], X[:, 0]])
    return X, y, G


def _point(model):
    x0 = np.array([0.5 * (lo + hi) for lo, hi in model.bounds])
    x0[-1] = model.bounds[-1][1]
    return x0


def test_array_y_train_raises_with_the_list_form_in_the_message():
    X, y, G = _data()
    with pytest.raises(TypeError, match="list"):
        sdegp(X, y, n_order=1, m=4)
    with pytest.raises(TypeError, match="list"):   # the old positional call sdegp(X, y, grads, n_order, m)
        sdegp(X, y, G, 1, 4)


def test_function_values_and_array_count_are_checked():
    X, y, G = _data()
    with pytest.raises(ValueError, match="every training point"):
        sdegp(X, [y[:-1]] + as_list(y, G)[1:], n_order=1, m=4)
    with pytest.raises(ValueError, match=r"1 \+ 3 arrays"):
        sdegp(X, as_list(y, G)[:-1], n_order=1, m=4)
    with pytest.raises(ValueError, match="empty"):
        sdegp(X, [], n_order=1, m=4)


def test_values_follow_the_order_of_their_locations():
    X, y, G = _data()
    locs = [list(range(0, N, 2)), list(range(N)), list(range(5, N))]
    ref = sdegp(X, as_list(y, G, locs), n_order=1, m=4, derivative_locations=locs)
    perm = [loc[::-1] for loc in locs]            # same points, listed backwards
    rev = sdegp(X, as_list(y, G, perm), n_order=1, m=4, derivative_locations=perm)
    assert ref.slices == rev.slices
    x0 = _point(ref)
    assert ref.optimizer.nll_wrapper(x0) == rev.optimizer.nll_wrapper(x0)


def test_custom_partition_receives_the_padded_derivative_array():
    X, y, G = _data()
    locs = [list(range(0, N, 2)), list(range(N)), list(range(N))]
    seen = {}

    def partition(x, grads, m):
        seen["grads"] = grads.copy()
        return [list(range(k, N, m)) for k in range(m)]

    sdegp(X, as_list(y, G, locs), n_order=1, m=4, derivative_locations=locs, partition=partition)
    expected = G.copy()
    expected[1::2, 0] = np.nan
    np.testing.assert_array_equal(seen["grads"], expected)
