"""SDEGP with custom derivative sets: der_indices and derivative_locations.

Each SDEGP block must hold exactly the data a DEGP would get on the block's points, so the
sliced NLL is checked against a weighted sum of independent DEGP NLLs (normalize=False, so both
see the same scaling), and prediction against a DEGP built directly on the full data.
Run with: python -m pytest tests/test_sdegp_der_indices.py
"""
import warnings

import numpy as np
import pytest

warnings.filterwarnings("ignore")
from jetgp.full_degp.degp import degp  # noqa: E402
from jetgp.sdegp import sliced_partition as sp  # noqa: E402
from jetgp.sdegp.optimizer import Optimizer  # noqa: E402
from jetgp.sdegp.sdegp import sdegp  # noqa: E402
from sdegp_lists import as_list  # noqa: E402

N, D = 30, 3
# df/dx1 (all but four points), df/dx3 (points 0-9), d2f/dx1^2 (points 20-29)
DER_INDICES = [[[[1, 1]], [[3, 1]]], [[[1, 2]]]]
LOCS = [sorted(set(range(N)) - {3, 7, 11, 25}), list(range(10)), list(range(20, 30))]


def _data():
    rng = np.random.default_rng(1)
    X = rng.random((N, D))
    y = np.sin(3 * X[:, 0]) + X[:, 1] ** 2 + X[:, 0] * X[:, 2]
    cols = [3 * np.cos(3 * X[:, 0]) + X[:, 2], X[:, 0], -9 * np.sin(3 * X[:, 0])]
    G = np.full((N, 3), np.nan)
    for j, (col, loc) in enumerate(zip(cols, LOCS)):
        G[loc, j] = col[loc]
    return X, y, G


def _point(model):
    x0 = np.array([0.5 * (lo + hi) for lo, hi in model.bounds])
    x0[-1] = model.bounds[-1][1]
    return x0


@pytest.fixture(params=["balanced_kmeans", "slice"])
def model(request):
    X, y, G = _data()
    return sdegp(X, as_list(y, G, LOCS), n_order=2, m=5, normalize=False, partition=request.param,
                 der_indices=DER_INDICES, derivative_locations=LOCS)


def test_blocks_hold_only_listed_derivatives(model):
    for i in range(model.num_submodels):
        S = set(model.function_locations[i])
        for j, locs in enumerate(model.derivative_locations[i]):
            assert locs == sorted(S & set(LOCS[j]))
            assert len(model.y_train[i][j + 1]) == len(locs)
            assert np.all(np.isfinite(model.y_train[i][j + 1]))


def test_nll_equals_weighted_degp_blocks(model):
    X, y, G = _data()
    flat = [idx for group in DER_INDICES for idx in group]
    x0 = _point(model)
    ref = 0.0
    for i in range(model.num_submodels):
        S = model.function_locations[i]
        pos = {g: k for k, g in enumerate(S)}
        dl = [[pos[g] for g in locs] for locs in model.derivative_locations[i]]
        keep = [j for j, locs in enumerate(dl) if locs]   # DEGP needs points for each derivative
        yb = [y[S].reshape(-1, 1)] + [G[[S[k] for k in dl[j]], j].reshape(-1, 1) for j in keep]
        block = degp(X[S], yb, n_order=2, n_bases=D, der_indices=[[flat[j] for j in keep]],
                     derivative_locations=[dl[j] for j in keep], normalize=False)
        ref += model.submodel_weights[i] * block.optimizer.nll_wrapper(x0)
    assert model.optimizer.nll_wrapper(x0) == pytest.approx(ref, rel=1e-12)


def test_local_and_global_kernel_paths_agree(model):
    x0 = _point(model)
    glob = Optimizer(model)
    glob._inner = None
    assert model.submodel_views is not None
    nll_l, grad_l = model.optimizer.nll_and_grad(x0)
    nll_g, grad_g = glob.nll_and_grad(x0)
    assert nll_l == nll_g
    np.testing.assert_allclose(grad_l, grad_g, rtol=1e-6, atol=1e-10)


def test_gradient_matches_finite_differences():
    X, y, G = _data()
    model = sdegp(X, as_list(y, G, LOCS), n_order=2, m=5, der_indices=DER_INDICES,
                  derivative_locations=LOCS)
    x0 = _point(model)
    _, grad = model.optimizer.nll_and_grad(x0)
    h = 1e-4
    fd = np.array([(model.optimizer.nll_wrapper(x0 + h * e) - model.optimizer.nll_wrapper(x0 - h * e))
                   / (2 * h) for e in np.eye(len(x0))])
    assert np.max(np.abs(grad - fd)) < 1e-5 * np.max(np.abs(grad))


def test_prediction_equals_direct_degp(model):
    X, y, G = _data()
    full = degp(X, [y.reshape(-1, 1)] + [G[loc, j].reshape(-1, 1) for j, loc in enumerate(LOCS)],
                n_order=2, n_bases=D, der_indices=DER_INDICES, derivative_locations=LOCS,
                normalize=False)
    Xt = np.random.default_rng(2).random((20, D))
    x0 = _point(model)
    np.testing.assert_array_equal(
        np.ravel(model.predict(Xt, x0, calc_cov=False, return_deriv=False)),
        np.ravel(full.predict(Xt, x0, calc_cov=False, return_deriv=False)))


def test_defaults_equal_explicit_full_derivative_set():
    X, y, G = _data()
    g = np.column_stack([3 * np.cos(3 * X[:, 0]) + X[:, 2], 2 * X[:, 1], X[:, 0]])
    a = sdegp(X, as_list(y, g), n_order=1, m=5)
    b = sdegp(X, as_list(y, g), n_order=1, m=5, der_indices=[[[[1, 1]], [[2, 1]], [[3, 1]]]],
              derivative_locations=[list(range(N))] * 3)
    assert a.slices == b.slices and a.partition_edges == b.partition_edges
    x0 = _point(a)
    assert a.optimizer.nll_wrapper(x0) == b.optimizer.nll_wrapper(x0)


def test_sensitivity_uses_listed_points_only():
    X, _, G = _data()
    S = sp._sensitivity(X, G, DER_INDICES, LOCS)
    assert S[0] == pytest.approx(np.mean(G[LOCS[0], 0] ** 2))
    assert np.isnan(S[1])                                  # no df/dx2
    assert S[2] == pytest.approx(np.mean(G[LOCS[1], 1] ** 2))
    assert sp._most_sensitive(S) == 0


def test_coordinates_without_first_order_data_get_mean_sensitivity():
    np.testing.assert_array_equal(sp._scaling(np.array([4.0, np.nan, 1.0])), [4.0, 2.5, 1.0])
    np.testing.assert_array_equal(sp._scaling(np.array([np.nan, np.nan])), [1.0, 1.0])
    S = np.array([4.0, 2.0, 1.0])
    assert sp._scaling(S) is S


def test_slice_cuts_along_most_sensitive_observed_coordinate():
    X, y, G = _data()
    # only df/dx3 observed: slicing must use x3 even though x1 dominates the function
    model = sdegp(X, as_list(y, G[:, 1:2], [LOCS[1]]), n_order=1, m=4, partition="slice",
                  der_indices=[[[[3, 1]]]], derivative_locations=[LOCS[1]])
    assert model.slice_dim == 2


@pytest.mark.parametrize("kwargs, derivs, match", [
    (dict(der_indices=[[[[1, 1]], [[3, 1]]]]), [N, N, N], r"1 \+ 2 arrays"),
    (dict(der_indices=[[[[1, 2]]]]), [N], "order 2 > n_order=1"),
    (dict(der_indices=[[[[1, 1]], [[1, 1]]]]), [N, N], "more than once"),
    (dict(der_indices=[[[[4, 1]]]]), [N], "Invalid derivative"),
    (dict(der_indices=[[[[1, 1]]]], derivative_locations=[[]]), [0], "empty"),
    (dict(der_indices=[[[[1, 1]]]], derivative_locations=[[0, N]]), [2], "distinct point indices"),
    (dict(der_indices=[[[[1, 1]]]], derivative_locations=[[0, 0]]), [2], "distinct point indices"),
    (dict(der_indices=[[[[1, 1]]]], derivative_locations=[[0], [1]]), [1], "one list per derivative"),
    (dict(der_indices=[[[[1, 1]]]], derivative_locations=[[0, 1, 2]]), [2], "has 2 values"),
])
def test_invalid_derivative_specs_raise(kwargs, derivs, match):
    X, y, _ = _data()
    with pytest.raises(ValueError, match=match):
        sdegp(X, [y] + [np.ones(k) for k in derivs], n_order=1, m=4, **kwargs)


def test_nan_at_listed_location_raises():
    X, y, G = _data()
    with pytest.raises(ValueError, match="non-finite"):
        locs = [LOCS[0], LOCS[1] + [15], LOCS[2]]
        sdegp(X, as_list(y, G, locs), n_order=2, m=5, der_indices=DER_INDICES,
              derivative_locations=locs)
    with pytest.raises(ValueError, match="derivative_locations"):
        sdegp(X, as_list(y, G), n_order=2, m=5, der_indices=DER_INDICES)   # NaN values need locations


# --- function values only (n_order=0), as DEGP; stored params; slow kernel path -------------

def test_order_zero_matches_degp_n_order_zero():
    X, y, _ = _data()
    for part in ["balanced_kmeans", "slice"]:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = sdegp(X, [y], n_order=0, m=4, partition=part)
        assert any("No first-order derivatives" in str(w.message) for w in caught) == (part == "slice")
        assert all(len(locs) == 0 for locs in model.derivative_locations)
        x0 = _point(model)
        glob = Optimizer(model)
        glob._inner = None
        nll_l, grad_l = model.optimizer.nll_and_grad(x0)
        nll_g, grad_g = glob.nll_and_grad(x0)
        assert nll_l == nll_g
        np.testing.assert_allclose(grad_l, grad_g, rtol=1e-10)
        h = 1e-4
        fd = np.array([(model.optimizer.nll_wrapper(x0 + h * e) - model.optimizer.nll_wrapper(x0 - h * e))
                       / (2 * h) for e in np.eye(len(x0))])
        assert np.max(np.abs(grad_l - fd)) < 1e-5 * np.max(np.abs(grad_l))
        full = degp(X, [y.reshape(-1, 1)], n_order=0, n_bases=D, der_indices=None)
        Xt = np.random.default_rng(2).random((10, D))
        for u, v in zip(model.predict(Xt, x0, calc_cov=True), full.predict(Xt, x0, calc_cov=True)):
            np.testing.assert_array_equal(u, v)


def test_order_zero_rejects_derivatives():
    X, y, G = _data()
    with pytest.raises(ValueError, match="n_order=0 takes no derivatives"):
        sdegp(X, as_list(y, G, LOCS), n_order=0, m=4)
    with pytest.raises(ValueError, match="n_order=0 takes no derivatives"):
        sdegp(X, [y], n_order=0, m=4, der_indices=[[[[1, 1]]]])


def test_slow_kernel_path_gradient_matches_fast_path():
    """The gradient's slow path (no precomputed plans) builds each block's dK on the block's own
    points, like the fast path."""
    X, y, G = _data()
    model = sdegp(X, as_list(y, G, LOCS), n_order=2, m=5, der_indices=DER_INDICES,
                  derivative_locations=LOCS)
    x0 = _point(model)
    fast = Optimizer(model)
    fast._inner = None
    slow = Optimizer(model)
    slow._inner = None
    slow._kernel_plans = None
    nll_f, grad_f = fast.nll_and_grad(x0)
    nll_s, grad_s = slow.nll_and_grad(x0)
    assert nll_s == pytest.approx(nll_f, rel=1e-12)
    np.testing.assert_allclose(grad_s, grad_f, rtol=1e-8)
    np.testing.assert_allclose(slow.nll_grad(x0), grad_f, rtol=1e-8)


def test_optimize_hyperparameters_stores_params():
    X, y, G = _data()
    model = sdegp(X, as_list(y, G, LOCS), n_order=2, m=5, der_indices=DER_INDICES,
                  derivative_locations=LOCS)
    p = model.optimize_hyperparameters(optimizer="lbfgs", n_restart_optimizer=1)
    np.testing.assert_array_equal(model.params, p)
