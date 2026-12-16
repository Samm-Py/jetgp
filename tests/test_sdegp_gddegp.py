"""SDEGP with submodel_type='gddegp': directional derivatives along rays given per point, as in GDDEGP.

Each block is a full GDDEGP model on its points (block_models). Checks:
- Given the same ray at every point, 'gddegp' must reproduce 'ddegp', which runs on different
  code (per-block views with DEGP-style assembly), including known noise and second order.
- normalize=True equals GDDEGP blocks on data normalized by the global statistics (rays divided
  by sigma_x, derivatives by sigma_y).
- rays_list follows derivative_locations in the order given; prediction equals a GDDEGP built
  directly; a failing block makes the whole likelihood fail.
Run with: python -m pytest tests/test_sdegp_gddegp.py
"""
import warnings

import numpy as np
import pytest

warnings.filterwarnings("ignore")
import jetgp.nugget as nugget  # noqa: E402
from jetgp.full_gddegp.gddegp import gddegp  # noqa: E402
from jetgp.sdegp.sdegp import sdegp  # noqa: E402
from sdegp_lists import as_list  # noqa: E402

N, D, Q = 30, 3, 2
FIRST = [[[[1, 1]], [[2, 1]]]]
LOCS = [[29, 0, 5] + [i for i in range(1, 29) if i not in (3, 5, 7, 11, 25)], [9, 2, 0, 4, 6, 8, 1]]


def _f_grad(X):
    y = np.sin(3 * X[:, 0]) + X[:, 1] ** 2 + X[:, 0] * X[:, 2]
    g = np.column_stack([3 * np.cos(3 * X[:, 0]) + X[:, 2], 2 * X[:, 1], X[:, 0]])
    return y, g


def _data(per_point=True, locs=None):
    """X, y, rays_list in the order of locs, and the matching derivative values."""
    rng = np.random.default_rng(3)
    X = rng.random((N, D))
    y, g = _f_grad(X)
    locs = locs or [list(range(N))] * Q
    if per_point:
        rays = []
        for loc in locs:
            R = rng.standard_normal((D, len(loc)))
            rays.append(R / np.linalg.norm(R, axis=0))
    else:  # the same ray at every point
        R = np.random.default_rng(7).standard_normal((D, Q))
        R /= np.linalg.norm(R, axis=0)
        rays = [np.tile(R[:, [p]], (1, len(loc))) for p, loc in enumerate(locs)]
    vals = [np.sum(g[loc].T * r, axis=0) for loc, r in zip(locs, rays)]
    return X, y, rays, vals


def _x0(model, log10_noise=-1.0):
    x0 = np.array([0.5 * (lo + hi) for lo, hi in model.bounds])
    x0[-1] = log10_noise
    return x0


def _ylist(y, vals):
    return [y.reshape(-1, 1)] + [v.reshape(-1, 1) for v in vals]


@pytest.mark.parametrize("kernel, nu", [("SE", None), ("RQ", None), ("Matern", 2)])
@pytest.mark.parametrize("normalize", [True, False])
def test_same_ray_everywhere_reproduces_ddegp(kernel, nu, normalize):
    X, y, rays, vals = _data(per_point=False, locs=LOCS)
    kw = dict(n_order=1, m=5, normalize=normalize, der_indices=FIRST, derivative_locations=LOCS,
              kernel=kernel, smoothness_parameter=nu)
    a = sdegp(X, _ylist(y, vals), submodel_type="gddegp", rays_list=rays, **kw)
    b = sdegp(X, _ylist(y, vals), submodel_type="ddegp", rays=np.column_stack([r[:, 0] for r in rays]), **kw)
    assert a.slices == b.slices
    x0 = _x0(a)
    (na, ga), (nb, gb) = a.optimizer.nll_and_grad(x0), b.optimizer.nll_and_grad(x0)
    assert na == pytest.approx(nb, rel=1e-11)
    np.testing.assert_allclose(ga, gb, rtol=1e-9, atol=1e-11 * np.abs(gb).max())
    assert a.optimizer.nll_wrapper(x0) == pytest.approx(na, rel=1e-13)


def test_same_ray_everywhere_reproduces_ddegp_with_noise_and_second_order():
    rng = np.random.default_rng(5)
    X = rng.random((N, D))
    y, g = _f_grad(X)
    r = rng.standard_normal(D)
    r /= np.linalg.norm(r)
    H = np.zeros((N, D, D))
    H[:, 0, 0] = -9 * np.sin(3 * X[:, 0])
    H[:, 1, 1] = 2.0
    H[:, 0, 2] = H[:, 2, 0] = 1.0
    der = [[[[1, 1]]], [[[1, 2]]]]
    vals = [g @ r, np.einsum('nij,i,j->n', H, r, r)]
    noise = np.concatenate([0.01 + 0.02 * rng.random(N), 0.05 + 0.1 * rng.random(2 * N)])
    kw = dict(n_order=2, m=4, der_indices=der, sigma_data=noise)
    a = sdegp(X, _ylist(y, vals), submodel_type="gddegp", rays_list=[np.tile(r[:, None], (1, N))], **kw)
    b = sdegp(X, _ylist(y, vals), submodel_type="ddegp", rays=r[:, None], **kw)
    x0 = _x0(a)
    (na, ga), (nb, gb) = a.optimizer.nll_and_grad(x0), b.optimizer.nll_and_grad(x0)
    assert na == pytest.approx(nb, rel=1e-11)
    np.testing.assert_allclose(ga, gb, rtol=1e-9, atol=1e-11 * np.abs(gb).max())


def test_normalization_follows_gddegp():
    """normalize=True equals GDDEGP blocks built here on globally normalized data."""
    X, y, rays, vals = _data(locs=LOCS)
    model = sdegp(X, _ylist(y, vals), n_order=1, m=5, submodel_type="gddegp", rays_list=rays,
                  der_indices=FIRST, derivative_locations=LOCS)
    mu_x, sd_x, mu_y, sd_y = X.mean(0), X.std(0), y.mean(), y.std()
    by_point = []
    for loc, r, v in zip(LOCS, rays, vals):
        R, V = np.full((N, D), np.nan), np.full(N, np.nan)
        R[loc], V[loc] = r.T / sd_x, v / sd_y
        by_point.append((R, V))
    x0 = _x0(model)
    ref_nll, ref_grad = 0.0, np.zeros(len(x0))
    for i in range(model.num_submodels):
        S = model.function_locations[i]
        local = {p: k for k, p in enumerate(S)}
        locs = [[p for p in S if not np.isnan(V[p])] for _, V in by_point]
        block = gddegp((X[S] - mu_x) / sd_x, [((y[S] - mu_y) / sd_y).reshape(-1, 1)]
                       + [V[l].reshape(-1, 1) for (_, V), l in zip(by_point, locs)], 1,
                       [R[l].T for (R, _), l in zip(by_point, locs)], FIRST,
                       derivative_locations=[[local[p] for p in l] for l in locs], normalize=False)
        v, g = block.optimizer.nll_and_grad(x0)
        ref_nll += model.submodel_weights[i] * v
        ref_grad += model.submodel_weights[i] * np.asarray(g)
    nll, grad = model.optimizer.nll_and_grad(x0)
    assert nll == pytest.approx(ref_nll, rel=1e-12)
    np.testing.assert_allclose(grad, ref_grad, rtol=1e-10, atol=1e-12 * np.abs(ref_grad).max())


def test_rays_follow_the_order_of_derivative_locations():
    X, y, rays, vals = _data(locs=LOCS)
    ref = sdegp(X, _ylist(y, vals), n_order=1, m=5, submodel_type="gddegp", rays_list=rays,
                der_indices=FIRST, derivative_locations=LOCS)
    rev = sdegp(X, _ylist(y, [v[::-1] for v in vals]), n_order=1, m=5, submodel_type="gddegp",
                rays_list=[r[:, ::-1] for r in rays], der_indices=FIRST,
                derivative_locations=[loc[::-1] for loc in LOCS])
    x0 = _x0(ref)
    assert ref.optimizer.nll_wrapper(x0) == rev.optimizer.nll_wrapper(x0)


@pytest.mark.parametrize("normalize", [False, True])
def test_prediction_equals_direct_gddegp(normalize):
    X, y, rays, vals = _data(locs=LOCS)
    model = sdegp(X, _ylist(y, vals), n_order=1, m=5, normalize=normalize, submodel_type="gddegp",
                  rays_list=rays, der_indices=FIRST, derivative_locations=LOCS)
    order = [np.argsort(loc) for loc in LOCS]
    full = gddegp(X, [y.reshape(-1, 1)] + [v[o].reshape(-1, 1) for v, o in zip(vals, order)], 1,
                  [r[:, o] for r, o in zip(rays, order)], FIRST,
                  derivative_locations=[sorted(loc) for loc in LOCS], normalize=normalize)
    Xt = np.random.default_rng(4).random((15, D))
    x0 = _x0(model, -3.0)
    rp = [np.random.default_rng(6).standard_normal((D, 15)) for _ in range(Q)]
    for kw in (dict(calc_cov=True), dict(calc_cov=True, return_full_cov=True),
               dict(calc_cov=True, return_deriv=True, rays_predict=rp)):
        for s, f in zip(model.predict(Xt, x0, **kw), full.predict(Xt, x0, **kw)):
            np.testing.assert_array_equal(s, f)


def test_a_failing_block_fails_the_likelihood(monkeypatch):
    monkeypatch.setattr(nugget, "EPS", 0.0)         # with the nugget this K factorizes
    X, y, rays, vals = _data()
    X[1] = X[0]                                     # a duplicated point: K singular without noise
    model = sdegp(X, _ylist(y, vals), n_order=1, m=4, submodel_type="gddegp", rays_list=rays,
                  partition=lambda x, g, m: [[0, 1] + list(range(2, N, 4))] +
                  [list(range(k, N, 4)) for k in (3, 4, 5)])
    x0 = _x0(model, log10_noise=-16.0)
    assert model.optimizer.nll_wrapper(x0) == 1e6
    nll, grad = model.optimizer.nll_and_grad(x0)
    assert nll == 1e6 and not np.any(grad)


@pytest.mark.parametrize("kwargs, match", [
    (dict(submodel_type="gddegp"), "needs rays_list"),
    (dict(submodel_type="gddegp", rays_list=[np.ones((D + 1, N))] * Q), "shape"),
    (dict(submodel_type="gddegp", rays_list=[np.ones((D, N - 1))] * Q), "columns"),
    (dict(submodel_type="gddegp", rays_list=[np.ones((D, N))] * Q, der_indices=[[[[1, 1]]]]), "entries"),
    (dict(rays_list=[np.ones((D, N))] * Q), "only used with submodel_type='gddegp'"),
    (dict(submodel_type="gddegp", rays_list=[np.ones((D, N))] * Q, rays=np.ones((D, Q))),
     "only used with submodel_type='ddegp'"),
    (dict(submodel_type="gddegp", rays_list=[np.ones((D, N))] * Q, partition="slice"), "slice"),
])
def test_invalid_configurations_raise(kwargs, match):
    X, y, rays, vals = _data()
    n = sum(len(g) for g in kwargs.get("der_indices", FIRST))
    with pytest.raises(ValueError, match=match):
        sdegp(X, _ylist(y, vals[:n]), n_order=1, m=4, **kwargs)


def test_function_values_only_and_rays_predict_elsewhere_raise():
    X, y, rays, vals = _data()
    with pytest.raises(ValueError, match="n_order >= 1"):
        sdegp(X, [y], n_order=0, m=4, submodel_type="gddegp", rays_list=rays)
    model = sdegp(X, as_list(y, _f_grad(X)[1]), n_order=1, m=4)
    with pytest.raises(ValueError, match="rays_predict"):
        model.predict(X[:3], _x0(model), rays_predict=rays)
