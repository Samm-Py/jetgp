"""SDEGP with submodel_type='ddegp': directional derivatives along global rays, as in DDEGP.

Each block is a DDEGP on its points, so with normalize=False the sliced NLL and gradient must
equal the signed sum of full-DDEGP NLLs and gradients on the blocks; with normalize=True, the
same sum on data normalized by the global statistics (rays divided by sigma_x, derivatives by
sigma_y, as DDEGP does). Rays equal to the coordinate axes must give SDEGP's DEGP model, and
prediction must equal a full DDEGP built directly.
Run with: python -m pytest tests/test_sdegp_ddegp.py
"""
import warnings

import numpy as np
import pytest

warnings.filterwarnings("ignore")
from jetgp.full_ddegp.ddegp import ddegp  # noqa: E402
from jetgp.sdegp.optimizer import Optimizer  # noqa: E402
from jetgp.sdegp.sdegp import sdegp  # noqa: E402
from jetgp.sdegp.sliced_partition import balanced_kmeans_indices  # noqa: E402
from sdegp_lists import as_list  # noqa: E402

N, D, Q = 30, 3, 2
FIRST = [[[[1, 1]], [[2, 1]]]]
SECOND = [[[[1, 1]], [[2, 1]]], [[[1, 2]], [[1, 1], [2, 1]]]]   # adds D_r1^2 f and D_r1 D_r2 f
LOCS = [[29, 0, 5] + [i for i in range(1, 29) if i not in (3, 5, 7, 11, 25)], [9, 2, 0, 4, 6, 8, 1]]
KERNELS = [("SE", "anisotropic", None), ("RQ", "anisotropic", None),
           ("Matern", "anisotropic", 2), ("SE", "isotropic", None)]


def _rays():
    R = np.random.default_rng(7).standard_normal((D, Q))
    return R / np.linalg.norm(R, axis=0)


def _data(der_indices=FIRST, locs=None):
    """X, y, padded directional derivatives (NaN where unobserved), rays."""
    rng = np.random.default_rng(3)
    X = rng.random((N, D))
    y = np.sin(3 * X[:, 0]) + X[:, 1] ** 2 + X[:, 0] * X[:, 2]
    g = np.column_stack([3 * np.cos(3 * X[:, 0]) + X[:, 2], 2 * X[:, 1], X[:, 0]])
    H = np.zeros((N, D, D))
    H[:, 0, 0] = -9 * np.sin(3 * X[:, 0])
    H[:, 1, 1] = 2.0
    H[:, 0, 2] = H[:, 2, 0] = 1.0
    R = _rays()
    cols = []
    for idx in (i for group in der_indices for i in group):
        rays = [R[:, b - 1] for b, p in idx for _ in range(p)]
        cols.append(g @ rays[0] if len(rays) == 1 else np.einsum('nij,i,j->n', H, *rays))
    G = np.column_stack(cols)
    if locs is not None:
        for j, loc in enumerate(locs):
            G[[i for i in range(N) if i not in loc], j] = np.nan
    return X, y, G, R


def _point(model, log10_noise=-3.0):
    x0 = np.array([0.5 * (lo + hi) for lo, hi in model.bounds])
    x0[-1] = log10_noise
    return x0


def _block_sum(model, X, y, G, R, x0, der_indices, noise=None, **kernel):
    """Signed sum over the blocks of full-DDEGP (NLL, gradient), normalize=False."""
    flat = [i for group in der_indices for i in group]
    nll, grad = 0.0, np.zeros(len(x0))
    for i in range(model.num_submodels):
        S = model.function_locations[i]
        pos = {g: k for k, g in enumerate(S)}
        dl = [[pos[g] for g in locs] for locs in model.derivative_locations[i]]
        keep = [j for j, locs in enumerate(dl) if locs]
        yb = [y[S].reshape(-1, 1)] + [G[[S[k] for k in dl[j]], j].reshape(-1, 1) for j in keep]
        sb = None
        if noise is not None:
            sb = np.concatenate([noise[S, 0]] + [noise[[S[k] for k in dl[j]], j + 1] for j in keep])
        block = ddegp(X[S], yb, n_order=model.n_order, der_indices=[[flat[j] for j in keep]],
                      rays=R, derivative_locations=[dl[j] for j in keep], normalize=False,
                      sigma_data=sb, **kernel)
        v, g = block.optimizer.nll_and_grad(x0)
        nll += model.submodel_weights[i] * v
        grad += model.submodel_weights[i] * np.asarray(g)
    return nll, grad


@pytest.mark.parametrize("kernel, kernel_type, nu", KERNELS)
def test_nll_and_gradient_equal_weighted_ddegp_blocks(kernel, kernel_type, nu):
    X, y, G, R = _data(locs=LOCS)
    kw = dict(kernel=kernel, kernel_type=kernel_type, smoothness_parameter=nu)
    model = sdegp(X, as_list(y, G, LOCS), n_order=1, m=5, normalize=False, submodel_type="ddegp",
                  rays=R, der_indices=FIRST, derivative_locations=LOCS, **kw)
    # Well-conditioned point: full DDEGP builds its squared distance and length-scale terms
    # from the structure of the differences, the blocks with the fused OTI loop; at noise 1e-3
    # these unnormalized blocks turn that rounding into up to 1e-9 in the NLL.
    x0 = _point(model, log10_noise=-1.0)
    nll, grad = model.optimizer.nll_and_grad(x0)
    ref_nll, ref_grad = _block_sum(model, X, y, G, R, x0, FIRST, **kw)
    assert nll == pytest.approx(ref_nll, rel=1e-10)
    np.testing.assert_allclose(grad, ref_grad, rtol=1e-8, atol=1e-8 * np.abs(ref_grad).max())


def test_second_order_equals_weighted_ddegp_blocks():
    X, y, G, R = _data(der_indices=SECOND)
    model = sdegp(X, as_list(y, G), n_order=2, m=4, normalize=False, submodel_type="ddegp",
                  rays=R, der_indices=SECOND)
    x0 = _point(model)
    nll, grad = model.optimizer.nll_and_grad(x0)
    ref_nll, ref_grad = _block_sum(model, X, y, G, R, x0, SECOND)
    assert nll == pytest.approx(ref_nll, rel=1e-10)
    np.testing.assert_allclose(grad, ref_grad, rtol=1e-8, atol=1e-8 * np.abs(ref_grad).max())


def test_known_noise_equals_weighted_ddegp_blocks():
    X, y, G, R = _data(locs=LOCS)
    rng = np.random.default_rng(5)
    noise = np.concatenate([0.01 + 0.02 * rng.random(N)] + [0.05 + 0.1 * rng.random(len(l)) for l in LOCS])
    model = sdegp(X, as_list(y, G, LOCS), n_order=1, m=5, normalize=False, submodel_type="ddegp",
                  rays=R, der_indices=FIRST, derivative_locations=LOCS, sigma_data=noise)
    x0 = _point(model)
    ref_nll, _ = _block_sum(model, X, y, G, R, x0, FIRST, noise=model._noise_by_point)
    assert model.optimizer.nll_wrapper(x0) == pytest.approx(ref_nll, rel=1e-10)


def test_normalization_follows_ddegp():
    """normalize=True equals the block sum on data normalized by the global statistics."""
    X, y, G, R = _data(locs=LOCS)
    model = sdegp(X, as_list(y, G, LOCS), n_order=1, m=5, submodel_type="ddegp", rays=R,
                  der_indices=FIRST, derivative_locations=LOCS)
    mu_x, sd_x = X.mean(0), X.std(0)
    mu_y, sd_y = y.mean(), y.std()
    Xn, yn, Gn, Rn = (X - mu_x) / sd_x, (y - mu_y) / sd_y, G / sd_y, R / sd_x[:, None]
    x0 = _point(model)
    nll, grad = model.optimizer.nll_and_grad(x0)
    ref_nll, ref_grad = _block_sum(model, Xn, yn, Gn, Rn, x0, FIRST)
    assert nll == pytest.approx(ref_nll, rel=1e-10)
    np.testing.assert_allclose(grad, ref_grad, rtol=1e-8, atol=1e-8 * np.abs(ref_grad).max())


@pytest.mark.parametrize("kernel, kernel_type, nu", KERNELS)
def test_coordinate_rays_give_the_degp_model(kernel, kernel_type, nu):
    """Rays = the coordinate axes: the same differences as DEGP's, through DDEGP's code path.
    Compared at a well-conditioned point: Matern's kernel arrays differ by rounding (1.8e-16,
    another square-root path), which cond(K) = 1e11 at noise 1e-3 turns into 3e-10 in the NLL."""
    rng = np.random.default_rng(3)
    X = rng.random((N, D))
    y = np.sin(3 * X[:, 0]) + X[:, 1] ** 2 + X[:, 0] * X[:, 2]
    G = np.column_stack([3 * np.cos(3 * X[:, 0]) + X[:, 2], 2 * X[:, 1], X[:, 0]])
    groups = [list(range(k, N, 5)) for k in range(5)]
    kw = dict(n_order=1, m=5, normalize=False, partition=lambda x, g, m: groups,
              kernel=kernel, kernel_type=kernel_type, smoothness_parameter=nu)
    a = sdegp(X, as_list(y, G), **kw)
    b = sdegp(X, as_list(y, G), submodel_type="ddegp", rays=np.eye(D), **kw)
    x0 = _point(a, log10_noise=-1.0)
    (na, ga), (nb, gb) = a.optimizer.nll_and_grad(x0), b.optimizer.nll_and_grad(x0)
    assert nb == pytest.approx(na, rel=1e-12)
    np.testing.assert_allclose(gb, ga, rtol=1e-8, atol=1e-8 * np.abs(ga).max())


def test_function_values_only_match_degp():
    X, y, _, R = _data()
    a = sdegp(X, [y], n_order=0, m=4)
    b = sdegp(X, [y], n_order=0, m=4, submodel_type="ddegp", rays=R)
    assert a.slices == b.slices
    x0 = _point(a)
    assert b.optimizer.nll_wrapper(x0) == pytest.approx(a.optimizer.nll_wrapper(x0), rel=1e-12)
    Xt = np.random.default_rng(4).random((10, D))
    np.testing.assert_allclose(b.predict(Xt, x0), a.predict(Xt, x0), rtol=1e-10, atol=1e-12)


def test_local_and_global_kernel_paths_agree():
    X, y, G, R = _data(locs=LOCS)
    model = sdegp(X, as_list(y, G, LOCS), n_order=1, m=5, submodel_type="ddegp", rays=R,
                  der_indices=FIRST, derivative_locations=LOCS)
    x0 = _point(model)
    glob = Optimizer(model)
    glob._inner = None
    nll_l, grad_l = model.optimizer.nll_and_grad(x0)
    nll_g, grad_g = glob.nll_and_grad(x0)
    assert nll_l == pytest.approx(nll_g, rel=1e-12)
    np.testing.assert_allclose(grad_l, grad_g, rtol=1e-6, atol=1e-10)


@pytest.mark.parametrize("normalize", [False, True])
def test_prediction_equals_direct_ddegp(normalize):
    X, y, G, R = _data(locs=LOCS)
    model = sdegp(X, as_list(y, G, LOCS), n_order=1, m=5, normalize=normalize, submodel_type="ddegp",
                  rays=R, der_indices=FIRST, derivative_locations=LOCS)
    locs_sorted = [sorted(loc) for loc in LOCS]
    full = ddegp(X, [y.reshape(-1, 1)] + [G[loc, j].reshape(-1, 1) for j, loc in enumerate(locs_sorted)],
                 n_order=1, der_indices=FIRST, rays=R, derivative_locations=locs_sorted,
                 normalize=normalize)
    Xt = np.random.default_rng(4).random((15, D))
    x0 = _point(model)
    for kw in (dict(calc_cov=True), dict(calc_cov=True, return_deriv=True)):
        for s, f in zip(model.predict(Xt, x0, **kw), full.predict(Xt, x0, **kw)):
            np.testing.assert_array_equal(s, f)


def test_partition_does_not_scale_by_derivatives():
    """Balanced k-means in unscaled coordinates: the groups ignore the derivative values."""
    X, y, G, R = _data()
    a = sdegp(X, as_list(y, G), n_order=1, m=4, submodel_type="ddegp", rays=R)
    b = sdegp(X, as_list(y, 100 * G * [1.0, 0.01]), n_order=1, m=4, submodel_type="ddegp", rays=R)
    groups, _ = balanced_kmeans_indices(X, G, 4, sensitivity=np.full(D, np.nan))
    assert a.slices == b.slices == groups


def test_default_der_indices_count_rays():
    X, y, G, R = _data()
    model = sdegp(X, as_list(y, G), n_order=1, m=4, submodel_type="ddegp", rays=R)
    assert model.n_bases == Q and model.dim == D
    assert model.der_indices[0] == FIRST
    with pytest.raises(ValueError, match=r"1 \+ 2 arrays"):
        sdegp(X, as_list(y, np.column_stack([G, G[:, 0]])), n_order=1, m=4, submodel_type="ddegp", rays=R)


@pytest.mark.parametrize("kwargs, match", [
    (dict(submodel_type="ddegp"), "needs rays"),
    (dict(submodel_type="ddegp", rays=np.ones((D + 1, Q))), "shape"),
    (dict(submodel_type="ddegp", rays=np.ones(D)), "shape"),
    (dict(submodel_type="ddegp", rays=np.full((D, Q), np.nan)), "finite"),
    (dict(rays=np.ones((D, Q))), "only used with submodel_type='ddegp'"),
    (dict(submodel_type="gddegp"), "must be 'degp' or 'ddegp'"),
    (dict(submodel_type="ddegp", rays=np.ones((D, Q)), partition="slice"), "slice"),
    (dict(submodel_type="ddegp", rays=np.ones((D, Q)), der_indices=[[[[3, 1]]]]), "Invalid derivative"),
])
def test_invalid_configurations_raise(kwargs, match):
    X, y, G, _ = _data()
    n = len(kwargs.get("der_indices", FIRST)[0])
    with pytest.raises(ValueError, match=match):
        sdegp(X, as_list(y, G[:, :n]), n_order=1, m=4, **kwargs)


def test_full_covariance_not_available():
    X, y, G, R = _data()
    model = sdegp(X, as_list(y, G), n_order=1, m=4, submodel_type="ddegp", rays=R)
    with pytest.raises(ValueError, match="return_full_cov"):
        model.predict(X[:3], _point(model), calc_cov=True, return_full_cov=True)
