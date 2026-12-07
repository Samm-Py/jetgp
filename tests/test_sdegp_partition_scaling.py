"""SDEGP partition_scaling: the sensitivities S_k = mean(df/dx_k ** 2) that scale balanced k-means.

"projection" reconstructs each point's gradient by least squares from its directional derivatives:
exact where the rays span the gradient (the gradient direction among them, or rays spanning the
inputs). "random_directions" corrects it for rays drawn uniformly at random per point (unbiased
there, wrong for chosen rays). The partition must use the S_k it reports.
Run with: python -m pytest tests/test_sdegp_partition_scaling.py
"""
import warnings

import numpy as np
import pytest

warnings.filterwarnings("ignore")
from jetgp.sdegp.sdegp import sdegp  # noqa: E402
from jetgp.sdegp.sliced_partition import balanced_kmeans_indices, directional_sensitivity  # noqa: E402
from sdegp_lists import as_list  # noqa: E402

N, D = 60, 4
A = np.array([3.0, 1.0, 0.3, 0.1])


def _data(seed=0):
    rng = np.random.default_rng(seed)
    X = rng.random((N, D))
    G = np.cos(X @ A)[:, None] * A
    return rng, X, np.sin(X @ A), G


def _unit(rng, n, d):
    R = rng.standard_normal((n, d))
    return R / np.linalg.norm(R, axis=1, keepdims=True)


def _gddegp(X, y, G, rays_by_point, m=4, **kw):
    """SDEGP 'gddegp' with one derivative per entry of rays_by_point (each (N, d))."""
    vals = [np.sum(G * R, axis=1) for R in rays_by_point]
    return sdegp(X, [y.reshape(-1, 1)] + [v.reshape(-1, 1) for v in vals], n_order=1, m=m,
                 submodel_type="gddegp", rays_list=[R.T for R in rays_by_point], **kw), np.column_stack(vals)


def test_projection_is_exact_with_the_gradient_direction():
    rng, X, y, G = _data()
    gdir = G / np.linalg.norm(G, axis=1, keepdims=True)
    model, _ = _gddegp(X, y, G, [gdir, _unit(rng, N, D)], partition_scaling="projection")
    np.testing.assert_allclose(model.partition_sensitivity, np.mean(G ** 2, axis=0), rtol=1e-12)


def test_projection_is_exact_for_global_rays_spanning_the_inputs():
    rng, X, y, G = _data()
    R = np.linalg.qr(rng.standard_normal((D, D)))[0]          # d rays: they span the inputs
    model = sdegp(X, as_list(y, G @ R), n_order=1, m=4, submodel_type="ddegp", rays=R,
                  partition_scaling="projection")
    np.testing.assert_allclose(model.partition_sensitivity, np.mean(G ** 2, axis=0), rtol=1e-12)


def test_random_directions_correction_is_unbiased_for_random_rays():
    """Constant gradient, two random rays per point: corrected S_k within 5% of g_k^2 (4000
    points, fixed seed); the uncorrected projection keeps the ranking but flattens the contrast."""
    rng = np.random.default_rng(1)
    n, d, q = 4000, 5, 2
    g = np.array([2.0, 1.0, 0.5, 0.2, 0.05])
    rays = [_unit(rng, n, d) for _ in range(q)]
    grads = np.column_stack([R @ g for R in rays])
    der = [[[[b + 1, 1]] for b in range(q)]]
    S = directional_sensitivity(rays, grads, der, correction=True)
    np.testing.assert_allclose(S, g ** 2, rtol=0.05, atol=0.05 * g[0] ** 2)
    P = directional_sensitivity(rays, grads, der, correction=False)
    assert list(np.argsort(P)) == list(np.argsort(g ** 2))
    assert P.max() / P.min() < 0.05 * (g.max() / g.min()) ** 2


def test_corrected_estimates_are_clipped_at_zero():
    rng = np.random.default_rng(2)
    rays = [_unit(rng, 3, D)]                                   # 3 points: a noisy estimate
    S = directional_sensitivity(rays, (rays[0] @ A)[:, None], [[[[1, 1]]]], correction=True)
    assert np.all(S >= 0) and np.any(S == 0)


@pytest.mark.parametrize("scaling", ["projection", "random_directions"])
def test_balanced_kmeans_uses_the_reported_sensitivities(scaling):
    rng, X, y, G = _data()
    model, grads = _gddegp(X, y, G, [_unit(rng, N, D), _unit(rng, N, D)], partition_scaling=scaling)
    S = model.partition_sensitivity
    assert S.shape == (D,) and np.all(np.isfinite(S))
    assert model.slices == balanced_kmeans_indices(X, grads, 4, sensitivity=S)[0]


def test_slice_uses_the_most_sensitive_estimated_coordinate():
    rng, X, y, G = _data()
    gdir = G / np.linalg.norm(G, axis=1, keepdims=True)
    model, _ = _gddegp(X, y, G, [gdir], m=4, partition="slice", partition_scaling="projection")
    assert model.slice_dim == int(np.argmax(np.mean(G ** 2, axis=0))) == 0


def test_none_is_unscaled_for_degp_too():
    rng, X, y, G = _data()
    model = sdegp(X, as_list(y, G), n_order=1, m=4, partition_scaling="none")
    assert np.all(np.isnan(model.partition_sensitivity))
    assert model.slices == balanced_kmeans_indices(X, G, 4, sensitivity=np.full(D, np.nan))[0]
    assert sdegp(X, as_list(y, G), n_order=1, m=4).partition_sensitivity is None   # "auto"


@pytest.mark.parametrize("kwargs, match", [
    (dict(partition_scaling="projection"), "for directional derivatives"),
    (dict(partition_scaling="random_directions"), "for directional derivatives"),
    (dict(partition_scaling="sideways"), "must be one of"),
    (dict(partition_scaling="none", partition="slice"), "no coordinate sensitivities"),
    (dict(submodel_type="ddegp", rays=np.eye(D), partition_scaling="random_directions"),
     "independently at random"),
])
def test_invalid_choices_raise(kwargs, match):
    rng, X, y, G = _data()
    with pytest.raises(ValueError, match=match):
        sdegp(X, as_list(y, G), n_order=1, m=4, **kwargs)
