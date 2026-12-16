"""jetgp.active_learning on GDDEGP: polarization adapter (every partial from one ray slot).

Checks: (1) a GDDEGP trained on coordinate-axis rays is the same GP as a DEGP trained on the
gradient (normalize=False, so the noise means the same in both), so both adapters must give the
same covariances, IMSE and best directions for every observation type, to third order; (2) a
directional derivative assembled from partials matches GDDEGP predicting along that ray
directly, with badly scaled inputs (normalize=True); (3) IMSE reductions match a GDDEGP rebuilt
with the observation added; (4) memory blocks, SDEGP 'gddegp' and models without a ray slot.
"""
import warnings

import numpy as np
import pytest

import jetgp.nugget as nugget
import jetgp.utils as utils
from jetgp.active_learning import Observations, Posterior
from jetgp.active_learning.adapters import GDDEGPAdapter
from jetgp.full_degp.degp import degp
from jetgp.full_gddegp.gddegp import gddegp
from jetgp.sdegp.sdegp import sdegp

warnings.filterwarnings("ignore")

D = 2
N = 8
PARAMS = np.array([0.3, 0.1, 0.0, -2.0])        # log10 [ell_1, ell_2, sigma_f, sigma_n]
FIRST = [[[[1, 1]], [[2, 1]]]]


def _f(X):
    return np.sin(3 * X[:, 0]) + np.cos(2 * X[:, 1])


def _unit(V):
    return V / np.linalg.norm(V, axis=1, keepdims=True)


def _twins(seed=0):
    """A DEGP on values + gradients and the same GP as a GDDEGP on coordinate-axis rays."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, (N, D))
    y = [_f(X).reshape(-1, 1)] + [rng.normal(size=(N, 1)) for _ in range(D)]
    locs = [list(range(N))] * D
    m_degp = degp(X, y, 1, D, FIRST, derivative_locations=locs, normalize=False,
                  kernel="SE", kernel_type="anisotropic")
    axes = [np.tile(np.eye(D)[:, [j]], (1, N)) for j in range(D)]
    m_gddegp = gddegp(X, y, 1, axes, FIRST, derivative_locations=locs, normalize=False,
                      kernel="SE", kernel_type="anisotropic")
    return X, rng, m_degp, m_gddegp


def _one_ray(X, rng, normalize):
    """GDDEGP with one random ray per point (one ray slot, n_bases = 2)."""
    rays = _unit(rng.normal(size=(len(X), D))).T
    y = [_f(X).reshape(-1, 1), rng.normal(size=(len(X), 1))]
    return gddegp(X, y, 1, [rays], [[[[1, 1]]]], derivative_locations=[list(range(len(X)))],
                  normalize=normalize, kernel="SE", kernel_type="anisotropic"), rays, y


def _all_types(x, V):
    """Values, partials to order 3 and directional derivatives at the points x."""
    return (Observations.value(x) + Observations.gradient(x) + Observations.hessian(x[:2])
            + Observations.partial(x[1:2], [[1, 2], [2, 1]])
            + Observations.directional(x, V) + Observations.directional(x, V, order=2)
            + Observations.directional(x[:1], V[:1], order=3))


# ------------------------------------------------------------------ same GP as DEGP
def test_matches_degp_twin():
    X, rng, m_degp, m_gddegp = _twins()
    a, b = Posterior(m_degp, PARAMS), Posterior(m_gddegp, PARAMS)
    assert isinstance(b._adapter, GDDEGPAdapter)
    x = np.vstack([rng.uniform(0, 1, (2, D)), X[:1]])           # two new points, one training
    z = _all_types(x, _unit(rng.normal(size=(3, D))))
    for ca, cb in [(a.cov(z), b.cov(z)), (a.prior_cov(z), b.prior_cov(z))]:
        np.testing.assert_allclose(cb, ca, rtol=1e-8, atol=1e-10 * np.max(np.abs(ca)))
    np.testing.assert_allclose(b.var(z), a.var(z), rtol=1e-8,
                               atol=1e-10 * np.max(np.abs(a.var(z))))
    np.testing.assert_allclose(b.mse(z), a.mse(z), rtol=1e-7)


def test_imse_and_directions_match_degp_twin():
    X, rng, m_degp, m_gddegp = _twins(1)
    R = rng.uniform(0, 1, (60, D))
    ra = Posterior(m_degp, PARAMS).reference(R)
    rb = Posterior(m_gddegp, PARAMS).reference(R)
    np.testing.assert_allclose(rb.imse(), ra.imse(), rtol=1e-10)
    x = rng.uniform(0, 1, (3, D))
    V = _unit(rng.normal(size=(3, D)))
    cands = [Observations.value(x[:1]), Observations.gradient(x[1:2]),
             Observations.value(x[2:]) + Observations.directional(x[2:], V[2:], order=2)]
    np.testing.assert_allclose(rb.imse_reductions(cands), ra.imse_reductions(cands), rtol=1e-8)
    given = lambda p: Observations.value(p)
    for order in (1, 2):
        Va, ga = ra.best_directions(x, order=order, given=given)
        Vb, gb = rb.best_directions(x, order=order, given=given)
        np.testing.assert_allclose(gb, ga, rtol=1e-6)
        np.testing.assert_allclose(np.abs(np.sum(Va * Vb, axis=1)), 1.0, atol=1e-5)


# ------------------------------------------------------------------ polarization vs native rays
@pytest.mark.parametrize("order", [1, 2])
def test_directional_matches_native_prediction(order):
    """D_v^k f from polarized partials = GDDEGP predicting along v (badly scaled inputs)."""
    rng = np.random.default_rng(2)
    X = rng.uniform(0, 1, (N, D)) * np.array([100.0, 0.01])
    m, _, _ = _one_ray(X, rng, normalize=True)
    p = np.array([0.0, 0.0, 0.0, -2.0])
    x = X[:2] * 1.05
    V = _unit(rng.normal(size=(2, D)))
    native = m.predict(x, p, rays_predict=[V.T.copy()], calc_cov=True, return_deriv=True,
                       derivs_to_predict=[[[1, order]]], return_full_cov=True)[2]
    z = Observations.value(x) + Observations.directional(x, V, order=order)
    np.testing.assert_allclose(Posterior(m, p).cov(z), native, rtol=1e-7,
                               atol=1e-9 * np.max(np.abs(native)))


# ------------------------------------------------------------------ IMSE vs brute force
def test_imse_reduction_matches_rebuilt_model():
    """Value + D_v f at a new point: IMSE drop of a GDDEGP rebuilt with them (normalize=False,
    so the hyperparameters mean the same in both)."""
    rng = np.random.default_rng(3)
    X = rng.uniform(0, 1, (N, D))
    m, rays, y = _one_ray(X, rng, normalize=False)
    R = rng.uniform(0, 1, (120, D))
    ref = Posterior(m, PARAMS).reference(R)
    x = np.array([[0.4, 0.6]])
    v = _unit(np.array([[0.3, -0.8]]))
    Xa = np.vstack([X, x])
    ya = [_f(Xa).reshape(-1, 1), np.vstack([y[1], rng.normal(size=(1, 1))])]
    m2 = gddegp(Xa, ya, 1, [np.hstack([rays, v.T])], [[[[1, 1]]]],
                derivative_locations=[list(range(N + 1))], normalize=False,
                kernel="SE", kernel_type="anisotropic")
    drop = ref.imse() - Posterior(m2, PARAMS).reference(R).imse()
    z = Observations.value(x) + Observations.directional(x, v)
    np.testing.assert_allclose(ref.imse_reduction(z), drop, rtol=1e-8)


# ------------------------------------------------------------------ blocks, SDEGP, no ray slot
def test_memory_blocks_match(monkeypatch):
    X, rng, _, m = _twins(4)
    post = Posterior(m, PARAMS)
    R = rng.uniform(0, 1, (30, D))
    x = rng.uniform(0, 1, (5, D))
    z = Observations.value(x) + Observations.hessian(x)
    cands = [Observations.gradient(x[i:i + 1]) for i in range(5)]
    cov, var = post.cov(z), post.var(z)
    red = post.reference(R).imse_reductions(cands)
    monkeypatch.setattr(utils, "PREDICT_MEMORY_BYTES", 400_000)
    adapter = post._adapter
    assert adapter.points_per_call(adapter._alphas(z.functionals)) < 3 * 5 * 2
    np.testing.assert_allclose(post.cov(z), cov, rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(post.var(z), var, rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(post.reference(R).imse_reductions(cands), red, rtol=1e-10)


def test_sdegp_gddegp_uses_its_full_model():
    rng = np.random.default_rng(5)
    n = 12
    X = rng.uniform(0, 1, (n, D))
    rays = _unit(rng.normal(size=(n, D))).T
    model = sdegp(X, [_f(X).reshape(-1, 1), rng.normal(size=(n, 1))], n_order=1, m=4,
                  submodel_type='gddegp', rays_list=[rays], normalize=False)
    lo, hi = np.array(model.bounds).T
    p = (lo + hi) / 2
    z = Observations.value(X[:2] + 0.05) + Observations.gradient(X[:1] + 0.05)
    np.testing.assert_allclose(Posterior(model, p).cov(z),
                               Posterior(model._full_predict_model, p).cov(z), rtol=1e-12)


def test_values_only_model_needs_a_ray_slot():
    rng = np.random.default_rng(6)
    X = rng.uniform(0, 1, (N, D))
    m0 = gddegp(X, [_f(X).reshape(-1, 1)], 0, [], None, normalize=False, kernel="SE",
                kernel_type="anisotropic")
    post = Posterior(m0, PARAMS)
    x = np.array([[0.3, 0.3]])
    assert post.var(Observations.value(x))[0] > 0
    with pytest.raises(ValueError, match="n_bases=2"):
        post.var(Observations.gradient(x))
    m2 = gddegp(X, [_f(X).reshape(-1, 1)], 1, [], [], derivative_locations=[], n_bases=2,
                normalize=False, kernel="SE", kernel_type="anisotropic")
    assert np.all(Posterior(m2, PARAMS).var(Observations.gradient(x)) > 0)


def test_noise_convention_against_the_rebuilt_model(monkeypatch):
    """normalize=True: the default noise is GDDEGP's own, sigma_y^2 nu |v / sigma_x|^(2k), at
    first and at second order off-axis (the engine follows the observation's direction), so the
    IMSE reduction of D_v f + D_v^2 f equals the rebuilt model's drop. (Before 2026-12-08 the
    second-order default combined the partials' noise: up to twice GDDEGP's own.)"""
    # The noise rule alone: the nugget's share (EPS x the prior variance) is in test_nugget_*.py
    monkeypatch.setattr(nugget, "EPS", 0.0)
    rng = np.random.default_rng(3)
    X = rng.uniform(0, 1, (N + 2, D))
    m, rays, y = _one_ray(X, rng, normalize=True)
    n = len(X)
    p = np.array([0.0, 0.0, 0.0, -1.0])                     # noise std 0.1: visible
    R = rng.uniform(0, 1, (150, D))
    ref = Posterior(m, p).reference(R)
    i = 4
    v = _unit(np.array([[1.0, 1.0]]))                        # off-axis
    locs = list(range(n))
    der2 = [[[[1, 1]], [[2, 1]]], [[[2, 2]]]]
    m2 = gddegp(X, y + [rng.normal(size=(1, 1)), rng.normal(size=(1, 1))], 2, [rays, v.T.copy()],
                der2, derivative_locations=[locs, [i], [i]], normalize=True, kernel="SE",
                kernel_type="anisotropic")
    drop2 = ref.imse() - Posterior(m2, p).reference(R).imse()
    m1 = gddegp(X, y + [rng.normal(size=(1, 1))], 1, [rays, v.T.copy()], [[[[1, 1]], [[2, 1]]]],
                derivative_locations=[locs, [i]], normalize=True, kernel="SE",
                kernel_type="anisotropic")
    drop1 = ref.imse() - Posterior(m1, p).reference(R).imse()
    x = X[i:i + 1]
    first = Observations.directional(x, v)
    np.testing.assert_allclose(ref.imse_reduction(first), drop1, rtol=1e-9)
    own2 = (float(np.ravel(m.sigma_y)[0]) ** 2 * (10.0 ** p[-1]) ** 2
            * np.sum((v[0] / np.ravel(m.sigmas_x)) ** 2) ** 2)
    engine2 = float(Posterior(m, p).noise(Observations.directional(x, v, order=2))[0])
    np.testing.assert_allclose(engine2, own2, rtol=1e-12)
    default = ref.imse_reduction(first + Observations.directional(x, v, order=2))
    np.testing.assert_allclose(default, drop2, rtol=1e-9)


# ------------------------------------------------------------------ fast adapter
@pytest.mark.parametrize("normalize, kernel", [(False, "SE"), (True, "SE"), (True, "RQ"),
                                               (True, "Matern"), (True, "SineExp")])
def test_fast_adapter_matches_the_reference_adapter(normalize, kernel):
    """FastGDDEGPAdapter (the default) computes only the blocks scoring needs; its
    cross_values must equal the predict-based GDDEGPAdapter's for every observation type, one
    bundle at a time and batched."""
    from jetgp.active_learning.adapters import FastGDDEGPAdapter, adapter_for
    rng = np.random.default_rng(5)
    n = 12
    X = rng.uniform(0, 1, (n, D))
    rays = _unit(rng.normal(size=(n, D))).T
    m = gddegp(X, [_f(X).reshape(-1, 1), rng.normal(size=(n, 1))], 1, [rays], [[[[1, 1]]]],
               derivative_locations=[list(range(n))], normalize=normalize, kernel=kernel,
               kernel_type="anisotropic", smoothness_parameter=2 if kernel == "Matern" else None)
    core = {"SE": [0.1, 0.1], "Matern": [0.1, 0.1], "RQ": [0.1, 0.1, 0.3],
            "SineExp": [0.1, 0.1, 0.4, 0.4]}[kernel]
    p = np.array(core + [0.0, -2.0])
    assert isinstance(adapter_for(m, p), FastGDDEGPAdapter)
    ref, fast = GDDEGPAdapter(m, p), FastGDDEGPAdapter(m, p)
    R = rng.uniform(0, 1, (30, D))
    xn = rng.uniform(0, 1, (3, D))
    v = rng.normal(size=(3, D))
    groups = [Observations.value(xn[:1]),
              Observations.value(xn[1:2]) + Observations.directional(xn[1:2], v[1:2]),
              Observations.directional(X[2:3], v[2:3]),
              Observations.directional(X[3:4], v[:1], order=2),
              Observations.value(xn[2:3]) + Observations.jet(xn[2:3], v[None, :2], 2),
              Observations.gradient(X[4:5]) + Observations.hessian(X[4:5])]
    for batch in ([[g] for g in groups] + [groups]):
        (c1, w1), (c2, w2) = ref.cross_values(R, batch), fast.cross_values(R, batch)
        for a, b in zip(c1 + w1, c2 + w2):
            np.testing.assert_allclose(b, a, rtol=1e-9, atol=1e-11 * np.abs(a).max())
