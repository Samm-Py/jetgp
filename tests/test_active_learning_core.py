"""jetgp.active_learning core: observations, posterior covariances, MSE and IMSE (DEGP family).

The IMSE reduction of new observations is checked against brute force: a DEGP rebuilt with the
observations added (any values: the posterior variance does not depend on them) and its own
integrated variance. Those models use normalize=False, so the hyperparameters mean the same in
both; normalization is checked separately through units invariance (scaled inputs and outputs
change the IMSE by the output scale squared). Models are well conditioned (noise std 1e-2).
"""
import warnings

import numpy as np
import pytest

import jetgp.nugget as nugget
import jetgp.utils as utils
from jetgp.active_learning import Observations, Posterior
from jetgp.full_ddegp.ddegp import ddegp
from jetgp.full_degp.degp import degp
from jetgp.sdegp.sdegp import sdegp

from sdegp_lists import as_list

warnings.filterwarnings("ignore")

D = 2
N = 8
PARAMS = {"SE": np.array([0.5, 0.3, 0.0, -2.0]),          # log10 [ell_1, ell_2, sigma_f, sigma_n]
          "RQ": np.array([0.5, 0.3, 0.2, 0.0, -2.0]),     # ... alpha before sigma_f
          "Matern": np.array([0.5, 0.3, 0.0, -2.0])}


def _f(X):
    return np.sin(3 * X[:, 0]) + np.cos(2 * X[:, 1])


def _data(seed=0, n=N):
    rng = np.random.default_rng(seed)
    return rng.uniform(0, 1, (n, D)), rng


def _model(X, y, n_order, der, locs=None, kernel="SE", normalize=False):
    kw = dict(smoothness_parameter=2) if kernel == "Matern" else {}
    return degp(X, y, n_order, D, der, derivative_locations=locs, normalize=normalize,
                kernel=kernel, kernel_type="anisotropic", **kw)


FIRST = [[[[1, 1]], [[2, 1]]]]
SECOND = [[[[1, 1]], [[2, 1]]], [[[1, 2]], [[1, 1], [2, 1]], [[2, 2]]]]


def _base(kernel="SE", seed=0):
    """First-order model: values everywhere, gradients at every point."""
    X, rng = _data(seed)
    y = [_f(X).reshape(-1, 1)] + [rng.normal(size=(N, 1)) for _ in range(D)]
    return X, rng, _model(X, y, 1, FIRST, kernel=kernel)


def _drop(ref_a, model_b, params, R):
    return ref_a.imse() - Posterior(model_b, params).reference(R).imse()


# ------------------------------------------------------------------ observations
def test_factors_record_the_directions():
    X = np.array([[0.1, 0.2], [0.3, 0.4]])
    v = np.array([[0.6, 0.8], [1.0, -2.0]])
    assert Observations.value(X).factors == [(), ()]
    (f,) = Observations.partial(X[:1], [[1, 1], [2, 2]]).factors
    assert [(list(e), a) for e, a in f] == [([1.0, 0.0], 1), ([0.0, 1.0], 2)]
    d2 = Observations.directional(X, v, order=2)
    assert all(len(fa) == 1 and fa[0][1] == 2 for fa in d2.factors)
    np.testing.assert_array_equal(d2.factors[1][0][0], v[1])
    jet = Observations.jet(X[:1], v[None], 2)                   # D1, D2, D1^2, D1 D2, D2^2
    assert [[a for _, a in fa] for fa in jet.factors] == [[1], [1], [2], [1, 1], [2]]
    both = Observations.value(X) + d2
    assert both.factors[:2] == [(), ()] and both[3].factors[0][0][1] == 2
    raw = Observations(X[:1], [{(1, 0): 1.0}], ["custom"], [np.nan])
    assert raw.factors == [None]


def test_default_noise_follows_the_directions(monkeypatch):
    """With normalize=True: partials get DEGP's rule, first-order directional derivatives the
    combined partials' noise (the same), and an off-axis D_v^2 f GDDEGP's sigma_y^2 nu
    |v / sigma_x|^4 rather than the partials' noise combined (which is larger)."""
    # The noise rule alone: the nugget's share (EPS x the prior variance) is in test_nugget_*.py
    monkeypatch.setattr(nugget, "EPS", 0.0)
    X, rng = _data(3)
    y = [_f(X).reshape(-1, 1)] + [rng.normal(size=(N, 1)) for _ in range(D)]
    m = _model(X, y, 1, FIRST, normalize=True)
    p = PARAMS["SE"]
    post = Posterior(m, p)
    nu = (10.0 ** p[-1]) ** 2
    sy, sx = float(np.ravel(m.sigma_y)[0]), np.ravel(m.sigmas_x)
    x, v = X[:1], np.array([[0.6, 0.8]])
    np.testing.assert_allclose(post.noise(Observations.partial(x, [[1, 1], [2, 1]])),
                               nu * sy ** 2 / (sx[0] * sx[1]) ** 2, rtol=1e-12)
    d1, d2 = Observations.directional(x, v), Observations.directional(x, v, order=2)
    q = float(np.sum((v[0] / sx) ** 2))
    np.testing.assert_allclose(post.noise(d1), nu * sy ** 2 * q, rtol=1e-12)
    np.testing.assert_allclose(post.noise(d2), nu * sy ** 2 * q ** 2, rtol=1e-12)
    combined = Observations(x, d2.functionals, d2.labels, d2.noise)      # directions unknown
    assert post.noise(combined)[0] > post.noise(d2)[0]
    np.testing.assert_allclose(post.noise(Observations(x, d1.functionals, d1.labels, d1.noise)),
                               post.noise(d1), rtol=1e-12)


def test_observation_constructors():
    X = np.array([[0.1, 0.2], [0.3, 0.4]])
    assert len(Observations.value(X)) == 2
    g = Observations.gradient(X)
    assert len(g) == 4 and g.labels == ["df/dx1", "df/dx2"] * 2
    assert np.array_equal(g.points, np.repeat(X, 2, axis=0))
    h = Observations.hessian(X[:1])
    assert [list(f) for f in h.functionals] == [[(2, 0)], [(1, 1)], [(0, 2)]]
    assert h.labels == ["d2f/dx1^2", "d2f/dx1dx2", "d2f/dx2^2"]
    p = Observations.partial(X[:1], [[1, 1], [2, 1]])
    assert p.functionals == [{(1, 1): 1.0}] and list(p.orders) == [2]
    both = Observations.value(X) + h
    assert len(both) == 5 and len(both.components()) == 5 and len(both[1:3]) == 2
    with pytest.raises(ValueError, match="shape"):
        Observations.value(np.array([0.1, 0.2]))          # one input form: (n, d)


def test_directional_expansion():
    a, b = 0.6, 0.8
    d1 = Observations.directional(np.zeros((1, 2)), np.array([[a, b]]))
    assert d1.functionals == [{(1, 0): a, (0, 1): b}]
    d2 = Observations.directional(np.zeros((1, 2)), np.array([[a, b]]), order=2)
    expected = {(2, 0): a * a, (1, 1): 2 * a * b, (0, 2): b * b}
    assert d2.functionals[0].keys() == expected.keys()
    for k, v in expected.items():
        assert d2.functionals[0][k] == pytest.approx(v)


# ------------------------------------------------------------------ IMSE vs brute force
@pytest.mark.parametrize("kernel", ["SE", "RQ", "Matern"])
def test_value_and_gradient_at_new_point(kernel):
    X, rng, m = _base(kernel)
    p = PARAMS[kernel]
    R = rng.uniform(0, 1, (120, D))
    ref = Posterior(m, p).reference(R)
    x = np.array([[0.4, 0.6]])
    Xa = np.vstack([X, x])
    old, every = list(range(N)), list(range(N + 1))
    y_value = [_f(Xa).reshape(-1, 1)] + [rng.normal(size=(N, 1)) for _ in range(D)]
    m_value = _model(Xa, y_value, 1, FIRST, [old, old], kernel)
    np.testing.assert_allclose(ref.imse_reduction(Observations.value(x)),
                               _drop(ref, m_value, p, R), rtol=1e-8)
    y_grad = [_f(Xa).reshape(-1, 1)] + [rng.normal(size=(N + 1, 1)) for _ in range(D)]
    m_grad = _model(Xa, y_grad, 1, FIRST, [every, every], kernel)
    z = Observations.value(x) + Observations.gradient(x)
    np.testing.assert_allclose(ref.imse_reduction(z), _drop(ref, m_grad, p, R), rtol=1e-8)


@pytest.mark.parametrize("kernel", ["SE", "RQ"])
def test_second_derivatives_beyond_the_model_order(kernel):
    """A first-order model scores Hessian observations; brute force needs a second-order model."""
    X, rng, m = _base(kernel)
    p = PARAMS[kernel]
    R = rng.uniform(0, 1, (120, D))
    ref = Posterior(m, p).reference(R)
    y = [_f(X).reshape(-1, 1)] + [rng.normal(size=(N, 1)) for _ in range(D)]
    old = list(range(N))
    # d2f/dx2^2 alone at an existing point
    m2 = _model(X, y + [rng.normal(size=(1, 1))], 2, [FIRST[0], [[[2, 2]]]], [old, old, [3]],
                kernel)
    np.testing.assert_allclose(ref.imse_reduction(Observations.partial(X[3:4], [[2, 2]])),
                               _drop(ref, m2, p, R), rtol=1e-8)
    # value + gradient + full Hessian at a new point
    x = np.array([[0.7, 0.2]])
    Xa = np.vstack([X, x])
    every = list(range(N + 1))
    ya = ([_f(Xa).reshape(-1, 1)] + [rng.normal(size=(N + 1, 1)) for _ in range(D)]
          + [rng.normal(size=(1, 1)) for _ in range(3)])
    m3 = _model(Xa, ya, 2, SECOND, [every, every, [N], [N], [N]], kernel)
    z = Observations.value(x) + Observations.gradient(x) + Observations.hessian(x)
    np.testing.assert_allclose(ref.imse_reduction(z), _drop(ref, m3, p, R), rtol=1e-8)


def test_given_noise_matches_brute_force():
    """Known noise is added to the model's own, as sigma_data is: noise=s^2 on a new value
    equals a model rebuilt with sigma_data = s on that row."""
    X, rng, m = _base()
    p = PARAMS["SE"]
    R = rng.uniform(0, 1, (100, D))
    ref = Posterior(m, p).reference(R)
    x = np.array([[0.4, 0.6]])
    Xa = np.vstack([X, x])
    old = list(range(N))
    y = [_f(Xa).reshape(-1, 1)] + [rng.normal(size=(N, 1)) for _ in range(D)]
    n_obs = N + N * D + 1
    sigma = np.full(n_obs, 0.0)
    sigma[N] = 0.3                                           # the nugget is added on top
    m_noisy = degp(Xa, y, 1, D, FIRST, derivative_locations=[old, old], normalize=False,
                   kernel="SE", kernel_type="anisotropic", sigma_data=sigma)
    np.testing.assert_allclose(ref.imse_reduction(Observations.value(x, noise=0.3 ** 2)),
                               _drop(ref, m_noisy, p, R), rtol=1e-8)


def test_given_noise_adds_like_sigma_data_when_normalized():
    """normalize=True: known noise on a new derivative (original units) adds to the model's
    noise exactly as sigma_data does when the model is rebuilt with that row. The derivative is
    at a training point, so the rebuilt model keeps the same normalization."""
    X, rng = _data(5)
    y = [_f(X).reshape(-1, 1), rng.normal(size=(N, 1)), rng.normal(size=(N - 1, 1))]
    locs = [list(range(N)), list(range(1, N))]               # df/dx2 missing at point 0
    m = degp(X, y, 1, D, FIRST, derivative_locations=locs, normalize=True, kernel="SE",
             kernel_type="anisotropic")
    p = np.array([0.1, 0.0, 0.0, -2.0])
    post = Posterior(m, p)
    obs = Observations.partial(X[:1], [[2, 1]], noise=0.2 ** 2)
    plain = Observations.partial(X[:1], [[2, 1]])
    np.testing.assert_allclose(post.noise(obs), post.noise(plain) + 0.2 ** 2, rtol=1e-12)
    y2 = [y[0], y[1], np.vstack([rng.normal(size=(1, 1)), y[2]])]
    sigma = np.zeros(N + 2 * N)
    sigma[2 * N] = 0.2                                       # df/dx2 at point 0, first in its list
    m2 = degp(X, y2, 1, D, FIRST, derivative_locations=[list(range(N)), list(range(N))],
              normalize=True, kernel="SE", kernel_type="anisotropic", sigma_data=sigma)
    probe = Observations.value(rng.uniform(0, 1, (5, D))) + Observations.gradient(X[:2])
    C1, C2 = post.condition(obs).cov(probe), Posterior(m2, p).cov(probe)
    np.testing.assert_allclose(C1, C2, rtol=1e-8, atol=1e-10 * np.abs(C2).max())


def test_units_invariance():
    """Scaling inputs by s (per input) and outputs by b scales the IMSE and its reductions by
    b^2 when the model normalizes: checks the noise scaling of derivative observations."""
    X, rng = _data(3)
    G = rng.normal(size=(N, D))
    s, b, shift = np.array([3.0, 0.2]), 5.0, np.array([1.0, -2.0])
    y1 = [_f(X).reshape(-1, 1)] + [G[:, j:j + 1] for j in range(D)]
    y2 = [b * _f(X).reshape(-1, 1)] + [b / s[j] * G[:, j:j + 1] for j in range(D)]
    m1 = _model(X, y1, 1, FIRST, normalize=True)
    m2 = _model(X * s + shift, y2, 1, FIRST, normalize=True)
    p = PARAMS["SE"]
    R = rng.uniform(0, 1, (80, D))
    x = np.array([[0.3, 0.9]])
    r1 = Posterior(m1, p).reference(R)
    r2 = Posterior(m2, p).reference(R * s + shift)
    z1 = Observations.value(x) + Observations.gradient(x) + Observations.partial(x, [[1, 2]])
    xs = x * s + shift
    z2 = Observations.value(xs) + Observations.gradient(xs) + Observations.partial(xs, [[1, 2]])
    np.testing.assert_allclose(r2.imse(), b ** 2 * r1.imse(), rtol=1e-8)
    np.testing.assert_allclose(r2.imse_reduction(z2), b ** 2 * r1.imse_reduction(z1), rtol=1e-8)


# ------------------------------------------------------------------ covariances and MSE
def test_cov_matches_predict_and_directional_is_linear():
    X, rng, m = _base()
    p = PARAMS["SE"]
    post = Posterior(m, p)
    P = rng.uniform(0, 1, (3, D))
    full = m.predict(P, p, calc_cov=True, return_deriv=True,
                     derivs_to_predict=[[[1, 1]], [[2, 1]]], return_full_cov=True)[2]
    z = Observations.value(P) + Observations.partial(P, [[1, 1]]) + Observations.partial(P, [[2, 1]])
    np.testing.assert_allclose(post.cov(z), full, rtol=1e-12, atol=1e-14)
    v = np.array([[0.6, 0.8]])
    g = Observations.gradient(P[:1])
    np.testing.assert_allclose(post.var(Observations.directional(P[:1], v)),
                               (v @ post.cov(g) @ v.T).ravel(), rtol=1e-10)
    np.testing.assert_allclose(post.var(z), np.diag(post.cov(z)), rtol=1e-12)


def test_prior_and_mse_closed_form():
    """SE, normalize=False: prior Var f = sigma_f^2, Var(df/dxj) = sigma_f^2 ell_j^2 (JetGP's ell
    multiplies differences). MSE works in inputs scaled by their spread s_j (here the training
    inputs' standard deviation): its first-order scale is sigma_f^2 max(ell_j^2 s_j^2), and
    MSE(df/dxj) = Var(df/dxj) s_j^2 / that."""
    X, rng, m = _base()
    p = np.array([0.5, 0.3, 0.2, -2.0])
    post = Posterior(m, p)
    ell, sf2 = 10 ** p[:2], (10 ** p[2]) ** 2
    x = np.array([[0.25, 0.75]])
    np.testing.assert_allclose(post.prior_cov(Observations.value(x)), [[sf2]], rtol=1e-10)
    np.testing.assert_allclose(post.prior_cov(Observations.gradient(x)), np.diag(sf2 * ell ** 2),
                               rtol=1e-10, atol=1e-12 * sf2)
    s = np.std(X, axis=0)
    scale1 = sf2 * np.max(ell ** 2 * s ** 2)
    z = Observations.value(x) + Observations.gradient(x)
    expected = post.var(z) * np.r_[1.0, s ** 2] / np.r_[sf2, scale1, scale1]
    np.testing.assert_allclose(post.mse(z), expected, rtol=1e-10)


def test_prior_of_periodic_kernel():
    """The prior comes from predict with a huge noise, which also works for a periodic kernel
    (a far-away probe point would not)."""
    X, rng = _data()
    y = [_f(X).reshape(-1, 1)] + [rng.normal(size=(N, 1)) for _ in range(D)]
    m = _model(X, y, 1, FIRST, kernel="SineExp")
    lo, hi = np.array(m.bounds).T
    p = (lo + hi) / 2
    p[-2:] = 0.3, -2.0
    var = Posterior(m, p).prior_cov(Observations.value(np.array([[0.5, 0.5]])))[0, 0]
    np.testing.assert_allclose(var, (10 ** 0.3) ** 2, rtol=1e-10)


# ------------------------------------------------------------------ weights, batches, blocks
def test_weighted_reference():
    X, rng, m = _base()
    p = PARAMS["SE"]
    post = Posterior(m, p)
    R = rng.uniform(0, 1, (40, D))
    w = rng.uniform(0, 3, 40)
    var = np.ravel(m.predict(R, p, calc_cov=True)[1])
    np.testing.assert_allclose(post.reference(R, w).imse(), np.sum(w * var) / w.sum(), rtol=1e-12)
    with pytest.raises(ValueError, match="weights"):
        post.reference(R, -w)


def test_batches_and_memory_blocks_match(monkeypatch):
    X, rng, m = _base()
    p = PARAMS["SE"]
    post = Posterior(m, p)
    ref = post.reference(rng.uniform(0, 1, (60, D)))
    C = rng.uniform(0, 1, (6, D))
    cands = [Observations.value(c[None]) + Observations.gradient(c[None]) for c in C]
    cands.append(Observations.partial(X[2:3], [[1, 1], [2, 1]]))
    batch = ref.imse_reductions(cands)
    single = np.array([ref.imse_reduction(c) for c in cands])
    np.testing.assert_allclose(batch, single, rtol=1e-10)
    z = cands[0] + cands[1] + cands[6]
    cov = post.cov(z)
    monkeypatch.setattr(utils, "PREDICT_MEMORY_BYTES", 1)     # two points per predict call
    np.testing.assert_allclose(ref.imse_reductions(cands), batch, rtol=1e-10)
    np.testing.assert_allclose(post.cov(z), cov, rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(post.var(z), np.diag(cov), rtol=1e-10)


# ------------------------------------------------------------------ models
def test_sdegp_degp_uses_its_full_model():
    X, rng = _data(5, n=12)
    G = rng.normal(size=(12, D))
    model = sdegp(X, as_list(_f(X), G), n_order=1, m=4, normalize=False)
    lo, hi = np.array(model.bounds).T
    p = (lo + hi) / 2
    z = Observations.value(X[:2] + 0.05) + Observations.gradient(X[:1] + 0.05)
    a = Posterior(model, p)
    b = Posterior(model._full_predict_model, p)
    np.testing.assert_allclose(a.cov(z), b.cov(z), rtol=1e-12)


def test_unsupported_model():
    X, rng = _data()
    rays = np.full((D, 1), 1 / np.sqrt(2))
    y = [_f(X).reshape(-1, 1), rng.normal(size=(N, 1))]
    m = ddegp(X, y, 1, [[[[1, 1]]]], rays, derivative_locations=[list(range(N))])
    with pytest.raises(NotImplementedError, match="DDEGP"):
        Posterior(m, np.zeros(len(m.bounds)))


# ------------------------------------------------------------------ fast adapter
@pytest.mark.parametrize("normalize, kernel, order", [(False, "SE", 1), (True, "SE", 1),
                                                      (True, "RQ", 1), (True, "Matern", 1),
                                                      (True, "SineExp", 1), (True, "SE", 2)])
def test_fast_adapter_matches_the_reference_adapter(normalize, kernel, order):
    """FastDEGPAdapter (the default for DEGP and SDEGP 'degp') computes only the blocks
    scoring needs; its cross_values must equal the predict-based PredictAdapter's, for
    observations up to third order (above the model's), one bundle at a time and batched."""
    from jetgp.active_learning.adapters import FastDEGPAdapter, PredictAdapter, adapter_for
    rng = np.random.default_rng(order)
    n = 10
    X = rng.uniform(0, 1, (n, D))
    der = utils.gen_OTI_indices(D, order)
    nd = len(utils.flatten_der_indices(der))
    half = list(range(0, n, 2))                              # derivatives at half the points
    y = [_f(X).reshape(-1, 1)] + [rng.normal(size=(len(half), 1)) for _ in range(nd)]
    m = degp(X, y, order, D, der, derivative_locations=[half] * nd, normalize=normalize,
             kernel=kernel, kernel_type="anisotropic",
             # Matern 7/2: the third-order partial below needs nu > 3
             smoothness_parameter=3 if kernel == "Matern" else None)
    p = PARAMS.get(kernel, np.array([0.5, 0.3, 0.2, 0.3, 0.0, -2.0]))
    assert isinstance(adapter_for(m, p), FastDEGPAdapter)
    ref, fast = PredictAdapter(m, p), FastDEGPAdapter(m, p)
    R = rng.uniform(0, 1, (30, D))
    xn = rng.uniform(0, 1, (3, D))
    groups = [Observations.value(xn[:1]),
              Observations.value(xn[1:2]) + Observations.gradient(xn[1:2]),
              Observations.gradient(X[1:2]),
              Observations.hessian(X[3:4]) + Observations.partial(X[3:4], [[1, 3]]),
              Observations.value(xn[2:3]) + Observations.directional(xn[2:3], xn[None, 0])]
    for batch in [[g] for g in groups] + [groups]:
        (c1, w1), (c2, w2) = ref.cross_values(R, batch), fast.cross_values(R, batch)
        for a, b in zip(c1 + w1, c2 + w2):
            np.testing.assert_allclose(b, a, rtol=1e-9, atol=1e-11 * np.abs(a).max())
