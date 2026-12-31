"""jetgp.active_learning best directions (MSE and IMSE), through the DEGP reference adapter.

The IMSE gain of the returned direction must equal the incremental imse_reduction of that
directional derivative (after ``given``), and no sampled direction may beat it. The first-order
closed form (top generalized eigenvector) must agree with the numerical search on the sphere.
Models have gradients at half the points, so derivatives at existing points carry information.
"""
import warnings

import numpy as np
import pytest

from jetgp.active_learning import Observations, Posterior
from jetgp.active_learning import directions as dirs
from jetgp.full_degp.degp import degp

warnings.filterwarnings("ignore")


def _f(X):
    return np.sin(3 * X[:, 0]) + np.cos(2 * X[:, 1:]).sum(axis=1)


def _setup(d=2, normalize=False, seed=0):
    rng = np.random.default_rng(seed)
    n = 4 * d
    X = rng.uniform(0, 1, (n, d))
    half = list(range(0, n, 2))
    der = [[[[j + 1, 1]] for j in range(d)]]
    y = [_f(X).reshape(-1, 1)] + [rng.normal(size=(len(half), 1)) for _ in range(d)]
    m = degp(X, y, 1, d, der, derivative_locations=[half] * d, normalize=normalize,
             kernel="SE", kernel_type="anisotropic")
    p = np.r_[np.full(d, 0.4), 0.0, -2.0]
    post = Posterior(m, p)
    return X, rng, post, post.reference(rng.uniform(0, 1, (100, d)))


def _sphere(d, rng, n=2000):
    if d == 2:
        th = np.linspace(0, np.pi, n)
        return np.c_[np.cos(th), np.sin(th)]
    U = rng.standard_normal((n, d))
    return U / np.linalg.norm(U, axis=1, keepdims=True)


def _incremental(ref, x, v, order, given, noise=None):
    obs = Observations.directional(x, v[None], order, noise=noise)
    if given is None:
        return ref.imse_reduction(obs)
    return ref.imse_reduction(given + obs) - ref.imse_reduction(given)


CASES = [dict(d=2), dict(d=2, normalize=True), dict(d=3)]


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("with_value", [False, True])
def test_first_order_closed_form_is_optimal(case, with_value):
    X, rng, post, ref = _setup(**case)
    x = X[1:2] if not with_value else rng.uniform(0, 1, (1, X.shape[1]))   # X[1]: value only
    given = Observations.value(x) if with_value else None
    v, gain = ref.best_direction(x, given=given)
    assert np.isclose(np.linalg.norm(v), 1.0)
    np.testing.assert_allclose(gain, _incremental(ref, x, v, 1, given), rtol=1e-8)
    U = _sphere(X.shape[1], rng, 400 if X.shape[1] > 2 else 721)
    base = 0.0 if given is None else ref.imse_reduction(given)
    cands = [(given + Observations.directional(x, u[None])) if given is not None
             else Observations.directional(x, u[None]) for u in U]
    scan = ref.imse_reductions(cands) - base
    assert scan.max() <= gain * (1 + 1e-9)
    if X.shape[1] == 2:                                   # dense half-circle: close to the max
        assert scan.max() >= gain * (1 - 1e-4)


def test_numerical_search_matches_closed_form():
    X, rng, post, ref = _setup(d=3)
    x = X[1:2]
    alphas = dirs.order_alphas(3, 1)
    Z = dirs.partials_at(x, alphas)
    cross, within = post._adapter.cross_values(ref.X_ref, [Z])
    A = cross[0].T @ (ref.weights[:, None] * cross[0])
    terms = {"num": A, "den": within[0] + np.diag(post.noise(Z))}
    v1, s1 = dirs.best_direction(terms, 1, alphas)
    v2, s2 = dirs.best_direction(terms, 1, alphas, numerical=True)
    np.testing.assert_allclose(s2, s1, rtol=1e-8)
    assert abs(v1 @ v2) > 1 - 1e-6


@pytest.mark.parametrize("with_value", [False, True])
def test_second_order_numerical(with_value):
    X, rng, post, ref = _setup(d=2)
    x = X[1:2]
    given = Observations.value(x + 0.1) if with_value else None
    v, gain = ref.best_direction(x, order=2, given=given)
    np.testing.assert_allclose(gain, _incremental(ref, x, v, 2, given), rtol=1e-8)
    U = _sphere(2, rng, 361)
    base = 0.0 if given is None else ref.imse_reduction(given)
    cands = [(given + Observations.directional(x, u[None], 2)) if given is not None
             else Observations.directional(x, u[None], 2) for u in U]
    scan = ref.imse_reductions(cands) - base
    assert gain >= scan.max() * (1 - 1e-9)


def test_allowed_directions_and_fixed_noise():
    X, rng, post, ref = _setup(d=3)
    x = X[3:4]
    axes = np.eye(3)
    v, gain = ref.best_direction(x, allowed=axes)
    each = [_incremental(ref, x, a, 1, None) for a in axes]
    assert np.array_equal(v, axes[int(np.argmax(each))])
    np.testing.assert_allclose(gain, max(each), rtol=1e-8)
    v2, gain2 = ref.best_direction(x, noise=0.05)
    np.testing.assert_allclose(gain2, _incremental(ref, x, v2, 1, None, noise=0.05), rtol=1e-8)


def test_batch_matches_single():
    X, rng, post, ref = _setup(d=2)
    P = np.vstack([X[1:4], rng.uniform(0, 1, (2, 2))])
    V, gains = ref.best_directions(P, given=lambda x: Observations.value(x))
    for i in range(len(P)):
        v, g = ref.best_direction(P[i:i + 1], given=Observations.value(P[i:i + 1]))
        np.testing.assert_allclose(gains[i], g, rtol=1e-10)
        assert abs(V[i] @ v) > 1 - 1e-10
    Vm, sm = post.best_directions(P)
    for i in range(len(P)):
        v, s = post.best_direction(P[i:i + 1])
        np.testing.assert_allclose(sm[i], s, rtol=1e-10)


def test_mse_direction():
    X, rng, post, ref = _setup(d=3)
    x = rng.uniform(0, 1, (1, 3))
    value, grad = Observations.value(x), Observations.gradient(x)
    v, score = post.best_direction(x, given=value)
    C = post.cov(value + grad)
    S = C[1:, 1:] - np.outer(C[1:, 0], C[0, 1:]) / (C[0, 0] + post.noise(value)[0])
    sigma = post._adapter.input_scales()                 # MSE works in scaled inputs
    w, E = np.linalg.eigh(np.diag(sigma) @ S @ np.diag(sigma))
    u = sigma * E[:, -1]
    assert abs(v @ u / np.linalg.norm(u)) > 1 - 1e-8
    np.testing.assert_allclose(score, w[-1] / post._order_scale(1), rtol=1e-8)
    v2, s2 = post.best_direction(X[1:2], order=2)
    U = _sphere(3, rng, 300)
    scan = post.mse(Observations.directional(np.repeat(X[1:2], len(U), 0), U, 2))
    assert s2 >= scan.max() * (1 - 1e-9)


@pytest.mark.parametrize("order", [1, 2])
def test_mse_score_matches_mse_of_returned_direction(order):
    X, rng, post, ref = _setup(d=3)
    x = X[1:2]
    v, score = post.best_direction(x, order=order)
    np.testing.assert_allclose(post.mse(Observations.directional(x, v[None], order))[0], score,
                               rtol=1e-7)
    # the length of v does not matter
    np.testing.assert_allclose(post.mse(Observations.directional(x, 3 * v[None], order))[0], score,
                               rtol=1e-7)


def test_input_units_do_not_change_choices():
    """Inputs rescaled per input (and shifted), outputs by b, normalize=True, same
    hyperparameters: MSE scores and both best directions describe the same physical choices;
    IMSE gains scale by b^2."""
    rng = np.random.default_rng(4)
    d, n = 3, 12
    X = rng.uniform(0, 1, (n, d))
    G = rng.normal(size=(n, d))
    half = list(range(0, n, 2))
    s, b, shift = np.array([1000.0, 1.0, 0.01]), 7.0, np.array([5.0, -1.0, 0.3])
    der = [[[[j + 1, 1]] for j in range(d)]]
    y1 = [_f(X).reshape(-1, 1)] + [G[half, j:j + 1] for j in range(d)]
    y2 = [b * _f(X).reshape(-1, 1)] + [b / s[j] * G[half, j:j + 1] for j in range(d)]
    kw = dict(derivative_locations=[half] * d, normalize=True, kernel="SE",
              kernel_type="anisotropic")
    m1, m2 = degp(X, y1, 1, d, der, **kw), degp(X * s + shift, y2, 1, d, der, **kw)
    p = np.r_[np.full(d, 0.4), 0.0, -2.0]
    post1, post2 = Posterior(m1, p), Posterior(m2, p)
    R = rng.uniform(0, 1, (60, d))
    ref1, ref2 = post1.reference(R), post2.reference(R * s + shift)
    x1 = X[1:2]
    x2 = x1 * s + shift
    z1 = Observations.value(x1) + Observations.gradient(x1) + Observations.partial(x1, [[1, 1], [3, 1]])
    z2 = Observations.value(x2) + Observations.gradient(x2) + Observations.partial(x2, [[1, 1], [3, 1]])
    np.testing.assert_allclose(post2.mse(z2), post1.mse(z1), rtol=1e-8)

    def same_direction(v1, v2):           # a displacement v1 in inputs 1 is s * v1 in inputs 2
        u = s * v1
        return abs(u @ v2) / np.linalg.norm(u) > 1 - 1e-6

    for order in (1, 2):
        v1, sc1 = post1.best_direction(x1, order=order)
        v2, sc2 = post2.best_direction(x2, order=order)
        assert same_direction(v1, v2)
        np.testing.assert_allclose(sc2, sc1, rtol=1e-6)
    v1, g1 = ref1.best_direction(x1)
    v2, g2 = ref2.best_direction(x2)
    assert same_direction(v1, v2)
    np.testing.assert_allclose(g2, b ** 2 * g1, rtol=1e-8)


def _sized(sizes, seed=3):
    """Values everywhere and slopes along the first two of three inputs, whose sizes are given:
    the same function, design and hyperparameters for any sizes."""
    rng = np.random.default_rng(seed)
    d, n, w = 3, 12, np.array([1.5, 2.0, 0.7])
    U, P, R = rng.uniform(size=(n, d)), rng.uniform(size=(20, d)), rng.uniform(size=(60, d))
    slope = np.cos(U @ w).reshape(-1, 1)
    y = [np.sin(U @ w).reshape(-1, 1)] + [slope * w[j] / sizes[j] for j in range(2)]
    model = degp(U * sizes, y, 1, d, [[[[1, 1]], [[2, 1]]]], derivative_locations=[list(range(n))] * 2,
                 normalize=True, kernel="SE", kernel_type="anisotropic")
    ref = Posterior(model, np.array([-0.2, -0.1, -0.3, 0.3, -4.0])).reference(R * sizes)
    return ref, np.vstack([P, U]) * sizes                    # new points, then the data's


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("sizes", [(0.1, 1.0, 30.0), (0.01, 1.0, 300.0), (1e-6, 1.0, 1e7)])
def test_best_directions_with_inputs_of_any_size(sizes, order):
    """The slope along an input with large numbers is small, but not known: the same physical
    directions with the same gains, whatever the sizes of the inputs."""
    sizes = np.array(sizes)
    (ref1, X1), (ref2, X2) = _sized(np.ones(3)), _sized(sizes)
    rows = slice(None) if order == 1 else slice(16, 24)
    V1, g1 = ref1.best_directions(X1[rows], order=order)
    V2, g2 = ref2.best_directions(X2[rows], order=order)
    assert np.all(g1 > 0)
    np.testing.assert_allclose(g2, g1, rtol=1e-5)
    U2 = V2 / sizes
    np.testing.assert_allclose(np.linalg.norm(V2, axis=1), 1.0)
    along = np.abs(np.sum(U2 * V1, axis=1)) / np.linalg.norm(U2, axis=1)
    assert np.all(along > 1 - 1e-5)


@pytest.mark.parametrize("order", [1, 2])
def test_best_direction_with_a_fixed_noise_and_inputs_of_different_sizes(order):
    """A fixed noise variance is that of the derivative along a unit vector in original units: no
    unit vector does better, and the score is that of the observation itself."""
    sizes = np.array([0.1, 1.0, 30.0])
    ref, X = _sized(sizes)
    rng = np.random.default_rng(0)
    for x in X[[0, 14]]:
        for noise in (1e-4, 1.0):
            v, gain = ref.best_direction(x[None], order=order, noise=noise)
            W = rng.normal(size=(20000, 3)) * sizes ** rng.uniform(-1, 1, (20000, 1))
            W /= np.linalg.norm(W, axis=1)[:, None]
            w, best = ref.best_direction(x[None], order=order, noise=noise, allowed=W)
            assert np.any(np.all(W == w, axis=1))             # a row, as given
            assert gain >= best * (1 - 1e-9)
            z = Observations.directional(x[None], v[None], order, noise=noise)
            np.testing.assert_allclose(gain, ref.imse_reduction(z), rtol=1e-8)


@pytest.mark.parametrize("order", [1, 2])
def test_a_fixed_noise_does_not_hide_the_small_input(order):
    """Input 2 has numbers 1e8 times those of input 1, so its slope is lost in a noise that the
    slope along input 1 stands out from. The search must still find input 1 (Safety_Wren's case)."""
    rng = np.random.default_rng(0)
    sizes, U = np.array([1.0, 1e8]), rng.uniform(size=(12, 2))
    model = degp(U * sizes, [np.sin(3 * U[:, 0] + U[:, 1]).reshape(-1, 1)], 1, 2, [], derivative_locations=[],
                 normalize=True, kernel="SE", kernel_type="anisotropic")
    post = Posterior(model, np.array([-0.1, -0.2, 0.2, -4.0]))
    ref = post.reference(rng.uniform(size=(60, 2)) * sizes)
    first = np.array([[1.0, 0.0]])
    for x in rng.uniform(size=(4, 1, 2)) * sizes:
        prior = float(post.prior_cov(Observations.directional(x, first, order))[0, 0])
        for noise in (0.01 * prior, prior, 100 * prior):
            v, gain = ref.best_direction(x, order=order, noise=noise)
            one = ref.imse_reduction(Observations.directional(x, first, order, noise=noise))
            assert gain >= one * (1 - 1e-6) and one > 0
            z = Observations.directional(x, v[None], order, noise=noise)
            np.testing.assert_allclose(gain, ref.imse_reduction(z), rtol=1e-6)


@pytest.mark.parametrize("rows", [np.ones((4, 1)), np.ones((4, 2)), np.ones(2), 2.0, np.zeros((0, 3)),
                                  np.ones((2, 2, 3))], ids=lambda r: str(np.shape(r)))
def test_allowed_directions_of_the_wrong_shape_are_refused(rows):
    X, _, post, ref = _setup(d=3)
    for scorer in (ref, post):
        with pytest.raises(ValueError, match="allowed directions"):
            scorer.best_direction(X[1:2], allowed=rows)


def test_direction_coefficients_match_observations():
    v = np.array([[0.3, -0.5, 0.81]])
    alphas = dirs.order_alphas(3, 2)
    a = dirs.direction_coefficients(v, alphas, 2)[0]
    functional = Observations.directional(np.zeros((1, 3)), v, order=2).functionals[0]
    for alpha, coef in zip(alphas, a):
        assert functional.get(alpha, 0.0) == pytest.approx(coef)
