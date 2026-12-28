"""Posterior.derivative_worth: plain runs that one point with derivatives replaces, from the fitted kernel alone."""
import warnings

import numpy as np
import pytest

from jetgp.active_learning import DerivativeWorth, Observations, Posterior
from jetgp.active_learning import worth as _worth
from jetgp.full_degp.degp import degp
from jetgp.full_gddegp.gddegp import gddegp

warnings.filterwarnings("ignore")

BOX2 = [[0.0, 1.0], [0.0, 1.0]]


def _posterior(length_scales, noise=-6.0, model="degp", scale=1.0, kernel="SE"):
    """A values-only model with the given length scales (original units of a [0, scale] box)."""
    d = len(length_scales)
    X = scale * np.random.default_rng(0).uniform(0, 1, (6, d))
    y = [np.sin(3 * X[:, :1] / scale)]
    params = np.r_[-np.log10(scale * np.asarray(length_scales, float)), 0.0, noise]
    if model == "degp":
        m = degp(X, y, 1, d, [], derivative_locations=[], normalize=False, kernel=kernel, kernel_type="anisotropic")
    else:
        m = gddegp(X, y, 1, [], [], derivative_locations=[], n_bases=2, normalize=False, kernel=kernel,
                   kernel_type="anisotropic")
    return Posterior(m, params)


def _se_log_variance(X, grad, L, R, noise):
    """The same quantity from closed-form SE formulas, independently of JetGP."""
    n, d = X.shape
    D, E = (X[:, None] - X[None]) / L, (X[:, None] - R[None]) / L
    k, s = np.exp(-0.5 * (D ** 2).sum(2)), np.exp(-0.5 * (E ** 2).sum(2))
    K, S = k, s
    if grad:
        K = np.zeros((n * (d + 1),) * 2)
        S = np.zeros((n * (d + 1), len(R)))
        K[:n, :n], S[:n] = k, s
        for i in range(d):
            a = slice(n * (i + 1), n * (i + 2))
            S[a], K[a, :n] = -s * E[:, :, i], -k * D[:, :, i]
            K[:n, a] = K[a, :n].T
            for j in range(d):
                K[a, n * (j + 1):n * (j + 2)] = k * ((i == j) - D[:, :, i] * D[:, :, j])
    K = K + noise * np.eye(len(K))
    return np.log(np.mean(1 - np.einsum('ij,ij->j', S, np.linalg.solve(K, S))))


@pytest.mark.parametrize("grad", [False, True])
def test_variance_matches_the_closed_form(grad):
    L = np.array([0.4, 0.9])
    post = _posterior(L)
    rng = np.random.default_rng(1)
    X, R = rng.uniform(0, 1, (5, 2)), rng.uniform(0, 1, (40, 2))
    obs = Observations.value(X) + Observations.gradient(X) if grad else Observations.value(X)
    got = _worth._log_variance(post, obs, Observations.value(R), 1.0)
    # the model's noise: 10^(2 * -6) on values and on derivatives in unscaled inputs; negligible here
    np.testing.assert_allclose(got, _se_log_variance(X, grad, L, R, 1e-12), rtol=1e-5)


def test_a_plain_value_is_worth_one_plain_run():
    w = _posterior([0.5, 0.5]).derivative_worth(BOX2, Observations.value, n=6, n_designs=20)
    assert w.numbers == 1 and 0.8 < w.worth < 1.2


def test_gradient_worth_and_its_uses():
    w = _posterior([0.7, 0.7]).derivative_worth(BOX2)
    assert isinstance(w, DerivativeWorth) and w.n == 3 and w.numbers == 3
    assert 1.8 < w.worth < 3.2 and w.sampling_range[0] <= w.worth <= w.sampling_range[1]
    assert w.share == pytest.approx(w.worth / 3)
    assert w.pays(1.2) is True and w.pays(4.0) is False
    assert w.pays(0.9 * w.worth) is None and w.pays(0.9 * w.worth, margin=1.0) is True     # too close to call
    assert "if the fitted kernel is right" in repr(w)
    with pytest.raises(ValueError, match="margin"):
        w.pays(1.0, margin=0.5)


def test_a_slope_along_an_inactive_input_adds_nothing():
    def with_slope(length_scales, i):
        observe = lambda X: Observations.value(X) + Observations.partial(X, [[i, 1]])
        return _posterior(length_scales).derivative_worth(BOX2, observe, n=4, n_designs=16).worth

    assert 0.85 < with_slope([0.25, 25.0], 2) < 1.15             # input 2 hardly matters
    assert with_slope([0.25, 25.0], 1) > 1.5
    assert with_slope([0.25, 0.25], 2) > 1.3


def test_units_do_not_matter():
    a = _posterior([0.5, 0.8]).derivative_worth(BOX2)
    b = _posterior([0.5, 0.8], scale=1000.0).derivative_worth(np.array(BOX2) * 1000.0)
    assert b.worth == pytest.approx(a.worth, rel=1e-3)


@pytest.mark.parametrize("model,kernel", [("gddegp", "SE"), ("degp", "RQ")])
def test_other_models_and_kernels(model, kernel):
    if kernel == "RQ":
        X = np.random.default_rng(0).uniform(0, 1, (6, 2))
        m = degp(X, [np.sin(3 * X[:, :1])], 1, 2, [], derivative_locations=[], normalize=False, kernel="RQ", kernel_type="anisotropic")
        post = Posterior(m, np.array([0.2, 0.2, 0.3, 0.0, -6.0]))
    else:
        post = _posterior([0.6, 0.6], model=model)
    w = post.derivative_worth(BOX2, lambda X: Observations.value(X) + Observations.directional(X, np.ones_like(X)))
    assert w.numbers == 2 and 1.0 < w.worth < 2.4


def test_named_options_are_compared_on_the_same_designs():
    value = Observations.value
    options = {"slope": lambda X: value(X) + Observations.partial(X, [[1, 1]]),
               "gradient": lambda X: value(X) + Observations.gradient(X),
               "up to order 2": lambda X: value(X) + Observations.gradient(X) + Observations.hessian(X)}
    post = _posterior([0.4, 0.4])
    out = post.derivative_worth(BOX2, options, n=4)
    assert list(out) == list(options) and [w.numbers for w in out.values()] == [2, 3, 6]
    assert 1 < out["slope"].worth < out["gradient"].worth < out["up to order 2"].worth < 6.6
    assert out["gradient"].worth == post.derivative_worth(BOX2, options["gradient"], n=4).worth
    with pytest.raises(ValueError, match="empty dict"):
        post.derivative_worth(BOX2, {})


def test_unresolved_and_bad_input():
    w = _posterior([50.0, 50.0]).derivative_worth(BOX2, n=8)
    assert np.isnan(w.worth) and w.pays(1.0) is None and "unresolved" in repr(w)
    post = _posterior([0.5, 0.5])
    with pytest.raises(ValueError, match="bounds for 1 inputs"):
        post.derivative_worth([[0, 1]])
    with pytest.raises(ValueError, match="n must be"):
        post.derivative_worth(BOX2, n=0)
    with pytest.raises(TypeError, match="must return Observations"):
        post.derivative_worth(BOX2, lambda X: X)
