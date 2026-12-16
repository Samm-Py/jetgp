"""A Matern kernel must be smooth enough for the derivative order asked of it: nu > order.

With ``smoothness_parameter = p`` the kernel has nu = p + 1/2 and the process has derivatives
up to order p. Past that the covariances of its derivatives do not exist: the models used to
accept such a kernel, K never factorized (training returned the failure penalty, predict fell
back to ``np.linalg.solve`` with a printed warning), and the prior "variance" of a derivative
came out negative. ``KernelFactory.create_kernel`` now raises, which covers:

- every model's constructor, for ``n_order`` (all five models, every submodel type, both kernel
  types);
- ``predict`` asked for a derivative of higher order than the model's (every model);
- the active-learning adapters, which build a kernel of the order of the observations scored.

The smallest allowed smoothness, p = order, must keep working: K factorizes, and the prior
covariance of the order-p derivatives is positive definite.

The smoothness must also be a non-negative integer: the kernel is built for half-integer nu
only. Any other value built a model whose first likelihood evaluation failed inside sympy
(``TypeError: Cannot convert expression to float``); ``create_kernel`` raises for it too.
"""
import warnings

import numpy as np
import pytest

from jetgp.active_learning import Observations, Posterior
from jetgp.active_learning import directions
from jetgp.active_learning.adapters import (FastDEGPAdapter, FastGDDEGPAdapter, GDDEGPAdapter,
                                            PredictAdapter)
from jetgp.kernel_funcs.kernel_funcs import KernelFactory, get_oti_module
from jetgp.threads import limit_blas_threads

warnings.filterwarnings("ignore")
import test_nugget_ddegp as ddegp_tests  # noqa: E402
import test_nugget_degp as degp_tests  # noqa: E402
import test_nugget_gddegp as gddegp_tests  # noqa: E402
import test_nugget_sdegp as sdegp_tests  # noqa: E402
import test_nugget_wdegp as wdegp_tests  # noqa: E402
from nugget_kernels import TYPES, point  # noqa: E402

# model kind -> (builder(smooth, order, kernel_type), number of inputs, orders it is built at)
MODELS = {
    "degp": (lambda s, o, t: degp_tests._model("Matern", s, o, t), 2, (1, 2)),
    "ddegp": (lambda s, o, t: ddegp_tests._model("Matern", s, o, t), 3, (1, 2)),
    "gddegp": (lambda s, o, t: gddegp_tests._model("Matern", s, o, t), 2, (1, 2)),
    "wdegp-degp": (lambda s, o, t: wdegp_tests._model("degp", "Matern", s, o, t), 2, (1, 2)),
    "wdegp-ddegp": (lambda s, o, t: wdegp_tests._model("ddegp", "Matern", s, o, t), 2, (1, 2)),
    "wdegp-gddegp": (lambda s, o, t: wdegp_tests._model("gddegp", "Matern", s, o, t), 2, (1,)),
    "sdegp-degp": (lambda s, o, t: sdegp_tests._model("degp", "Matern", s, t), 2, (1,)),
    "sdegp-ddegp": (lambda s, o, t: sdegp_tests._model("ddegp", "Matern", s, t), 2, (1,)),
    "sdegp-gddegp": (lambda s, o, t: sdegp_tests._model("gddegp", "Matern", s, t), 2, (1,)),
}
CASES = [(kind, order, kernel_type) for kind, (_, _, orders) in MODELS.items()
         for order in orders for kernel_type in TYPES]


def _message(smooth, order):
    return (rf"smoothness_parameter={smooth} \(nu = {smooth + 0.5}\) supports derivatives up to "
            rf"order {smooth}; order {order} .* needs smoothness_parameter >= {order}")


@pytest.mark.parametrize("kind, order, kernel_type", CASES)
def test_constructor_refuses_a_kernel_rougher_than_its_order(kind, order, kernel_type):
    build = MODELS[kind][0]
    with pytest.raises(ValueError, match=_message(order - 1, order)):
        build(order - 1, order, kernel_type)


def _params(m, kernel_type, d):
    """A well-conditioned point: the model's length parameters, sigma_f = 1, sigma_n = 1e-3."""
    return np.array(point("Matern", kernel_type, d)[:len(m.bounds) - 2].tolist() + [0.0, -3.0])


@pytest.mark.parametrize("kind, order, kernel_type", CASES)
def test_smallest_allowed_smoothness_trains_and_predicts(kind, order, kernel_type, capsys):
    build, d, _ = MODELS[kind]
    m = build(order, order, kernel_type)
    p = _params(m, kernel_type, d)
    with limit_blas_threads():
        nll = float(m.optimizer.nll_wrapper(p))
    assert np.isfinite(nll) and nll < 1e5                 # not a failure penalty (1e6 a matrix)
    capsys.readouterr()
    m.predict(np.random.default_rng(5).uniform(0, 1, (4, d)), p, calc_cov=True)
    assert "Cholesky" not in capsys.readouterr().out      # the fallback's printed warning


def test_default_smoothness_is_one():
    """``smoothness_parameter=None`` is Matern 3/2: allowed at order 1, refused at order 2."""
    degp_tests._model("Matern", None, 1)
    with pytest.raises(ValueError, match=_message(1, 2)):
        degp_tests._model("Matern", None, 2)


def _factory_kernel(name, smooth, order):
    """The kernel function a factory creates for one input (no model around it)."""
    oti = get_oti_module(1, 1)
    factory = KernelFactory(dim=1, normalize=True, differences_by_dim=[oti.zeros((2, 2))],
                            n_order=order, smoothness_parameter=smooth, oti_module=oti)
    return factory.create_kernel(kernel_name=name, kernel_type="anisotropic")


@pytest.mark.parametrize("smooth, order, allowed", [
    (0, 0, True), (0, 1, False), (1, 1, True), (1, 2, False), (2, 2, True), (2, 3, False),
    (3, 3, True), (3, 1, True)])
def test_factory_rule_is_nu_above_order(smooth, order, allowed):
    """The rule itself, on the factory: allowed exactly when smoothness_parameter >= order, for
    a Matern kernel only (the others are infinitely differentiable)."""
    assert callable(_factory_kernel("SE", smooth, order))
    if allowed:
        assert callable(_factory_kernel("Matern", smooth, order))
    else:
        with pytest.raises(ValueError, match=_message(smooth, order)):
            _factory_kernel("Matern", smooth, order)


# --- a valid model asked for a derivative its kernel is too rough for -----------------------

P = np.array([0.1, 0.0, 0.0, -3.0])                      # two inputs, anisotropic


def _second_derivatives(kind, d, n):
    """predict keywords for second derivatives at n points; the models with a ray per point
    take one prediction ray per derivative (WDEGP 'gddegp': as many as it was trained with)."""
    n_rays = {"gddegp": 1, "wdegp-gddegp": 2, "sdegp-gddegp": 1}.get(kind, 0)
    kw = dict(return_deriv=True,
              derivs_to_predict=[[[t, 2]] for t in range(1, max(n_rays, 1) + 1)])
    if n_rays:
        v = np.random.default_rng(8).normal(size=(n_rays, d, n))
        kw["rays_predict"] = list(v / np.linalg.norm(v, axis=1, keepdims=True))
    return kw


@pytest.mark.parametrize("kind", list(MODELS))
def test_predict_refuses_a_derivative_the_kernel_lacks(kind):
    """Order-1 models asked for second derivatives: Matern 3/2 has none, Matern 5/2 does.
    Each model's predict builds its own higher-order kernel."""
    build, d, _ = MODELS[kind]
    X = np.random.default_rng(7).uniform(0.1, 0.9, (4, d))
    request = _second_derivatives(kind, d, len(X))
    rough = build(1, 1, "anisotropic")
    p = _params(rough, "anisotropic", d)
    rough.predict(X, p, calc_cov=True)                                    # values: fine
    with pytest.raises(ValueError, match=_message(1, 2)):
        rough.predict(X, p, **request)
    _, var = build(2, 1, "anisotropic").predict(X, p, calc_cov=True, **request)
    assert np.all(np.asarray(var) > 0)


@pytest.mark.parametrize("tests, adapters", [
    (degp_tests, (FastDEGPAdapter, PredictAdapter)),
    (gddegp_tests, (FastGDDEGPAdapter, GDDEGPAdapter)),
])
def test_active_learning_refuses_a_derivative_the_kernel_lacks(tests, adapters):
    """Scoring a second-order observation on an order-1 Matern 3/2 model used to return a
    'relative variance' above 1, the ratio of two negative numbers."""
    m = tests._model("Matern", 1, 1)
    x = tests._points()[:1] * 0.9 + 0.03
    R = tests._points()[1:4] * 0.9 + 0.05                 # reference points for the scores
    first = Observations.directional(x, np.array([[0.6, 0.8]]))
    second = Observations.directional(x, np.array([[0.6, 0.8]]), order=2)
    for adapter in adapters:                              # the fast one (its own kernel blocks)
        a = adapter(m, P)                                 # and the one built on predict
        assert a.var(first)[0] > 0
        a.cross_values(R, [first])
        with pytest.raises(ValueError, match=_message(1, 2)):
            a.var(second)
        with pytest.raises(ValueError, match=_message(1, 2)):
            a.cross_values(R, [second])
    post = Posterior(m, P)
    with pytest.raises(ValueError, match=_message(1, 2)):
        post.mse(second)
    with pytest.raises(ValueError, match=_message(1, 2)):
        post.best_direction(x, order=2)


@pytest.mark.parametrize("tests", [degp_tests, gddegp_tests])
def test_second_derivatives_of_matern_five_halves_have_a_prior_covariance(tests):
    """The smallest smoothness allowed at order 2, on an order-1 model: the prior covariance
    of the second-order partials is positive definite and the scores are relative variances."""
    m = tests._model("Matern", 2, 1)
    post = Posterior(m, P)
    x = tests._points()[:1] * 0.9 + 0.03
    H0 = post.prior_cov(directions.partials_at(x, directions.order_alphas(2, 2)))
    assert np.linalg.eigvalsh(H0).min() > 0
    score = float(post.mse(Observations.directional(x, np.array([[0.6, 0.8]]), order=2))[0])
    assert 0 < score <= 1
    _, best = post.best_direction(x, order=2)
    assert score <= best <= 1 + 1e-9


# --- a smoothness that is not a non-negative integer ----------------------------------------

NOT_AN_INTEGER = r"smoothness_parameter to be a non-negative integer p .*; got {}\."


@pytest.mark.parametrize("smooth", [1.5, 0.7])
@pytest.mark.parametrize("kind", list(MODELS))
def test_constructor_refuses_a_smoothness_that_is_not_an_integer(kind, smooth):
    """Every model, at order 1 (where 1.5 passes the order rule: nu = 2 > 1)."""
    with pytest.raises(ValueError, match=NOT_AN_INTEGER.format(smooth)):
        MODELS[kind][0](smooth, 1, "anisotropic")


@pytest.mark.parametrize("smooth", [1.5, -1, -0.5, float("nan"), float("inf")])
def test_factory_refuses_an_invalid_smoothness_for_matern_only(smooth):
    """At order 0, where the order rule has nothing to say about a positive value. The other
    kernels ignore the parameter."""
    assert callable(_factory_kernel("SE", smooth, 0))
    with pytest.raises(ValueError, match=NOT_AN_INTEGER.format(smooth)):
        _factory_kernel("Matern", smooth, 0)


@pytest.mark.parametrize("smooth", [2.0, np.int64(2), np.float64(2.0)])
def test_an_integer_of_any_numeric_type_is_the_same_kernel(smooth):
    """2.0 and numpy scalars are the integer 2: the same likelihood, to the last bit."""
    reference, model = degp_tests._model("Matern", 2, 1), degp_tests._model("Matern", smooth, 1)
    with limit_blas_threads():       # (an optimizer holds its model weakly: keep both alive)
        assert float(model.optimizer.nll_wrapper(P)) == float(reference.optimizer.nll_wrapper(P))
