"""The relative nugget K + EPS diag(K) (jetgp.nugget) with every kernel, in every model.

The model files (``test_nugget_<model>.py``) use the anisotropic SE kernel, plus Matern 5/2
for one gradient case each. The nugget's own lines do not depend on the kernel, but what they
feed does: every optimizer has one gradient branch per kernel and kernel type, RQ and SineExp
bring their own hyperparameters, and each kernel rounds K differently. So here, for SE, RQ and
SineExp, anisotropic and isotropic, in every model, submodel type and order of the model
files (and for Matern 5/2 in the first of each model: its construction is slow), with a
nugget:

- both gradient paths (``nll_and_grad``, ``nll_grad``) must match finite differences, at a
  noise as large as the nugget, so that their order matters too;
- at hyperparameters where K is numerically singular, every matrix an optimizer factors must
  factorize and satisfy cond(D^-1/2 K D^-1/2) <= 1 + n / EPS, at the EPS to ship.

The active-learning rules are tested per kernel in the model files.
"""
import warnings

import numpy as np
import pytest

import jetgp.full_ddegp.optimizer as ddegp_optimizer
import jetgp.full_degp.optimizer as degp_optimizer
import jetgp.full_gddegp.optimizer as gddegp_optimizer
import jetgp.sdegp.optimizer as sdegp_optimizer
import jetgp.wdegp.optimizer as wdegp_optimizer
from jetgp import nugget
from jetgp.threads import limit_blas_threads

warnings.filterwarnings("ignore")
import test_nugget_ddegp as ddegp_tests  # noqa: E402
import test_nugget_degp as degp_tests  # noqa: E402
import test_nugget_gddegp as gddegp_tests  # noqa: E402
import test_nugget_sdegp as sdegp_tests  # noqa: E402
import test_nugget_wdegp as wdegp_tests  # noqa: E402
from nugget_kernels import CHEAP, SMOOTHNESS, TYPES, point, singular_point  # noqa: E402

OPTIMIZERS = (degp_optimizer, ddegp_optimizer, gddegp_optimizer, sdegp_optimizer, wdegp_optimizer)

# name: (model(kernel, smoothness, kernel type), number of inputs)
KINDS = {
    "degp": (lambda k, s, t: degp_tests._model(k, s, 1, t), 2),
    "degp-order2": (lambda k, s, t: degp_tests._model(k, s, 2, t), 2),
    "ddegp": (lambda k, s, t: ddegp_tests._model(k, s, 1, t), 3),
    "ddegp-order2": (lambda k, s, t: ddegp_tests._model(k, s, 2, t), 3),
    "gddegp": (lambda k, s, t: gddegp_tests._model(k, s, 1, t), 2),
    "gddegp-order2": (lambda k, s, t: gddegp_tests._model(k, s, 2, t), 2),
    "sdegp-degp": (lambda k, s, t: sdegp_tests._model("degp", k, s, t), 2),
    "sdegp-ddegp": (lambda k, s, t: sdegp_tests._model("ddegp", k, s, t), 2),
    "sdegp-gddegp": (lambda k, s, t: sdegp_tests._model("gddegp", k, s, t), 2),
    "wdegp-degp": (lambda k, s, t: wdegp_tests._model("degp", k, s, 1, t), 2),
    "wdegp-degp-order2": (lambda k, s, t: wdegp_tests._model("degp", k, s, 2, t), 2),
    "wdegp-ddegp": (lambda k, s, t: wdegp_tests._model("ddegp", k, s, 1, t), 2),
    "wdegp-gddegp": (lambda k, s, t: wdegp_tests._model("gddegp", k, s, 1, t), 2),
}
MATERN_KINDS = ("degp", "ddegp", "gddegp", "sdegp-degp", "wdegp-degp")     # one per optimizer
CASES = ([(kind, kernel, kernel_type) for kind in KINDS for kernel, kernel_type in CHEAP]
         + [(kind, "Matern", kernel_type) for kind in MATERN_KINDS for kernel_type in TYPES])
# anisotropic Matern has its gradient case in every model file
GRADIENT_CASES = [case for case in CASES if case[1:] != ("Matern", "anisotropic")]


@pytest.fixture
def set_eps(monkeypatch):
    return lambda value: monkeypatch.setattr(nugget, "EPS", value)


def _model(kind, kernel, kernel_type):
    return KINDS[kind][0](kernel, SMOOTHNESS[kernel], kernel_type)


def _finite_differences(optimizer, p, h=1e-4):
    """Fourth-order central differences of the NLL. (Second-order ones at h = 1e-5, as in the
    model files, leave 5e-8 with SineExp, whose NLL has large third derivatives.)"""
    def central(step):
        g = np.zeros_like(p)
        for j in range(len(p)):
            e = np.zeros_like(p)
            e[j] = step
            g[j] = (optimizer.nll_wrapper(p + e) - optimizer.nll_wrapper(p - e)) / (2 * step)
        return g

    return (4 * central(h) - central(2 * h)) / 3


@pytest.mark.parametrize("kind, kernel, kernel_type", GRADIENT_CASES)
def test_gradient_matches_finite_differences(set_eps, kind, kernel, kernel_type):
    p = point(kernel, kernel_type, KINDS[kind][1], sigma_n=-1.0)
    m = _model(kind, kernel, kernel_type)         # one model: optimizers read EPS at every call
    set_eps(1e-2)
    with limit_blas_threads():
        grad = np.array(m.optimizer.nll_and_grad(p)[1])
        grad_only = np.array(m.optimizer.nll_grad(p))
        fd = _finite_differences(m.optimizer, p)
    scale = np.abs(fd).max()
    assert np.abs(grad - fd).max() < 1e-9 * scale
    assert np.abs(grad_only - fd).max() < 1e-9 * scale
    set_eps(0.0)
    with limit_blas_threads():
        grad0 = np.array(m.optimizer.nll_and_grad(p)[1])
    assert np.abs(grad - grad0).max() > 1e-3 * scale     # the test can see a missing term


@pytest.mark.parametrize("kind, kernel, kernel_type", CASES)
def test_every_matrix_stays_under_the_bound(set_eps, monkeypatch, kind, kernel, kernel_type):
    eps = 1e-12
    recorded = []                                 # (copies of) every matrix handed to cho_factor
    for module in OPTIMIZERS:
        def recording(K, *args, _cho_factor=module.cho_factor, **kwargs):
            recorded.append(np.array(K, copy=True))
            return _cho_factor(K, *args, **kwargs)

        monkeypatch.setattr(module, "cho_factor", recording)
    set_eps(eps)
    m = _model(kind, kernel, kernel_type)
    with limit_blas_threads():
        m.optimizer.nll_wrapper(singular_point(kernel, kernel_type, KINDS[kind][1]))
    assert len(recorded) == getattr(m, "num_submodels", 1)    # no optimizer stopped at a failure
    worst = 0.0
    for K in recorded:
        np.linalg.cholesky(K)                     # raises if K does not factorize
        d = np.sqrt(np.diag(K))
        cond = np.linalg.cond(K / np.outer(d, d))
        assert cond <= 1 + len(K) / eps
        worst = max(worst, cond * eps / len(K))
    assert worst > 0.1                            # and the point really is near singular
