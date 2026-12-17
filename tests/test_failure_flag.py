"""One failure flag on every optimizer: ``optimizer._failed``.

After ``nll_wrapper``, ``nll_grad`` or ``nll_and_grad``, ``_failed`` says whether that call had a
factorization rejected (the Cholesky of a kernel matrix that is not positive definite); every
call clears it first. The returned value cannot say it: DEGP, DDEGP, GDDEGP and SDEGP return
exactly 1e6, which a real NLL can exceed, and WDEGP adds 1e6 per rejected submodel to the NLL of
the others. SDEGP sums over its submodels' own optimizers, and its flag is set when one of
theirs is.

A rejection is produced in two ways, neither relying on rounding:

- ``nugget.EPS = -2``: K - 2 diag(K) plus the noise has a negative diagonal, so LAPACK rejects
  every matrix;
- a ``cho_factor`` that rejects one chosen matrix of a call (one submodel of several).

The models are those of ``test_nugget_kernels.py`` (every optimizer, every submodel type, orders
1 and 2), with the anisotropic SE. Not tested here: SDEGP's guard on a submodel NLL above 1e8,
which sets the flag without a rejected factorization.
"""
import warnings

import numpy as np
import pytest

import jetgp.full_gddegp.optimizer as gddegp_optimizer
import jetgp.sdegp.optimizer as sdegp_optimizer
import jetgp.wdegp.optimizer as wdegp_optimizer
from jetgp import nugget
from jetgp.threads import limit_blas_threads

warnings.filterwarnings("ignore")
import test_nugget_kernels as tk  # noqa: E402
from nugget_kernels import point  # noqa: E402

KINDS = list(tk.KINDS)
METHODS = ("nll_wrapper", "nll_grad", "nll_and_grad")


@pytest.fixture
def set_eps(monkeypatch):
    return lambda value: monkeypatch.setattr(nugget, "EPS", value)


def _model(kind):
    """The model and a well-conditioned point of its hyperparameters."""
    return tk._model(kind, "SE", "anisotropic"), point("SE", "anisotropic", tk.KINDS[kind][1])


def _call(m, method, p):
    """(value, gradient) of one optimizer call; None for the part the method does not return."""
    with limit_blas_threads():
        result = getattr(m.optimizer, method)(p)
    return {"nll_wrapper": (result, None), "nll_grad": (None, result),
            "nll_and_grad": result}[method]


def _reject(monkeypatch, module, k):
    """From now on the module's ``cho_factor`` rejects the k-th matrix it is given (from 0)."""
    seen = []

    def rejecting(K, *args, _cho_factor=module.cho_factor, **kwargs):
        seen.append(K.shape)
        if len(seen) == k + 1:
            raise np.linalg.LinAlgError("rejected by the test")
        return _cho_factor(K, *args, **kwargs)

    monkeypatch.setattr(module, "cho_factor", rejecting)
    return seen


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("kind", KINDS)
def test_flag_follows_the_factorization(set_eps, kind, method):
    shipped = nugget.EPS
    m, p = _model(kind)
    assert m.optimizer._failed is False           # a new optimizer has the flag
    value, grad = _call(m, method, p)
    assert not m.optimizer._failed                # K factorizes
    assert value is None or value < 1e6
    assert grad is None or np.any(grad)

    set_eps(-2.0)                                 # every K gets a negative diagonal
    value, grad = _call(m, method, p)
    assert m.optimizer._failed
    assert value is None or value >= 1e6          # the penalty (WDEGP: one per submodel)
    assert value is None or value == 1e6 or kind.startswith("wdegp")
    assert grad is None or not np.any(grad)

    set_eps(shipped)
    _call(m, method, p)
    assert not m.optimizer._failed                # the call clears the flag of the one before


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("kind", ["wdegp-degp", "wdegp-ddegp", "wdegp-gddegp"])
def test_one_rejected_submodel_sets_wdegp_flag(monkeypatch, kind, method):
    m, p = _model(kind)
    seen = _reject(monkeypatch, wdegp_optimizer, 1)          # the second submodel of three
    value, grad = _call(m, method, p)
    assert m.optimizer._failed
    # nll_wrapper goes on to the third submodel, whose success must not clear the flag
    assert len(seen) == (3 if method == "nll_wrapper" else 2)
    # the value is the other submodels' NLL plus 1e6: it does not show the failure by itself
    assert value is None or value != 1e6


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("kind, module", [("sdegp-degp", sdegp_optimizer),
                                          ("sdegp-ddegp", sdegp_optimizer),
                                          ("sdegp-gddegp", gddegp_optimizer)])
def test_one_rejected_submodel_sets_sdegp_flag(monkeypatch, kind, module, method):
    m, p = _model(kind)
    assert m.num_submodels > 2 and len(m.optimizer._inner) == m.num_submodels
    seen = _reject(monkeypatch, module, 1)        # the second submodel's matrix
    value, grad = _call(m, method, p)
    assert m.optimizer._failed                    # the model's optimizer, not only the submodel's
    assert [opt._failed for opt in m.optimizer._inner[:2]] == [False, True]
    assert len(seen) == 2                         # the sum stops at the first failure
    assert value is None or value == 1e6
    assert grad is None or not np.any(grad)
