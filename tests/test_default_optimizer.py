"""The default optimizer of DEGP, DDEGP, GDDEGP, WDEGP and SDEGP: multistart L-BFGS-B from ten Latin hypercube points
with their noise at START_NOISE. Run with: python -m pytest tests/test_default_optimizer.py
"""
import importlib
import inspect
import warnings

import numpy as np
import pytest
from scipy.stats import qmc

warnings.filterwarnings("ignore")
from jetgp.hyperparameter_optimizers import START_NOISE  # noqa: E402
import test_model_memory as models  # noqa: E402  (one small model of each kind)

lbfgs_module = importlib.import_module("jetgp.hyperparameter_optimizers.lbfgs")
KINDS = list(models.BUILDERS)


@pytest.fixture
def starts(monkeypatch):
    """The starting points handed to scipy, in order."""
    seen, real = [], lbfgs_module.minimize

    def spy(fun, x0, **kwargs):
        seen.append(np.array(x0, dtype=float))
        return real(fun, x0, **kwargs)

    monkeypatch.setattr(lbfgs_module, "minimize", spy)
    return seen


def drawn(model, n=10, seed=42):
    lo, hi = np.array(model.bounds, dtype=float).T
    return qmc.scale(qmc.LatinHypercube(d=len(lo), seed=seed).random(n=n), lo, hi)


@pytest.mark.parametrize("kind", KINDS)
def test_default_call(starts, kind):
    model = models.BUILDERS[kind]()
    params = model.optimize_hyperparameters()
    expected = drawn(model)
    expected[:, -1] = START_NOISE
    assert np.array_equal(starts, expected)
    assert model.opt_nll == pytest.approx(model.optimizer.nll_wrapper(params), abs=0.02)


@pytest.mark.parametrize("kind", KINDS)
def test_start_noise_none_keeps_the_starts_as_drawn(starts, kind):
    model = models.BUILDERS[kind]()
    model.optimize_hyperparameters(start_noise=None, n_restart_optimizer=2)
    assert np.array_equal(starts, drawn(model, n=2))


@pytest.mark.parametrize("kind", KINDS)
def test_another_optimizer_is_not_given_start_noise(starts, kind):
    model = models.BUILDERS[kind]()
    given = {}

    def recorder(func, lb, ub, **kwargs):
        given.update(kwargs)
        x = 0.5 * (np.array(lb) + np.array(ub))
        return x, func(x)

    model.optimize_hyperparameters(optimizer=recorder)
    assert given == {}
    assert starts == []


@pytest.mark.parametrize("kind", KINDS)
def test_a_removed_optimizer_says_what_to_call(kind):
    model = models.BUILDERS[kind]()
    with pytest.raises(ValueError, match="'pso' was removed.*archive/optimizers"):
        model.optimize_hyperparameters(optimizer="pso", pop_size=4, n_generations=2)
    with pytest.raises(ValueError, match="Unknown optimizer 'lbgfs'. Available: .'lbfgs'."):
        model.optimize_hyperparameters(optimizer="lbgfs")


@pytest.mark.parametrize("kind", KINDS)
def test_signature(kind):
    method = type(models.BUILDERS[kind]().optimizer).optimize_hyperparameters
    assert inspect.signature(method).parameters["optimizer"].default == "lbfgs"
