"""The multistart L-BFGS optimizer's options: where its descents start (seed, start_noise, x0, the bounds) and what it
says about options it does not know. Run with: python -m pytest tests/test_lbfgs_options.py
"""
import importlib
import warnings

import numpy as np
import pytest
from scipy.stats import qmc

from jetgp.hyperparameter_optimizers import lbfgs

# The package binds the name `lbfgs` to the function, which hides the module of the same name.
lbfgs_module = importlib.import_module("jetgp.hyperparameter_optimizers.lbfgs")

LB, UB = np.array([-2.0, -1.0, -16.0]), np.array([1.0, 5.0, -3.0])


def bowl(x):
    return float(np.sum((x - 0.1) ** 2)), 2.0 * (x - 0.1)


@pytest.fixture
def starts(monkeypatch):
    """The starting points handed to scipy, in order."""
    seen, real = [], lbfgs_module.minimize

    def spy(fun, x0, **kwargs):
        seen.append(np.array(x0, dtype=float))
        return real(fun, x0, **kwargs)

    monkeypatch.setattr(lbfgs_module, "minimize", spy)
    return seen


def run(lb=LB, ub=UB, **options):
    return lbfgs(lambda x: bowl(x)[0], lb, ub, func_and_grad=bowl, **options)


def latin(seed, n=10, lb=LB, ub=UB):
    return qmc.scale(qmc.LatinHypercube(d=len(lb), seed=seed).random(n=n), lb, ub)


def test_default_starts_are_the_latin_hypercube_of_seed_42(starts):
    run()
    assert np.array_equal(starts, latin(42))


def test_seed_sets_the_starts(starts):
    run(seed=7, n_restart_optimizer=4)
    assert np.array_equal(starts, latin(7, n=4))
    starts.clear()
    run(seed=7, n_restart_optimizer=4, strategy="sobol")
    assert np.array_equal(starts, qmc.scale(qmc.Sobol(d=3, seed=7).random(n=4), LB, UB))


def test_seed_none_draws_new_starts(starts):
    run(seed=None, n_restart_optimizer=3)
    run(seed=None, n_restart_optimizer=3)
    assert not np.array_equal(starts[:3], starts[3:])


@pytest.mark.parametrize("strategy", ["lhs", "sobol", "random"])
def test_start_noise_moves_only_the_last_coordinate(starts, strategy):
    np.random.seed(0)
    run(strategy=strategy, n_restart_optimizer=4)
    drawn = np.array(starts)
    starts.clear()
    np.random.seed(0)
    run(strategy=strategy, n_restart_optimizer=4, start_noise=-3.5)
    moved = np.array(starts)
    assert np.array_equal(moved[:, :-1], drawn[:, :-1])
    assert np.all(moved[:, -1] == -3.5)


def test_x0_is_used_as_given(starts):
    x0 = np.array([0.0, 0.0, -9.0])
    run(x0=x0, start_noise=-3.5, n_restart_optimizer=3)
    assert np.array_equal(starts[0], x0)
    assert np.array_equal(x0, [0.0, 0.0, -9.0])
    assert [s[-1] for s in starts[1:]] == [-3.5, -3.5]


@pytest.mark.parametrize("bounds, expected", [((-16, -15.99), -15.99), ((-2, 0), -2.0), ((-16, 0), -3.5)])
def test_start_noise_stays_inside_the_bounds(starts, bounds, expected):
    lb, ub = np.append(LB[:-1], bounds[0]), np.append(UB[:-1], bounds[1])
    run(lb, ub, start_noise=-3.5, n_restart_optimizer=3)
    assert [s[-1] for s in starts] == [expected] * 3


@pytest.mark.parametrize("option", ["n_restarts", "pop_size", "exclusion_radius"])
def test_unknown_option_is_named_in_a_warning(option):
    with pytest.warns(UserWarning, match=option):
        x, value = run(**{option: 5})
    assert (x, value) == (pytest.approx(run()[0]), pytest.approx(run()[1]))


def test_known_options_do_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        run(n_restart_optimizer=2, x0=np.array([0.0, 0.0, -9.0]), strategy="lhs", seed=1, start_noise=-3.5,
            maxiter=50, ftol=1e-8, gtol=1e-8, disp=False, debug=False, grad_func=None)


def test_a_model_with_its_noise_pinned_trains(starts):
    """The noise page's way of pinning the noise (docs/source/theory/observation_noise.rst) leaves -3.5 outside."""
    from jetgp.full_degp.degp import degp
    X = np.linspace(-1.0, 1.0, 6).reshape(-1, 1)
    model = degp(X, [np.sin(3 * X), 3 * np.cos(3 * X)], n_order=1, n_bases=1, der_indices=[[[[1, 1]]]],
                 derivative_locations=[list(range(6))], normalize=True, kernel="SE", kernel_type="anisotropic")
    model.bounds[-1] = (-16, -15.99)
    params = model.optimize_hyperparameters(optimizer="lbfgs", n_restart_optimizer=3, start_noise=-3.5)
    assert [s[-1] for s in starts] == [-15.99] * 3
    assert -16 <= params[-1] <= -15.99
    assert np.abs(model.predict(X, params) - np.sin(3 * X).reshape(1, -1)).max() < 1e-3
