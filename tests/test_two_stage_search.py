"""The two-stage multistart search (rough descents, then one full descent per valley) and the sparse twin that the models'
rough descents use. Run with: python -m pytest tests/test_two_stage_search.py
"""
import gc
import importlib
import weakref

import numpy as np
import pytest

from jetgp.full_degp.degp import degp
from jetgp.full_gddegp.gddegp import gddegp
from jetgp.hyperparameter_optimizers import lbfgs
from jetgp.sdegp.twin import sparse_twin
import test_model_memory as models  # one small model of each kind

lbfgs_module = importlib.import_module("jetgp.hyperparameter_optimizers.lbfgs")
KINDS = list(models.BUILDERS)
WITH_TWIN = ["degp", "ddegp", "gddegp"]
LB, UB = np.array([-2.0, -1.0, -16.0]), np.array([2.0, 1.0, -3.0])


def two_valleys(x):
    """Valleys near x0 = -1 (the lowest) and x0 = 1; flat in the last coordinate."""
    value = (x[0] ** 2 - 1) ** 2 + 0.2 * x[0] + x[1] ** 2
    return float(value), np.array([4 * x[0] * (x[0] ** 2 - 1) + 0.2, 2 * x[1], 0.0])


@pytest.fixture
def descents(monkeypatch):
    """(iterations allowed, start, end) of every descent, in order."""
    seen, real = [], lbfgs_module.minimize

    def spy(fun, x0, **kwargs):
        start = np.array(x0, dtype=float)
        result = real(fun, x0, **kwargs)
        seen.append((kwargs["options"]["maxiter"], start, np.array(result.x)))
        return result

    monkeypatch.setattr(lbfgs_module, "minimize", spy)
    return seen


def run(**options):
    options = {"func_and_grad": two_valleys, "rough_iterations": 20, "start_noise": -3.5, "agree": 99, **options}
    return lbfgs(lambda x: two_valleys(x)[0], LB, UB, **options)


def test_every_valley_gets_one_full_descent(descents):
    x, value = run()
    assert [d[0] for d in descents] == [20] * 10 + [200] * 2
    assert sorted(np.sign(d[2][0]) for d in descents[10:]) == [-1, 1]
    assert x[0] == pytest.approx(-1.02, abs=0.01) and value == two_valleys(x)[0]


def test_the_noise_is_put_back_after_rough_descents_of_a_cheaper_function(descents):
    def falling_noise(x):
        """As two_valleys, with a rough stage that ends at the lowest noise."""
        value, gradient = two_valleys(x)
        return value + 0.01 * x[2], gradient + np.array([0.0, 0.0, 0.01])

    run(rough_func_and_grad=falling_noise)
    assert all(d[2][-1] < -3.5 for d in descents if d[0] == 20)
    assert [d[1][-1] for d in descents if d[0] == 200] == [-3.5, -3.5]
    descents.clear()
    run(func_and_grad=falling_noise)                     # its own rough descents: their ends are kept whole
    ends = [d[2] for d in descents if d[0] == 20]
    assert all(any(np.array_equal(d[1], e) for e in ends) for d in descents if d[0] == 200)


def test_a_larger_noise_of_a_cheaper_function_is_kept(descents):
    """It belongs to the valley: from a small noise, the descent can end where the noise counts as part of the function."""
    def rising_noise(x):
        value, gradient = two_valleys(x)
        return value - 0.01 * x[2], gradient - np.array([0.0, 0.0, 0.01])

    run(rough_func_and_grad=rising_noise)
    ends = [d[2][-1] for d in descents if d[0] == 20]
    starts = [d[1][-1] for d in descents if d[0] == 200]
    assert min(ends) > -3.5 and starts and set(starts) <= set(ends)


@pytest.mark.parametrize("agree", [1, 2, 4])
def test_no_more_starts_once_enough_share_the_lowest_valley(descents, agree):
    run(agree=agree)
    ends = [d[2] for d in descents if d[0] == 20]
    values = [two_valleys(e)[0] for e in ends]

    def sharing(n):
        low = ends[int(np.argmin(values[:n]))]
        return sum(np.abs(e - low)[:-1].max() <= 0.3 for e in ends[:n])

    assert sharing(len(ends)) == agree
    assert all(sharing(n) < agree for n in range(1, len(ends)))


def test_the_rough_function_is_used_for_the_rough_descents_only(descents):
    calls = {"cheap": 0, "real": 0}

    def cheap(x):
        calls["cheap"] += 1
        value, gradient = two_valleys(x)
        return value - 100.0, gradient

    def real(x):
        calls["real"] += 1
        return two_valleys(x)

    x, value = run(func_and_grad=real, rough_func_and_grad=cheap)
    assert calls["cheap"] > 0 and calls["real"] > 0
    assert value == two_valleys(x)[0]                       # not the cheap function's
    calls.update(cheap=0, real=0)
    run(func_and_grad=real, rough_func_and_grad=cheap, rough_iterations=None)
    assert calls["cheap"] == 0


def test_a_single_start_is_descended_to_its_end(descents):
    run(n_restart_optimizer=1, rough_func_and_grad=lambda x: pytest.fail("a rough descent"))
    assert [d[0] for d in descents] == [200]


def test_one_stage_by_default(descents):
    lbfgs(lambda x: two_valleys(x)[0], LB, UB, func_and_grad=two_valleys)
    assert [d[0] for d in descents] == [200] * 10


@pytest.mark.parametrize("form", [dict(func_and_grad=None), dict(func_and_grad=None, grad_func=lambda x: two_valleys(x)[1])])
def test_without_a_joint_value_and_gradient(form):
    x, value = run(**form)
    assert x[0] == pytest.approx(-1.02, abs=0.01) and value == two_valleys(x)[0]


def test_the_last_coordinate_counts_unless_it_is_the_noise(descents):
    """Ten starts, two valleys in x0; the last coordinate stays where it started."""
    run(start_noise=None)
    assert sum(d[0] == 200 for d in descents) > 2
    descents.clear()
    run()
    assert sum(d[0] == 200 for d in descents) == 2


# --- the sparse twin -----------------------------------------------------------------------

@pytest.mark.parametrize("kind", KINDS)
def test_which_models_have_a_twin(kind):
    model = models.BUILDERS[kind]()
    twin = sparse_twin(model)
    assert (twin is not None) == (kind in WITH_TWIN)
    if twin is not None:
        assert np.allclose(np.array(twin.bounds, float), np.array(model.bounds, float))
        value, gradient = twin.optimizer.nll_and_grad(np.array([-0.3, -0.3, 0.0, -3.5]))
        assert np.isfinite(value) and np.all(np.isfinite(gradient)) and gradient.shape == (4,)


@pytest.mark.parametrize("kind", KINDS)
def test_the_models_rough_descents_use_the_twin(descents, monkeypatch, kind):
    import jetgp.sdegp.twin as twin_module
    calls, real = [0], twin_module.rough_objective

    def counted(model):
        objective = real(model)
        if objective is None:
            return None
        return lambda x: (calls.__setitem__(0, calls[0] + 1), objective(x))[1]

    monkeypatch.setattr(twin_module, "rough_objective", counted)
    model = models.BUILDERS[kind]()
    params = model.optimize_hyperparameters(rough_iterations=20)
    assert descents[0][0] == 20 and descents[-1][0] == 200
    assert (calls[0] > 0) == (kind in WITH_TWIN)
    assert model.opt_nll == pytest.approx(model.optimizer.nll_wrapper(params), abs=0.02)
    calls[0] = 0
    model.optimize_hyperparameters(rough_iterations=None)
    assert calls[0] == 0


X = models.X
VALUES = np.sin(3 * X[:, :1]) + X[:, 1:] ** 2
SLOPES = np.hstack([3 * np.cos(3 * X[:, :1]), 2 * X[:, 1:]])
N = len(X)


def test_partial_derivatives_noise_and_fixed_normalization_reach_the_twin():
    some = [0, 2, 5, 7]
    old = degp(X, [VALUES], n_order=0, n_bases=2, der_indices=None)
    noise = np.full(N + len(some), 0.05)
    model = degp(X, [VALUES, SLOPES[some, 1:]], n_order=1, n_bases=2, der_indices=[[[[2, 1]]]], derivative_locations=[some],
                 sigma_data=noise, kernel="Matern", smoothness_parameter=2, normalization=old.normalization)
    twin = sparse_twin(model)
    assert twin is not None
    assert twin.kernel == "Matern" and twin.kernel_factory.alpha == 2
    assert twin._noise_by_point is not None
    assert np.allclose(twin.x_train_normalized, model.x_train)


def test_a_values_only_gddegp_has_a_values_only_twin():
    model = gddegp(X, [VALUES], 1, [], [], derivative_locations=[], n_bases=2)
    twin = sparse_twin(model)
    assert twin is not None and twin.n_order == 0


def test_no_twin_for_two_points():
    model = degp(X[:2], [VALUES[:2]], n_order=0, n_bases=2, der_indices=None)
    assert sparse_twin(model) is None
    assert np.all(np.isfinite(model.optimize_hyperparameters(n_restart_optimizer=2, rough_iterations=20)))


@pytest.mark.parametrize("kind", WITH_TWIN)
def test_the_twin_does_not_outlive_the_training(kind, monkeypatch):
    import jetgp.sdegp.twin as twin_module
    born, real = [], twin_module.sparse_twin

    def spy(model):
        twin = real(model)
        born.append(weakref.ref(twin))
        return twin

    monkeypatch.setattr(twin_module, "sparse_twin", spy)
    model = models.BUILDERS[kind]()
    model.optimize_hyperparameters(n_restart_optimizer=2, rough_iterations=20)
    gc.collect()
    assert len(born) == 1 and born[0]() is None


@pytest.mark.parametrize("kind", KINDS)
def test_the_models_search_in_one_stage_unless_asked(descents, monkeypatch, kind):
    import jetgp.sdegp.twin as twin_module
    monkeypatch.setattr(twin_module, "sparse_twin", lambda model: pytest.fail("a twin was built"))
    models.BUILDERS[kind]().optimize_hyperparameters(n_restart_optimizer=3)
    assert [d[0] for d in descents] == [200] * 3


def test_a_callers_own_function_is_not_replaced_by_the_twin(descents, monkeypatch):
    import jetgp.sdegp.twin as twin_module
    monkeypatch.setattr(twin_module, "sparse_twin", lambda model: pytest.fail("a twin was built"))
    model = models.BUILDERS["degp"]()
    model.optimize_hyperparameters(n_restart_optimizer=2, rough_iterations=20, func_and_grad=model.optimizer.nll_and_grad)
    assert [d[0] for d in descents][:2] == [20, 20] and descents[-1][0] == 200
