"""BLAS thread limit applied while JetGP trains and predicts (jetgp.threads).

JetGP limits BLAS to the physical core count inside each model's optimize_hyperparameters and
predict, unless the user has set a thread variable or JETGP_BLAS_THREADS says otherwise, and restores
the previous setting afterwards. Run with: python -m pytest tests/test_threads.py
"""
import warnings

import numpy as np
import pytest
from threadpoolctl import threadpool_info

warnings.filterwarnings("ignore")
from jetgp import threads  # noqa: E402

USER_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "JETGP_BLAS_THREADS")


def blas_threads():
    return [i["num_threads"] for i in threadpool_info() if i["user_api"] == "blas"]


@pytest.fixture
def clean_env(monkeypatch):
    for v in USER_VARS:
        monkeypatch.delenv(v, raising=False)
    return monkeypatch


def test_physical_cores_is_positive_or_unknown():
    n = threads.physical_cores()
    assert n is None or n >= 1


def test_default_is_physical_cores(clean_env):
    assert threads.blas_thread_limit() == threads.physical_cores()


@pytest.mark.parametrize("value, expected", [("3", 3), ("off", None), ("0", None)])
def test_jetgp_variable(clean_env, value, expected):
    clean_env.setenv("JETGP_BLAS_THREADS", value)
    assert threads.blas_thread_limit() == expected


def test_invalid_jetgp_variable_is_ignored_with_warning(clean_env):
    clean_env.setenv("JETGP_BLAS_THREADS", "lots")
    with pytest.warns(UserWarning, match="JETGP_BLAS_THREADS"):
        assert threads.blas_thread_limit() is None


@pytest.mark.parametrize("var", ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"])
def test_user_thread_setting_is_respected(clean_env, var):
    clean_env.setenv(var, "5")
    assert threads.blas_thread_limit() is None


def test_limit_applies_inside_and_restores_after(clean_env):
    clean_env.setenv("JETGP_BLAS_THREADS", "2")
    before = blas_threads()
    with threads.limit_blas_threads():
        assert all(n == 2 for n in blas_threads())
    assert blas_threads() == before


def test_model_methods_run_under_the_limit(clean_env):
    from jetgp.full_degp.degp import degp

    clean_env.setenv("JETGP_BLAS_THREADS", "2")
    rng = np.random.default_rng(0)
    X = rng.random((6, 2))
    y = np.sin(3 * X[:, 0]) + X[:, 1] ** 2
    g = np.column_stack([3 * np.cos(3 * X[:, 0]), 2 * X[:, 1]])
    model = degp(X, [y.reshape(-1, 1), g[:, :1], g[:, 1:]], n_order=1, n_bases=2,
                 der_indices=[[[[1, 1]], [[2, 1]]]], normalize=True, kernel="SE", kernel_type="anisotropic")
    seen = {}

    def fake_optimize(*args, **kwargs):
        seen["threads"] = blas_threads()
        return np.array([0.5 * (lo + hi) for lo, hi in model.bounds])

    clean_env.setattr(model.optimizer, "optimize_hyperparameters", fake_optimize)
    before = blas_threads()
    model.optimize_hyperparameters()
    assert all(n == 2 for n in seen["threads"])
    assert blas_threads() == before
