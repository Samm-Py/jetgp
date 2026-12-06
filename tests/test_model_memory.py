"""Discarded models are freed at once, and SDEGP never builds its global differences in training.

A model owns its optimizer; if the optimizer held the model strongly, the cycle would keep a
discarded model (and its large OTI arrays) alive until the next full garbage collection, which in a
loop of model builds piled up gigabytes. SDEGP's global n x n differences (about 1.5 GB at N = 200
in 20D) are only for the fallback path, so they are built on first use.
Run with: python -m pytest tests/test_model_memory.py
"""
import gc
import warnings
import weakref

import numpy as np
import pytest

warnings.filterwarnings("ignore")
from jetgp.full_degp.degp import degp  # noqa: E402
from jetgp.full_ddegp.ddegp import ddegp  # noqa: E402
from jetgp.full_gddegp.gddegp import gddegp  # noqa: E402
from jetgp.wdegp.wdegp import wdegp  # noqa: E402
from jetgp.sdegp.sdegp import sdegp  # noqa: E402
from jetgp.sdegp.optimizer import Optimizer  # noqa: E402

N = 12
_rng = np.random.default_rng(0)
X = _rng.random((N, 2))
Y = (np.sin(3 * X[:, 0]) + X[:, 1] ** 2).reshape(-1, 1)
G = np.column_stack([3 * np.cos(3 * X[:, 0]), 2 * X[:, 1]])
ALL = list(range(N))
DER = [[[[1, 1]], [[2, 1]]]]
RAYS_LIST = [np.tile([[1.0], [0.0]], (1, N)), np.tile([[0.0], [1.0]], (1, N))]

BUILDERS = {
    "degp": lambda: degp(X, [Y, G[:, :1], G[:, 1:]], n_order=1, n_bases=2, der_indices=DER,
                         derivative_locations=[ALL, ALL]),
    "ddegp": lambda: ddegp(X, [Y, G[:, :1], G[:, 1:]], n_order=1, der_indices=DER, rays=np.eye(2),
                           derivative_locations=[ALL, ALL]),
    "gddegp": lambda: gddegp(X, [Y, G[:, :1], G[:, 1:]], n_order=1, rays_list=RAYS_LIST,
                             derivative_locations=[ALL, ALL], der_indices=DER),
    "wdegp": lambda: wdegp(X, [[Y, G[:6, :1], G[:6, 1:]], [Y, G[6:, :1], G[6:, 1:]]], n_order=1, n_bases=2,
                           derivative_locations=[[list(range(6))] * 2, [list(range(6, N))] * 2],
                           der_indices=[DER, DER]),
    "sdegp": lambda: sdegp(X, [Y, G[:, 0], G[:, 1]], n_order=1, m=3),
}


@pytest.fixture
def no_gc():
    gc.collect()
    gc.disable()
    yield
    gc.enable()


@pytest.mark.parametrize("name", list(BUILDERS))
def test_discarded_model_is_freed_without_garbage_collection(name, no_gc):
    model = BUILDERS[name]()
    ref = weakref.ref(model)
    del model
    assert ref() is None


def test_sdegp_and_its_prediction_model_are_freed_after_predict(no_gc):
    model = BUILDERS["sdegp"]()
    model.predict(X[:3], np.array([-0.3, -0.3, 0.0, -3.0]), calc_cov=False)
    refs = weakref.ref(model), weakref.ref(model._full_predict_model)
    del model
    assert all(r() is None for r in refs)


def test_sdegp_training_never_builds_the_global_differences():
    model = BUILDERS["sdegp"]()
    assert model.submodel_views is not None and model._differences_by_dim is None
    x0 = np.array([-0.3, -0.3, 0.0, -3.0])
    model.optimizer.nll_and_grad(x0)
    model.optimizer.nll_wrapper(x0)
    assert model._differences_by_dim is None


def test_sdegp_global_differences_on_demand_give_the_same_likelihood():
    model = BUILDERS["sdegp"]()
    x0 = np.array([-0.3, -0.3, 0.0, -3.0])
    local_nll, local_grad = model.optimizer.nll_and_grad(x0)
    glob = Optimizer(model)
    glob._inner = None                     # force the global path, which builds the differences
    global_nll, global_grad = glob.nll_and_grad(x0)
    assert model._differences_by_dim is not None
    assert model.kernel_factory.differences_by_dim is model._differences_by_dim
    assert global_nll == pytest.approx(local_nll, rel=1e-12)
    np.testing.assert_allclose(global_grad, local_grad, rtol=1e-9)
