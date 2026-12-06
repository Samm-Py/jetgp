"""SDEGP per-submodel kernels (sdegp._SubmodelView) match the global n x n kernel path.

Each SDEGP submodel couples only its own points (one slice or two adjacent slices), so the model now
builds a kernel per submodel on its local points instead of one kernel over all n^2 point pairs.
Local indices keep the global order, so each K matrix is entry-for-entry the same: the NLL should be
bitwise identical and the gradient equal to rounding (it is summed per submodel instead of after
projecting all submodels into one shared array). Compared at a well-conditioned point (cond(K) ~1e11, where
rounding differences in the gradient are ~1e-8, hence rtol 1e-6); near-singular
K amplifies rounding differences in the gradient for any summation order.
Run with: python -m pytest tests/test_sdegp_local_kernels.py
"""
import warnings

import numpy as np
import pytest

warnings.filterwarnings("ignore")
from jetgp.sdegp.optimizer import Optimizer  # noqa: E402
from jetgp.sdegp.sdegp import sdegp  # noqa: E402
from sdegp_lists import as_list  # noqa: E402


@pytest.fixture(params=[(24, 4), (40, 6)], ids=["n24_m4", "n40_m6"])
def model(request):
    n, m = request.param
    rng = np.random.default_rng(n)
    X = rng.random((n, 3))
    y = np.sin(3 * X[:, 0]) + X[:, 1] ** 2 + X[:, 0] * X[:, 2]
    g = np.column_stack([3 * np.cos(3 * X[:, 0]) + X[:, 2], 2 * X[:, 1], X[:, 0]])
    return sdegp(X, as_list(y, g), n_order=1, m=m, kernel="SE", kernel_type="anisotropic")


def global_optimizer(model):
    """An Optimizer on the same model but forced onto the global n x n kernel path."""
    opt = Optimizer(model)
    opt._inner = None
    return opt


def well_conditioned_point(model):
    x0 = np.array([0.5 * (lo + hi) for lo, hi in model.bounds])
    x0[-1] = model.bounds[-1][1]
    return x0


def test_views_cover_every_submodel_with_local_points(model):
    assert model.submodel_views is not None
    assert len(model.submodel_views) == model.num_submodels
    for i, view in enumerate(model.submodel_views):
        n_pts = len(model.function_locations[i])
        assert view.function_locations == [list(range(n_pts))]
        assert view.differences_by_dim[0].shape == (n_pts, n_pts)
        assert view.submodel_weights[0] == model.submodel_weights[i]


def test_nll_identical_and_gradient_equal(model):
    x0 = well_conditioned_point(model)
    local, glob = model.optimizer, global_optimizer(model)
    assert local.nll_wrapper(x0) == glob.nll_wrapper(x0)
    nll_l, grad_l = local.nll_and_grad(x0)
    nll_g, grad_g = glob.nll_and_grad(x0)
    assert nll_l == nll_g
    np.testing.assert_allclose(grad_l, grad_g, rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose(local.nll_grad(x0), glob.nll_grad(x0), rtol=1e-6, atol=1e-10)


def test_submodel_failure_gives_the_penalty(model, monkeypatch):
    """If any submodel hits a failure guard, the sum must return the penalty, as the global path does."""
    x0 = well_conditioned_point(model)
    bad = model.optimizer._inner[1]

    def failing(*args, **kwargs):
        bad._failed = True
        return 1e6

    monkeypatch.setattr(bad, "nll_wrapper", failing)
    assert model.optimizer.nll_wrapper(x0) == 1e6
