"""The Matern builders (jetgp.utils) are cached per (nu, oti module).

Building one takes about 0.7 s of symbolic work, and every kernel function used to build its
own: a Matern model paid once at construction and once at its first gradient, an SDEGP once
per slice. The functions keep no state, so sharing them changes no number.
"""
import warnings

import numpy as np
import pytest

import jetgp.utils as utils
from jetgp.full_degp.degp import degp
from jetgp.kernel_funcs.kernel_funcs import get_oti_module
from jetgp.sdegp.sdegp import sdegp
from jetgp.threads import limit_blas_threads

warnings.filterwarnings("ignore")

BUILDERS = [utils.matern_kernel_builder, utils.matern_kernel_grad_builder]
P = np.array([0.1, 0.0, 0.1, -2.5])              # log10: two length parameters, sigma_f, sigma_n


def _data(n=12):
    X = np.random.default_rng(0).uniform(0, 1, (n, 2))
    return X, [(np.sin(3 * X[:, 0]) + np.cos(2 * X[:, 1]))[:, None],
               (3 * np.cos(3 * X[:, 0]))[:, None], (-2 * np.sin(2 * X[:, 1]))[:, None]]


def _misses():
    return [builder.cache_info().misses for builder in BUILDERS]


@pytest.mark.parametrize("builder", BUILDERS)
def test_one_function_per_smoothness_and_module(builder):
    oti = get_oti_module(2, 2)
    f = builder(2.5, oti_module=oti)
    assert builder(2.5, oti_module=oti) is f
    assert builder(1.5, oti_module=oti) is not f              # the key includes nu
    assert builder(2.5) is not f                              # and the module (None: numpy)


def test_the_functions_are_the_closed_forms():
    """k(r) and dk/dr of scaled distance r, for nu = 3/2 and 5/2: each key gets its own."""
    r = np.array([0.0, 0.3, 1.2, 4.0])
    s3, s5 = np.sqrt(3.0), np.sqrt(5.0)
    np.testing.assert_allclose(utils.matern_kernel_builder(1.5)(r), (1 + s3 * r) * np.exp(-s3 * r),
                               rtol=1e-13)
    np.testing.assert_allclose(utils.matern_kernel_builder(2.5)(r),
                               (1 + s5 * r + 5 * r ** 2 / 3) * np.exp(-s5 * r), rtol=1e-13)
    np.testing.assert_allclose(utils.matern_kernel_grad_builder(1.5)(r), -3 * r * np.exp(-s3 * r),
                               rtol=1e-13, atol=1e-300)
    np.testing.assert_allclose(utils.matern_kernel_grad_builder(2.5)(r),
                               -5 * r / 3 * (1 + s5 * r) * np.exp(-s5 * r), rtol=1e-13, atol=1e-300)


def test_a_second_model_builds_nothing():
    X, y = _data()

    def trained():
        m = degp(X, y, 1, 2, [[[[1, 1]], [[2, 1]]]], derivative_locations=[list(range(len(X)))] * 2,
                 normalize=True, kernel="Matern", kernel_type="anisotropic", smoothness_parameter=2)
        with limit_blas_threads():
            return m, m.optimizer.nll_and_grad(P)

    m1, (nll1, grad1) = trained()
    misses = _misses()
    m2, (nll2, grad2) = trained()
    assert _misses() == misses                                # no symbolic work for the second
    assert m2.kernel_factory.matern_kernel_prebuild is m1.kernel_factory.matern_kernel_prebuild
    assert nll2 == nll1 and np.array_equal(grad2, grad1)


def test_sdegp_builds_once_for_all_its_slices():
    X, y = _data(24)
    misses = _misses()
    m = sdegp(X, y, 1, 4, normalize=True, kernel="Matern", kernel_type="anisotropic",
              smoothness_parameter=3, partition_seed=3)
    with limit_blas_threads():
        m.optimizer.nll_and_grad(P)
    # at most one of each (none if an earlier test already built nu = 3.5 for this module)
    assert all(after - before <= 1 for before, after in zip(misses, _misses()))
