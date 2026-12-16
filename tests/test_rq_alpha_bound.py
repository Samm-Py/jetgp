"""Anisotropic RQ: alpha's box ends at 10^3.

RQ is sigma_f^2 (1 + s / (2 alpha))^(-alpha), computed as pow(1 + s / (2 alpha), -alpha). The
sum rounds its small term to the spacing of doubles at 1, and the power multiplies that
relative error by alpha: K carries a relative error of about alpha x 1.1e-16. The relative
nugget (``jetgp.nugget``) keeps K factorizable only if K is computed more accurately than
the nugget, 1e-12 of the diagonal. At alpha = 1e5, where the box used to end, the error is
1.1e-11, and training with the nugget still met matrices that do not factorize; at 1e3 it
is about 1e-13.

The isotropic kernel reads its entry with exp instead of 10^x, so its (-1, 5) already means
alpha <= 148; the second test holds it to the same accuracy.
"""
import warnings

import numpy as np
import pytest

warnings.filterwarnings("ignore")
import test_nugget_ddegp as ddegp_tests  # noqa: E402
import test_nugget_degp as degp_tests  # noqa: E402
import test_nugget_gddegp as gddegp_tests  # noqa: E402
import test_nugget_sdegp as sdegp_tests  # noqa: E402
import test_nugget_wdegp as wdegp_tests  # noqa: E402
from nugget_kernels import TYPES  # noqa: E402

NUGGET = 1e-12                                # the relative nugget (decided 2026-12-11)
# One kernel factory serves every model: anisotropic RQ, by model
MODELS = {
    "degp": lambda: degp_tests._model("RQ", None, 1, "anisotropic"),
    "ddegp": lambda: ddegp_tests._model("RQ", None, 1, "anisotropic"),
    "gddegp": lambda: gddegp_tests._model("RQ", None, 1, "anisotropic"),
    "sdegp": lambda: sdegp_tests._model("degp", "RQ", None, "anisotropic"),
    "wdegp": lambda: wdegp_tests._model("degp", "RQ", None, 1, "anisotropic"),
}
# How each kernel type reads alpha from its (log) hyperparameter
READ_ALPHA = {"anisotropic": lambda entry: 10.0 ** entry, "isotropic": np.exp}


@pytest.mark.parametrize("name", MODELS)
def test_anisotropic_alpha_box_ends_at_1e3(name):
    """The hyperparameters are the lengths, then alpha, sigma_f and sigma_n."""
    assert tuple(MODELS[name]().bounds[-3]) == (-1, 3)


@pytest.mark.parametrize("kernel_type", TYPES)
def test_value_block_is_more_accurate_than_the_nugget_at_the_end_of_alphas_box(kernel_type):
    """Against exp(-alpha log1p(s / (2 alpha))), which does not round s away."""
    model = degp_tests._model("RQ", None, 1, kernel_type)
    differences = [np.array(d.real, dtype=float) for d in model.differences_by_dim]
    n_lengths = len(model.bounds) - 3
    entry = model.bounds[n_lengths][1]                      # alpha at the end of its box
    alpha = READ_ALPHA[kernel_type](entry)
    for lengths in ([0.2, 0.1], [-0.5, -0.3], [0.8, 0.6]):  # s up to 34, 2.6 and 470
        lengths = lengths[:n_lengths]
        s = sum((10.0 ** lengths[i % n_lengths] * diff) ** 2
                for i, diff in enumerate(differences))
        accurate = np.exp(-alpha * np.log1p(s / (2 * alpha)))
        K = np.array(model.kernel_func(model.differences_by_dim,
                                       np.array(lengths + [entry, 0.0])).real, dtype=float)
        assert np.abs(K / accurate - 1).max() < NUGGET, (alpha, lengths)
