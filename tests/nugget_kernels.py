"""Kernels and hyperparameter points shared by the nugget tests (``test_nugget_*.py``).

Hyperparameters are log10 values in the models' order: the length parameters (one per input,
or a single one for an isotropic kernel), then the kernel's own (RQ: alpha; SineExp: one
period per length parameter), sigma_f and sigma_n.
"""
import numpy as np

SMOOTHNESS = {"SE": None, "RQ": None, "SineExp": None, "Matern": 2}      # Matern 5/2
TYPES = ("anisotropic", "isotropic")
# (kernel, kernel type): every kernel but Matern, whose construction costs ~0.7 s per kernel
# function (sympy), so the tests give it fewer cases
CHEAP = [(kernel, kernel_type) for kernel in ("SE", "RQ", "SineExp") for kernel_type in TYPES]


def point(kernel, kernel_type, d, sigma_n=-3.0):
    """A well-conditioned point for d inputs (SE, anisotropic, d = 2: the model files' P)."""
    n = d if kernel_type == "anisotropic" else 1
    core = {"SE": [0.2, 0.1, 0.15][:n],
            "RQ": [0.2, 0.1, 0.15][:n] + [0.3],
            "SineExp": [-0.3, -0.2, -0.25][:n] + [0.6, 0.5, 0.55][:n],
            "Matern": [0.1, 0.0, 0.05][:n]}[kernel]
    return np.array(core + [0.0, sigma_n])


def singular_point(kernel, kernel_type, d):
    """
    A point where K is numerically singular: long lengths, large sigma_f, the noise at its
    floor. Matern 5/2 gets as close to singular as the others only at longer lengths (beyond
    the anisotropic bound, -2), SineExp only with long periods too.
    """
    n = d if kernel_type == "anisotropic" else 1
    core = {"SE": [-1.5] * n,
            "RQ": [-1.5] * n + [0.3],
            "SineExp": [-1.5] * n + [1.5] * n,
            "Matern": [-2.5] * n}[kernel]
    return np.array(core + [2.0, -16.0])
