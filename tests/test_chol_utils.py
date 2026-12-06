"""W = K^-1 - alpha alpha^T from the Cholesky factor (jetgp.chol_utils).

The optimizers used to form K^-1 with cho_solve((L, low), np.eye(N)) (about 2N^3 flops) before
subtracting alpha alpha^T. inv_minus_outer_from_cholesky uses LAPACK dpotri (about 2N^3/3 flops)
and symmetrises in one pass. These tests check it against the old formula directly, and check that
the NLL and its gradient are unchanged for a full model (DEGP) and a weighted-submodel model (SDEGP).

The model checks use the largest allowed noise. Both methods form K^-1 with errors that grow with
cond(K); the gradient sums large, cancelling terms of W, so near-singular K amplifies a 1e-15
difference in W into a visible gradient difference (about cond(K) * 1e-18 here: 2.7e-3 at
cond 2e15, 1e-7 at cond 1e11). At such points neither method's gradient is accurate, so they are not
a meaningful comparison. Run with: python -m pytest tests/test_chol_utils.py
"""
import warnings

import numpy as np
import pytest
from scipy.linalg import cho_factor, cho_solve

warnings.filterwarnings("ignore")
from jetgp.chol_utils import inv_minus_outer_from_cholesky  # noqa: E402


def reference(L, alpha, scale=1.0):
    """The formula the optimizers used before."""
    a = np.ravel(alpha)
    return scale * (cho_solve((L, True), np.eye(L.shape[0])) - np.outer(a, a))


def random_spd(N, seed):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((N, N))
    return A @ A.T / N + 1e-3 * np.eye(N), rng.standard_normal(N)


@pytest.mark.parametrize("N", [1, 7, 200])
@pytest.mark.parametrize("shape, scale", [("1d", 1.0), ("2d", -0.37)])
def test_matches_old_formula(N, shape, scale):
    K, y = random_spd(N, seed=N)
    L, low = cho_factor(K, lower=True)
    alpha = cho_solve((L, low), y)
    if shape == "2d":
        alpha = alpha.reshape(-1, 1)
    W = inv_minus_outer_from_cholesky(L, alpha, scale)
    ref = reference(L, alpha, scale)
    assert W.flags.c_contiguous
    assert np.array_equal(W, W.T)
    np.testing.assert_allclose(W, ref, rtol=0, atol=1e-11 * np.abs(ref).max())


def _swap_in_reference(monkeypatch, module):
    monkeypatch.setattr(module, "inv_minus_outer_from_cholesky", reference)


def test_degp_nll_and_grad_unchanged(monkeypatch):
    import jetgp.full_degp.optimizer as opt_mod
    from jetgp.full_degp.degp import degp

    rng = np.random.default_rng(0)
    X = rng.random((12, 2))
    y = np.sin(3 * X[:, 0]) + X[:, 1] ** 2
    g = np.column_stack([3 * np.cos(3 * X[:, 0]), 2 * X[:, 1]])
    model = degp(X, [y.reshape(-1, 1), g[:, :1], g[:, 1:]], n_order=1, n_bases=2,
                 der_indices=[[[[1, 1]], [[2, 1]]]], normalize=True, kernel="SE", kernel_type="anisotropic")
    x0 = np.array([0.5 * (lo + hi) for lo, hi in model.bounds])
    x0[-1] = model.bounds[-1][1]  # largest noise -> well-conditioned K (cond ~1e11)

    nll_new, grad_new = model.optimizer.nll_and_grad(x0)
    grad_only_new = model.optimizer.nll_grad(x0)
    _swap_in_reference(monkeypatch, opt_mod)
    nll_ref, grad_ref = model.optimizer.nll_and_grad(x0)

    assert nll_new == pytest.approx(nll_ref, rel=1e-12)
    np.testing.assert_allclose(grad_new, grad_ref, rtol=1e-6, atol=1e-12)
    np.testing.assert_allclose(grad_only_new, grad_ref, rtol=1e-6, atol=1e-12)


def test_sdegp_weighted_nll_and_grad_unchanged(monkeypatch):
    import jetgp.sdegp.optimizer as opt_mod
    from jetgp.sdegp.sdegp import sdegp
    from sdegp_lists import as_list

    rng = np.random.default_rng(1)
    X = rng.random((24, 2))
    y = np.sin(3 * X[:, 0]) + X[:, 1] ** 2
    g = np.column_stack([3 * np.cos(3 * X[:, 0]), 2 * X[:, 1]])
    model = sdegp(X, as_list(y, g), n_order=1, m=4, kernel="SE", kernel_type="anisotropic")
    x0 = np.array([0.5 * (lo + hi) for lo, hi in model.bounds])
    x0[-1] = model.bounds[-1][1]  # largest noise -> well-conditioned K

    nll_new, grad_new = model.optimizer.nll_and_grad(x0)
    _swap_in_reference(monkeypatch, opt_mod)
    nll_ref, grad_ref = model.optimizer.nll_and_grad(x0)

    assert nll_new == pytest.approx(nll_ref, rel=1e-12)
    np.testing.assert_allclose(grad_new, grad_ref, rtol=1e-6, atol=1e-12)
