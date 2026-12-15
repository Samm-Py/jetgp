"""The relative nugget K + EPS diag(K) (jetgp.nugget) in WDEGP.

WDEGP trains on submodels, each holding every value and the derivatives at its own points, and
predicts with their weighted sum (mode='full' predicts through a DEGP, DDEGP or GDDEGP instead,
which have their own tests). ``nugget.EPS`` is 0 for now, so these tests set it for their
duration (see ``test_nugget_degp.py``). With a nugget:

- both gradient paths (``nll_and_grad``, ``nll_grad``) must match finite differences, for
  every submodel type;
- every submodel matrix K_i must satisfy cond(D^-1/2 K_i D^-1/2) <= 1 + n_i / EPS at
  hyperparameters where it is numerically singular;
- the weighted prediction must factor the same submodel matrices as training;
- the interpolation weights must come from K + EPS diag(K) too (K: the training values' kernel
  matrix, without noise), for every submodel type's copy of ``determine_weights``.

n = 12 points in three submodels of four points, normalize=True.
"""
import warnings

import numpy as np
import pytest

import jetgp.utils as utils
import jetgp.wdegp.optimizer as wdegp_optimizer
import jetgp.wdegp.wdegp as wdegp_module
from jetgp import nugget
from jetgp.threads import limit_blas_threads
from jetgp.wdegp.wdegp import wdegp

warnings.filterwarnings("ignore")

D, N = 2, 12
GROUPS = [list(range(k, N, 3)) for k in range(3)]
P = np.array([0.2, 0.1, 0.0, -3.0])              # log10: two length parameters, sigma_f, sigma_n
P_NOISY = np.array([0.2, 0.1, 0.0, -1.0])        # noise as large as the nugget at EPS = 1e-2
P_SINGULAR = np.array([-1.5, -1.5, 2.0, -16.0])  # long lengths, large sigma_f, noise at its floor
RAYS = np.array([[1.0, 2.0], [0.3, -1.0]]).T     # 'ddegp': (D, 2), not unit, not orthogonal


@pytest.fixture
def set_eps(monkeypatch):
    return lambda value: monkeypatch.setattr(nugget, "EPS", value)


def _model(kind="degp", kernel="SE", smooth=None, order=1, kernel_type="anisotropic"):
    X = np.random.default_rng(0).uniform(0, 1, (N, D))
    f = (np.sin(3 * X[:, 0]) + np.cos(2 * X[:, 1]))[:, None]
    G = np.column_stack([3 * np.cos(3 * X[:, 0]), -2 * np.sin(2 * X[:, 1])])
    H = np.zeros((N, D, D))
    H[:, 0, 0], H[:, 1, 1] = -9 * np.sin(3 * X[:, 0]), -4 * np.cos(2 * X[:, 1])
    kw = dict(normalize=True, kernel=kernel, kernel_type=kernel_type,
              smoothness_parameter=smooth)
    if kind == "gddegp":                         # the gradient direction and the one across it
        r1 = G.T / np.linalg.norm(G, axis=1)
        r2 = np.array([-r1[1], r1[0]])
        y = [[f, np.sum(G[g] * r1[:, g].T, axis=1)[:, None],
              np.sum(G[g] * r2[:, g].T, axis=1)[:, None]] for g in GROUPS]
        return wdegp(X, y, 1, 2, [[[[[1, 1]], [[2, 1]]]]] * len(GROUPS),
                     derivative_locations=[[g, g] for g in GROUPS], submodel_type="gddegp",
                     rays_list=[[r1[:, g], r2[:, g]] for g in GROUPS], **kw)
    dirs, extra = (RAYS, dict(submodel_type="ddegp", rays=RAYS)) if kind == "ddegp" else (np.eye(D), {})
    der = utils.gen_OTI_indices(D, order)
    y = []
    for g in GROUPS:
        cols = [f]
        for spec in (s for group in der for s in group):
            v = [dirs[:, b - 1] for b, a in spec for _ in range(a)]
            col = G @ v[0] if len(v) == 1 else np.einsum("nij,i,j->n", H, v[0], v[1])
            cols.append(col[g][:, None])
        y.append(cols)
    n_der = len(y[0]) - 1
    return wdegp(X, y, order, D, [der] * len(GROUPS),
                 derivative_locations=[[g] * n_der for g in GROUPS], **extra, **kw)


def _record(monkeypatch, module):
    """Record (copies of) the matrices that `module` hands to cho_factor."""
    recorded = []
    cho_factor = module.cho_factor

    def recording(K, *args, **kwargs):
        recorded.append(np.array(K, copy=True))
        return cho_factor(K, *args, **kwargs)

    monkeypatch.setattr(module, "cho_factor", recording)
    return recorded


@pytest.mark.parametrize("kind, kernel, smooth, order, p", [
    ("degp", "SE", None, 1, P),
    ("degp", "Matern", 2, 1, np.array([0.1, 0.0, 0.1, -2.5])),
    ("degp", "SE", None, 2, P),
    ("ddegp", "SE", None, 1, P),
    ("gddegp", "SE", None, 1, P),
    ("degp", "SE", None, 1, P_NOISY),            # these three: the order of the nugget and the
    ("ddegp", "SE", None, 1, P_NOISY),           # noise, in K and in the gradient's weights,
    ("gddegp", "SE", None, 1, P_NOISY),          # matters
])
def test_gradient_matches_finite_differences(set_eps, kind, kernel, smooth, order, p):
    set_eps(1e-2)
    m = _model(kind, kernel, smooth, order)
    with limit_blas_threads():
        _, grad = m.optimizer.nll_and_grad(p)
        grad_only = m.optimizer.nll_grad(p)
        fd = np.zeros_like(p)
        for j in range(len(p)):
            e = np.zeros_like(p)
            e[j] = 1e-5
            fd[j] = (m.optimizer.nll_wrapper(p + e) - m.optimizer.nll_wrapper(p - e)) / 2e-5
    scale = np.abs(fd).max()
    assert np.abs(grad - fd).max() < 1e-7 * scale
    assert np.abs(grad_only - fd).max() < 1e-7 * scale
    set_eps(0.0)
    m0 = _model(kind, kernel, smooth, order)      # keep it: the optimizer holds a weak reference
    with limit_blas_threads():
        _, grad0 = m0.optimizer.nll_and_grad(p)
    assert np.abs(grad - grad0).max() > 1e-3 * scale     # the test can see a missing term


@pytest.mark.parametrize("eps", [1e-12, 1e-10, 1e-8])
@pytest.mark.parametrize("kind", ["degp", "ddegp", "gddegp"])
def test_every_submodel_stays_under_the_bound(set_eps, monkeypatch, eps, kind):
    recorded = _record(monkeypatch, wdegp_optimizer)
    set_eps(eps)
    m = _model(kind)
    with limit_blas_threads():
        m.optimizer.nll_wrapper(P_SINGULAR)       # the NLL itself can pass 1e6 here
    assert len(recorded) == m.num_submodels
    worst = 0.0
    for K in recorded:
        np.linalg.cholesky(K)                     # raises if a submodel's K does not factorize
        d = np.sqrt(np.diag(K))
        cond = np.linalg.cond(K / np.outer(d, d))
        assert cond <= 1 + len(K) / eps
        worst = max(worst, cond * eps / len(K))
    assert worst > 1e-3                           # and the point really is near singular


@pytest.mark.parametrize("kind", ["degp", "ddegp", "gddegp"])
def test_predict_factors_the_same_matrices_as_training(set_eps, monkeypatch, kind):
    trained = _record(monkeypatch, wdegp_optimizer)
    predicted = _record(monkeypatch, wdegp_module)
    Xt = np.random.default_rng(2).uniform(0, 1, (7, D))
    set_eps(1e-2)
    m = _model(kind)
    with limit_blas_threads():
        m.optimizer.nll_wrapper(P_NOISY)
    mean, _ = m.predict(Xt, P_NOISY, calc_cov=True)
    assert len(trained) == len(predicted) == m.num_submodels
    for K_train, K_predict in zip(trained, predicted):
        np.testing.assert_allclose(K_predict, K_train, rtol=1e-12, atol=1e-14)
    set_eps(0.0)
    mean_none, _ = _model(kind).predict(Xt, P_NOISY, calc_cov=True)
    assert np.abs(np.ravel(mean) - np.ravel(mean_none)).max() > 1e-4


@pytest.mark.parametrize("kind", ["degp", "ddegp", "gddegp"])
def test_weights_solve_the_matrix_with_the_nugget(set_eps, kind):
    eps = 1e-2
    m = _model(kind)
    xn = m.x_train_normalized
    Xt = np.random.default_rng(2).uniform(-1.5, 1.5, (7, D))       # normalized units
    args = (m.differences_by_dim, m._compute_weight_differences(Xt, xn), P[:-1], m.kernel_func,
            P[-1])
    set_eps(eps)
    W = m._get_utils_module().determine_weights(*args)
    # ordinary kriging on the values: [[K + EPS diag(K), 1], [1^T, 0]] [w; mu] = [k(x); 1]
    K = np.array(m.kernel_func(args[0], P[:-1]).real, copy=True)
    k_test = np.array(m.kernel_func(args[1], P[:-1]).real)
    M = np.ones((N + 1, N + 1))
    M[:N, :N] = K + eps * np.diag(np.diag(K))
    M[N, N] = 0.0
    expected = np.linalg.solve(M, np.vstack([k_test.T, np.ones(len(Xt))]))[:N].T
    np.testing.assert_allclose(W, expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(W.sum(axis=1), 1.0, rtol=1e-12)
    set_eps(0.0)
    W_none = m._get_utils_module().determine_weights(*args)
    assert np.abs(W - W_none).max() > 1e-4                         # the nugget is visible
