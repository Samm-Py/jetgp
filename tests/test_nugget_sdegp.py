"""The relative nugget K + EPS diag(K) (jetgp.nugget) in SDEGP's training.

SDEGP trains on submodels (slices) and predicts through a full DEGP, DDEGP or GDDEGP over
every observation (and scores through the DEGP or GDDEGP). Its own optimizer builds the
submodel matrices of the 'degp' and 'ddegp' types; 'gddegp' trains through GDDEGP blocks. ``nugget.EPS`` is 0 for now, so these tests set
it for their duration (see ``test_nugget_degp.py``). With a nugget:

- both gradient paths (``nll_and_grad``, ``nll_grad``) must match finite differences, for
  every submodel type;
- every submodel matrix K_i must satisfy cond(D^-1/2 K_i D^-1/2) <= 1 + n_i / EPS at
  hyperparameters where it is numerically singular;
- adding observations must equal conditioning on them (through the full model's adapter),
  for SE, RQ and SineExp, anisotropic and isotropic (the other tests use the anisotropic SE;
  ``test_nugget_kernels.py`` has the gradient and the bound for every kernel);
- the 'ddegp' type must predict with the nugget too (through the full DDEGP).

n = 24 points, m = 4 slices, normalize=True.
"""
import warnings

import numpy as np
import pytest

import jetgp.sdegp.optimizer as sdegp_optimizer
from jetgp import nugget
from jetgp.active_learning import Observations, Posterior
from jetgp.full_ddegp.ddegp import ddegp
from jetgp.sdegp.sdegp import sdegp
from jetgp.threads import limit_blas_threads

warnings.filterwarnings("ignore")
from nugget_kernels import CHEAP, SMOOTHNESS, point  # noqa: E402

D, N, M = 2, 24, 4
P = np.array([0.2, 0.1, 0.0, -3.0])              # log10: two length parameters, sigma_f, sigma_n
P_SINGULAR = np.array([-1.5, -1.5, 2.0, -16.0])  # long lengths, large sigma_f, noise at its floor
DIRS = np.array([[1.0, 1.0], [1.0, -1.0]]).T / np.sqrt(2)          # 'ddegp' global directions


@pytest.fixture
def set_eps(monkeypatch):
    return lambda value: monkeypatch.setattr(nugget, "EPS", value)


def _points():
    return np.random.default_rng(0).uniform(0, 1, (N, D))


def _model(kind="degp", kernel="SE", smooth=None, kernel_type="anisotropic"):
    X = _points()
    f = (np.sin(3 * X[:, 0]) + np.cos(2 * X[:, 1]))[:, None]
    G = np.column_stack([3 * np.cos(3 * X[:, 0]), -2 * np.sin(2 * X[:, 1])])
    kw = dict(normalize=True, kernel=kernel, kernel_type=kernel_type,
              smoothness_parameter=smooth, partition_seed=3)
    if kind == "degp":
        return sdegp(X, [f, G[:, :1], G[:, 1:]], 1, M, **kw)
    if kind == "gddegp":
        rays = (G / np.linalg.norm(G, axis=1, keepdims=True)).T    # gradient directions
        return sdegp(X, [f, np.sum(G * rays.T, axis=1)[:, None]], 1, M, submodel_type="gddegp",
                     rays_list=[rays], der_indices=[[[[1, 1]]]],
                     derivative_locations=[list(range(N))], **kw)
    y = [f] + [G @ DIRS[:, [j]] for j in range(DIRS.shape[1])]
    return sdegp(X, y, 1, M, submodel_type="ddegp", rays=DIRS, **kw)


@pytest.mark.parametrize("kind, kernel, smooth, p", [
    ("degp", "SE", None, P),
    ("degp", "Matern", 2, np.array([0.1, 0.0, 0.1, -2.5])),
    ("gddegp", "SE", None, P),
    ("ddegp", "SE", None, P),
])
def test_gradient_matches_finite_differences(set_eps, kind, kernel, smooth, p):
    set_eps(1e-2)
    m = _model(kind, kernel, smooth)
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
    m0 = _model(kind, kernel, smooth)             # keep it: the optimizer holds a weak reference
    with limit_blas_threads():
        _, grad0 = m0.optimizer.nll_and_grad(p)
    assert np.abs(grad - grad0).max() > 1e-3 * scale     # the test can see a missing term


@pytest.mark.parametrize("eps", [1e-12, 1e-10, 1e-8])
@pytest.mark.parametrize("kind", ["degp", "ddegp"])
def test_every_submodel_stays_under_the_bound(set_eps, monkeypatch, eps, kind):
    recorded = []
    cho_factor = sdegp_optimizer.cho_factor

    def recording(K, *args, **kwargs):
        recorded.append(np.array(K, copy=True))
        return cho_factor(K, *args, **kwargs)

    monkeypatch.setattr(sdegp_optimizer, "cho_factor", recording)
    set_eps(eps)
    m = _model(kind)
    with limit_blas_threads():
        m.optimizer.nll_wrapper(P_SINGULAR)
    assert not m.optimizer._failed               # every submodel K factorized
    assert len(recorded) == m.num_submodels   # 4 ('degp'), 5 ('ddegp', two rays)
    worst = 0.0
    for K in recorded:
        d = np.sqrt(np.diag(K))
        cond = np.linalg.cond(K / np.outer(d, d))
        assert cond <= 1 + len(K) / eps
        worst = max(worst, cond * eps / len(K))
    assert worst > 1e-3                           # and the point really is near singular


@pytest.mark.parametrize("kernel, kernel_type", CHEAP)
@pytest.mark.parametrize("eps", [1e-8, 1e-4])
def test_add_equals_condition(set_eps, eps, kernel, kernel_type):
    X = _points()
    rng = np.random.default_rng(3)
    p = point(kernel, kernel_type, D, sigma_n=-6.0)
    kw = dict(kernel=kernel, smooth=SMOOTHNESS[kernel], kernel_type=kernel_type)
    xn = np.array([[0.5, 0.45], [0.95, 0.1]])
    obs = (Observations.value(xn) + Observations.gradient(xn[:1])
           + Observations.partial(X[:1], [[1, 2]]))
    probe = Observations.value(rng.uniform(0, 1, (6, D))) + Observations.gradient(X[:2])
    set_eps(eps)
    post = Posterior(_model("degp", **kw), p)
    added = post.add(obs, rng.normal(size=len(obs))).cov(probe)
    conditioned = post.condition(obs).cov(probe)
    scale = np.abs(conditioned).max()
    # measured 1e-10 (EPS 1e-8) and 1e-13 (1e-4): the error follows the conditioning; without
    # the nugget in a new observation's noise the two differ by more than 1e-3
    assert np.abs(added - conditioned).max() < 1e-7 * scale
    set_eps(0.0)
    plain = Posterior(_model("degp", **kw), p).condition(obs).cov(probe)
    assert np.abs(added - plain).max() > 0.01 * eps * np.abs(plain).max()


def test_ddegp_type_predicts_with_the_nugget(set_eps):
    X = _points()
    Xt = np.random.default_rng(2).uniform(0, 1, (7, D))
    G = np.column_stack([3 * np.cos(3 * X[:, 0]), -2 * np.sin(2 * X[:, 1])])
    y = [(np.sin(3 * X[:, 0]) + np.cos(2 * X[:, 1]))[:, None]] + [G @ DIRS[:, [j]] for j in (0, 1)]
    set_eps(1e-2)
    mean, var = _model("ddegp").predict(Xt, P, calc_cov=True)
    # the DDEGP over every observation (test_nugget_ddegp.py: it factors training's matrix)
    full = ddegp(X, y, 1, [[[[1, 1]], [[2, 1]]]], DIRS,
                 derivative_locations=[list(range(N))] * 2, normalize=True)
    mean_full, var_full = full.predict(Xt, P, calc_cov=True)
    np.testing.assert_allclose(mean, mean_full, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(var, var_full, rtol=1e-12, atol=1e-14)
    set_eps(0.0)
    mean_none, _ = _model("ddegp").predict(Xt, P, calc_cov=True)
    assert np.abs(np.ravel(mean) - np.ravel(mean_none)).max() > 1e-4     # measured 0.04
