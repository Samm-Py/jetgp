"""Prior variances at one test point (predict_in_blocks' constant_prior).

Every JetGP kernel sees only differences of inputs, so the prior variance of each predicted
output is the same at every test point, unless GDDEGP's per-point rays differ between points.
predict then computes the prior variances at one point instead of the diagonal of the test
covariance in sub-blocks. Checked here, for every model with block prediction: the one-point
path is taken, and its variances equal the sub-block path's (forced by patching); per-point
rays that differ keep the sub-block path. Models are the well-conditioned ones of
test_predict_blocks_models and test_wdegp_predict (signal std 1, noise std 0.1).
"""
import warnings

import numpy as np
import pytest

import jetgp.utils as utils
from jetgp.wdegp.wdegp import wdegp

import test_degp_predict_blocks as tdb
import test_predict_blocks_models as tbm
import test_wdegp_predict as twp

warnings.filterwarnings("ignore")


def _same_rays(R):
    """The first test point's ray, repeated at every test point."""
    return np.repeat(R[:, :1], R.shape[1], axis=1)


def _wdegp_gddegp():
    d, n = 2, 12
    X = np.random.default_rng(11).uniform(-1, 1, (n, d))
    G = tbm._grad(X)
    y = tbm._f(X).reshape(-1, 1)
    r1 = G.T / np.linalg.norm(G, axis=1)
    r2 = np.array([-r1[1], r1[0]])
    groups = [list(range(0, 6)), list(range(6, 12))]
    m = wdegp(X, [[y, np.sum(G[g].T * r1[:, g], 0).reshape(-1, 1),
                   np.sum(G[g].T * r2[:, g], 0).reshape(-1, 1)] for g in groups],
              n_order=1, n_bases=2, der_indices=[[[[[1, 1]], [[2, 1]]]]] * 2,
              derivative_locations=[[g, g] for g in groups], submodel_type='gddegp',
              rays_list=[[r1[:, g], r2[:, g]] for g in groups], kernel='SE',
              kernel_type='anisotropic')
    X_test = np.random.default_rng(12).uniform(-1, 1, (15, d))
    R = np.random.default_rng(13).standard_normal((d, 15))
    R /= np.linalg.norm(R, axis=0)
    return m, twp._params(m), X_test, R


def _case(name, return_deriv, same_rays=True):
    """Model, hyperparameters, test points and predict keywords."""
    kw = dict(calc_cov=True, return_deriv=return_deriv)
    if name == "degp":
        m, p, X = tdb._model(d=3, n=14)
        return m, p, X, kw
    if name == "wdegp":
        m, p, X = twp._setup()
        return m, p, X, kw
    if name == "wdegp_gddegp":
        m, p, X, R = _wdegp_gddegp()
        if return_deriv:
            R2 = np.array([-R[1], R[0]])
            rays = [_same_rays(R), _same_rays(R2)] if same_rays else [R, R2]
            kw.update(rays_predict=rays, derivs_to_predict=[[[1, 1]], [[2, 1]]])
        return m, p, X, kw
    m, p, X, extra = tbm.BUILDERS[name]()
    if return_deriv and "rays" in extra:
        kw["rays_predict"] = [_same_rays(extra["rays"]) if same_rays else extra["rays"]]
    return m, p, X, kw


def _record_paths(monkeypatch, force_sub_blocks=False):
    """Record each predict_in_blocks call's constant_prior; optionally force False."""
    paths = []
    original = utils.predict_in_blocks

    def wrapper(*args, **kwargs):
        paths.append(kwargs.get("constant_prior", False))
        if force_sub_blocks:
            kwargs["constant_prior"] = False
        return original(*args, **kwargs)

    monkeypatch.setattr(utils, "predict_in_blocks", wrapper)
    if force_sub_blocks:  # WDEGP's own loop asks this helper
        monkeypatch.setattr(utils, "rays_same_at_every_point", lambda rays: False)
    return paths


MODELS = ["degp", "degp_sparse", "ddegp", "ddegp_sparse", "gddegp", "gddegp_sparse",
          "wdegp", "wdegp_gddegp"]


def test_rays_same_at_every_point():
    R = np.random.default_rng(0).standard_normal((3, 5))
    assert utils.rays_same_at_every_point(None)
    assert utils.rays_same_at_every_point([_same_rays(R)])
    assert utils.rays_same_at_every_point([R[:, :1]])  # one test point
    assert not utils.rays_same_at_every_point([R])
    assert not utils.rays_same_at_every_point([_same_rays(R), R])


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("return_deriv", [False, True])
def test_one_point_matches_sub_blocks(name, return_deriv, monkeypatch):
    m, p, X, kw = _case(name, return_deriv)
    paths = _record_paths(monkeypatch)
    mean, var = m.predict(X, p, **kw)[:2]
    if not name.startswith("wdegp"):
        assert paths == [True]
    monkeypatch.undo()
    _record_paths(monkeypatch, force_sub_blocks=True)
    mean_s, var_s = m.predict(X, p, **kw)[:2]
    assert np.array_equal(mean, mean_s)
    np.testing.assert_allclose(var, var_s, rtol=1e-12, atol=1e-15 * np.max(np.abs(var_s)))


@pytest.mark.parametrize("name", ["gddegp", "gddegp_sparse"])
def test_per_point_rays_keep_sub_blocks(name, monkeypatch):
    m, p, X, kw = _case(name, True, same_rays=False)
    paths = _record_paths(monkeypatch)
    m.predict(X, p, **kw)
    assert paths == [False]


def test_wdegp_per_point_rays_keep_sub_blocks(monkeypatch):
    m, p, X, kw = _case("wdegp_gddegp", True, same_rays=False)
    asked = []
    original = utils.rays_same_at_every_point
    monkeypatch.setattr(utils, "rays_same_at_every_point",
                        lambda rays: asked.append(original(rays)) or asked[-1])
    m.predict(X, p, **kw)
    assert asked == [False]
