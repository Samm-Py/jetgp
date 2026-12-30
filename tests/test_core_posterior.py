"""jetgp.core: predictions, against a high-precision reference, today's models, and what must hold between them. Needs the compiled part
(python -m jetgp.core.build); skipped without it."""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("jetgp.core._core", reason="jetgp.core is not built: python -m jetgp.core.build", exc_type=ImportError)
from jetgp.core import _core, posterior  # noqa: E402
from jetgp.core.covariance import Observations, covariance  # noqa: E402
from jetgp.core.likelihood import Likelihood  # noqa: E402
from jetgp.core.posterior import Posterior  # noqa: E402

DATA = Path(__file__).parent / "data"
CASES = json.loads((DATA / "core_likelihood_reference.json").read_text())
AT = {p["name"]: p for p in json.loads((DATA / "core_prediction_reference.json").read_text())}


def _observations(case):
    return Observations(case["X"], [(points, [np.array(v) for v in along]) for points, along in case["blocks"]])


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["name"].replace(" ", "-"))
def test_eight_digits(case):
    """The mean relative to the largest one, the variance relative to the prior variance: near the data it is a small difference of large numbers."""
    p, right = Posterior(_observations(case), case["y"], case["x0"], case["kernel"], case["smoothness"], case["sigma_data"], case["isotropic"]), AT[case["name"]]
    got = p.predict(_observations(right), variance=True)
    mean, variance, prior = (np.ravel(right[k]) for k in ("mean", "variance", "prior"))
    assert np.abs(got.mean - mean).max() < 1e-8 * np.abs(mean).max()
    assert (np.abs(got.variance - variance) < 1e-8 * prior).all()


@pytest.mark.parametrize("kernel", ["SE", "Matern"])
@pytest.mark.parametrize("name", ["degp", "ddegp", "gddegp"])
def test_matches_todays_models(name, kernel):
    """Second order, values and every trained derivative at new points."""
    from jetgp.full_ddegp.ddegp import ddegp
    from jetgp.full_degp.degp import degp
    from jetgp.full_gddegp.gddegp import gddegp
    rng = np.random.default_rng(5)
    n, m, d, w = 12, 7, 2, np.array([1.7, -0.9])
    X, Z = rng.uniform(-1, 1, (n, d)), rng.uniform(-1, 1, (m, d))
    spec = [[[[1, 1]], [[2, 1]]], [[[1, 2]], [[1, 1], [2, 1]], [[2, 2]]]]
    flat = [e for level in spec for e in level]
    fixed = np.eye(2) if name == "degp" else rng.standard_normal((2, 2))
    here = [np.tile(v, (n, 1)) for v in fixed] if name != "gddegp" else list(rng.standard_normal((2, n, 2)))
    there = [np.tile(v, (m, 1)) for v in fixed] if name != "gddegp" else list(rng.standard_normal((2, m, 2)))

    def blocks(along, k):
        return [(range(k), [])] + [(range(k), [along[t - 1] for t, times in e for _ in range(times)]) for e in flat]
    y = [[np.sin, np.cos, lambda u: -np.sin(u)][len(v)](X @ w) * np.prod([a @ w for a in v] or [np.ones(n)], axis=0) for _, v in blocks(here, n)]
    common = dict(derivative_locations=[list(range(n))] * len(flat), normalize=False, kernel=kernel, kernel_type="anisotropic", **(dict(smoothness_parameter=2) if kernel == "Matern" else {}))
    x, Y, more = np.array([0.1, 0.2, 0.1, -2.0]), [v.reshape(-1, 1) for v in y], {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if name == "degp":
            model = degp(X, Y, 2, d, spec, **common)
        elif name == "ddegp":
            model = ddegp(X, Y, 2, spec, fixed.T, **common)
        else:
            model, more = gddegp(X, Y, 2, [r.T for r in here], spec, **common), dict(rays_predict=[r.T for r in there])
        mean, variance = model.predict(Z, x, calc_cov=True, return_deriv=True, **more)
    at = Observations(Z, blocks(there, m))
    got = Posterior(Observations(X, blocks(here, n)), np.concatenate(y), x, kernel, 2 if kernel == "Matern" else None).predict(at, variance=True)
    prior = np.diag(covariance(at, theta=10 ** x[:2], signal_variance=10 ** (2 * x[2]), kernel=kernel, smoothness=2))
    np.testing.assert_allclose(got.mean, np.ravel(mean), atol=1e-8 * np.abs(mean).max())
    assert (np.abs(got.variance - np.ravel(variance)) < 1e-8 * prior).all()


@pytest.fixture
def fitted():
    """Values and some slopes of a smooth function in three inputs, and what to ask at new points: orders 0 to 3, of which the data has only 0 and 1."""
    rng = np.random.default_rng(6)
    X, Z, e, w = rng.uniform(-1, 1, (14, 3)), rng.uniform(-1, 1, (9, 3)), np.eye(3), np.array([1.1, -0.7, 0.4])
    data = Observations(X, [(range(14), []), (range(0, 14, 2), [w])])
    y = np.r_[np.sin(X @ w), (np.cos(X @ w) * (w @ w))[::2]]
    r = rng.standard_normal((9, 3))
    ask = Observations(Z, [(range(9), []), (range(9), [e[0]]), ([8, 1, 4], [e[1], w]), (range(9), [r]), ([0, 3], [w, w, e[2]])])
    return data, y, np.array([-0.1, 0.0, 0.1, 0.0, -2.0]), Z, ask


@pytest.mark.parametrize("kernel,smoothness", [("SE", None), ("Matern", 4)])
def test_variance_and_covariance_agree(fitted, kernel, smoothness):
    data, y, x, _, ask = fitted
    p = Posterior(data, y, x, kernel, smoothness)
    plain, var, full = p.predict(ask), p.predict(ask, variance=True), p.predict(ask, covariance=True)
    prior = covariance(ask, theta=10 ** x[:3], kernel=kernel, smoothness=smoothness or 3)
    sd = np.sqrt(np.diag(prior))
    assert plain.variance is None and plain.covariance is None and var.covariance is None
    np.testing.assert_allclose(plain.mean, full.mean, rtol=1e-13)
    np.testing.assert_allclose(var.variance / sd ** 2, full.variance / sd ** 2, atol=1e-12)
    np.testing.assert_array_equal(np.diag(full.covariance), full.variance)
    assert (full.covariance == full.covariance.T).all()
    C = covariance(ask, data, theta=10 ** x[:3], kernel=kernel, smoothness=smoothness or 3)      # by the textbook formula
    A = covariance(data, theta=10 ** x[:3], kernel=kernel, smoothness=smoothness or 3)
    A[np.diag_indices_from(A)] += 1e-12 * np.diag(A) + 1e-4 * data.noise_scale
    np.testing.assert_allclose(full.covariance / np.outer(sd, sd), (prior - C @ np.linalg.solve(A, C.T)) / np.outer(sd, sd), atol=1e-9)
    np.testing.assert_allclose(plain.mean, C @ np.linalg.solve(A, y), atol=1e-9 * np.abs(plain.mean).max())


def test_derivatives_are_the_slopes_of_the_mean(fitted):
    data, y, x, Z, _ = fitted
    p, v, h = Posterior(data, y, x), np.array([0.3, -0.5, 0.8]), 1e-3
    along = [p.predict(Observations(Z, [(range(9), [v] * k)])).mean for k in range(4)]
    for k in range(3):
        slope = sum(w * p.predict(Observations(Z + t * h * v, [(range(9), [v] * k)])).mean for t, w in [(-2, 1), (-1, -8), (1, 8), (2, -1)]) / (12 * h)
        np.testing.assert_allclose(along[k + 1], slope, atol=1e-7 * np.abs(slope).max())


def test_blocks_change_nothing(fitted, monkeypatch):
    data, y, x, _, ask = fitted
    p = Posterior(data, y, x, "Matern", 3)
    whole = p.predict(ask, variance=True)
    for rows in (1, 4, 7):
        monkeypatch.setattr(posterior, "PREDICT_MEMORY_BYTES", 8 * len(data) * rows)
        parts = p.predict(ask, variance=True)
        np.testing.assert_allclose(parts.mean, whole.mean, rtol=1e-12)
        np.testing.assert_allclose(parts.variance, whole.variance, atol=1e-12)
    rng = np.random.default_rng(7)                       # more than one block of 1,024 observations
    many = Observations(rng.uniform(-1, 1, (900, 3)), [(range(900), []), (range(900), [rng.standard_normal((900, 3))])])
    few = Observations(many.X[850:], [(range(50), [])])
    monkeypatch.undo()
    np.testing.assert_allclose(p.predict(many, variance=True).variance[850:900], p.predict(few, variance=True).variance, atol=1e-12)


def test_goes_through_the_data(fitted):
    data, y, x, _, _ = fitted
    x = np.r_[x[:-1], -6.0]
    got = Posterior(data, y, x).predict(data, variance=True)
    np.testing.assert_allclose(got.mean, y, atol=1e-5)
    assert np.abs(got.variance).max() < 1e-9


def test_a_likelihood_does_not_disturb_it(fitted):
    data, y, x, _, ask = fitted
    like, p = Likelihood(data, y), Posterior(data, y, x)
    before = p.predict(ask, variance=True)
    like.evaluate(x + 0.4)
    Posterior(data, 2 * y, x + 0.2).predict(ask)
    after = p.predict(ask, variance=True)
    np.testing.assert_array_equal(before.mean, after.mean)
    np.testing.assert_array_equal(before.variance, after.variance)


def test_nothing_to_predict_and_refusals(fitted):
    data, y, x, Z, ask = fitted
    p = Posterior(data, y, x)
    assert p.predict(Observations(Z, []), variance=True).mean.shape == (0,)
    with pytest.raises(ValueError, match="inputs differ"):
        p.predict(Observations(Z[:, :2]))
    with pytest.raises(ValueError, match="no derivatives of order 3"):
        Posterior(data, y, x, "Matern", 2).predict(ask)
    with pytest.raises(np.linalg.LinAlgError):
        Posterior(data, y, np.full(5, 400.0))


@pytest.mark.skipif(sys.platform != "linux", reason="prctl")
def test_kept_until_the_end_of_a_process(tmp_path):
    from jetgp.kernel_funcs.kernel_funcs import _spawn       # subprocess fails once another test has loaded pyoti
    code = """
import ctypes; ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)       # a crash leaves no dump behind
import numpy as np
from jetgp.core.covariance import Observations
from jetgp.core.posterior import Posterior, _core
assert _core.backend() == BACKEND                           # the build under test, not another one
o = Observations(np.linspace(-1, 1, 5)[:, None]); p = Posterior(o, np.ones(5), [0.0, 0.0, -1.0]); p.predict(o, covariance=True)
"""
    _spawn([sys.executable, "-c", f"BACKEND = {_core.backend()!r}\n" + code], str(tmp_path / "output.txt"))
