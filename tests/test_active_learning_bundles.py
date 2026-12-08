"""jetgp.active_learning bundle constructors: Observations.jet and Observations.main_terms (AL PR 3a).

A jet holds every mixed directional derivative up to an order along m directions per point (what
a multi-direction AD evaluation returns, without the value); main terms hold the pure partials
along each listed input, no cross terms. Checked exactly on exponentials, where every partial is
known: f = exp(w . x) has d^alpha f = w^alpha f, so D_v1^a1 ... D_vm^am f = prod_i (v_i . w)^ai f.
"""
import math
import warnings
from itertools import combinations_with_replacement

import numpy as np
import pytest

from jetgp.active_learning import Observations, Posterior
from jetgp.full_degp.degp import degp

warnings.filterwarnings("ignore")


def _apply_to_exponential(functional, w):
    """sum_alpha c_alpha w^alpha: the functional applied to exp(w . x), divided by f."""
    return sum(c * np.prod(w ** np.asarray(alpha)) for alpha, c in functional.items())


@pytest.mark.parametrize("m, d, order", [(1, 3, 4), (2, 2, 3), (3, 4, 3)])
def test_jet_is_exact_on_exponentials(m, d, order):
    rng = np.random.default_rng(m + d + order)
    n = 3
    X = rng.uniform(0, 1, (n, d))
    V = rng.normal(size=(n, m, d))
    jet = Observations.jet(X, V, order)
    powers = [tuple(dims.count(i) for i in range(m)) for k in range(1, order + 1)
              for dims in combinations_with_replacement(range(m), k)]
    assert len(jet) == n * (math.comb(m + order, order) - 1) == n * len(powers)
    w = rng.normal(size=d)
    for r, functional in enumerate(jet.functionals):
        p, a = divmod(r, len(powers))
        expected = np.prod([(V[p, i] @ w) ** ai for i, ai in enumerate(powers[a])])
        scale = np.prod([(np.linalg.norm(V[p, i]) * np.linalg.norm(w)) ** ai
                         for i, ai in enumerate(powers[a])])     # size of the summed terms
        np.testing.assert_allclose(_apply_to_exponential(functional, w), expected, rtol=0,
                                   atol=1e-13 * scale)
        np.testing.assert_array_equal(jet.points[r], X[p])


def test_jet_special_cases():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (2, 3))
    v = rng.normal(size=(2, 3))
    one = Observations.jet(X, v[:, None, :], 3)                  # one direction: directional
    for k in (1, 2, 3):
        directional = Observations.directional(X, v, order=k)
        for p in range(2):
            got, want = one.functionals[3 * p + k - 1], directional.functionals[p]
            assert got.keys() == want.keys()
            for alpha in want:
                assert got[alpha] == pytest.approx(want[alpha], rel=1e-12)
    x = X[:1]
    axes = Observations.jet(x, np.eye(3)[None], 2)               # coordinate axes: all partials
    assert axes.functionals == (Observations.gradient(x) + Observations.hessian(x)).functionals
    assert axes.labels[:4] == ["D_v1 f", "D_v2 f", "D_v3 f", "D_v1^2 f"]
    with pytest.raises(ValueError, match="shape"):
        Observations.jet(X, v, 2)                                 # (n, d), not (n, m, d)
    with pytest.raises(ValueError, match="at least 1"):
        Observations.jet(X, v[:, None, :], 0)


def test_main_terms():
    x = np.array([[0.1, 0.2, 0.3]])
    m = Observations.main_terms(x, 3)
    assert m.labels == ["df/dx1", "df/dx2", "df/dx3", "d2f/dx1^2", "d2f/dx2^2", "d2f/dx3^2",
                        "d3f/dx1^3", "d3f/dx2^3", "d3f/dx3^3"]
    assert all(len(f) == 1 and list(f.values()) == [1.0] for f in m.functionals)
    one = Observations.main_terms(x, 2, inputs=[2])
    assert one.functionals == Observations.jet(x, np.array([[[0.0, 1.0, 0.0]]]), 2).functionals
    for bad in ([0], [4]):
        with pytest.raises(ValueError, match="outside 1..3"):
            Observations.main_terms(x, 2, inputs=bad)
    with pytest.raises(ValueError, match="at least 1"):
        Observations.main_terms(x, 0)


def test_bundles_in_imse():
    """A coordinate-axis jet spans the gradient and Hessian: same IMSE reduction; main terms
    (no cross term) give less."""
    rng = np.random.default_rng(1)
    X = rng.uniform(0, 1, (8, 2))
    y = [(np.sin(3 * X[:, 0]) + np.cos(2 * X[:, 1])).reshape(-1, 1)]
    model = degp(X, y, 1, 2, [], derivative_locations=[], normalize=False, kernel="SE",
                 kernel_type="anisotropic")
    ref = Posterior(model, np.array([0.3, 0.1, 0.0, -2.0])).reference(rng.uniform(0, 1, (80, 2)))
    x = np.array([[0.4, 0.6]])
    value = Observations.value(x)
    full = ref.imse_reduction(value + Observations.jet(x, np.eye(2)[None], 2))
    np.testing.assert_allclose(
        full, ref.imse_reduction(value + Observations.gradient(x) + Observations.hessian(x)),
        rtol=1e-10)
    assert ref.imse_reduction(value + Observations.main_terms(x, 2)) < full
