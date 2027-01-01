"""jetgp.core: the likelihood and its gradient, against a high-precision reference, today's models and differences; and one object used again and again,
from several threads, and at the end of a process. Needs the compiled part (python -m jetgp.core.build); skipped without it."""
import json
import shutil
import sys
import textwrap
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("jetgp.core._core", reason="jetgp.core is not built: python -m jetgp.core.build", exc_type=ImportError)
from jetgp import nugget  # noqa: E402
from jetgp.core import _core  # noqa: E402
from jetgp.core.covariance import Observations  # noqa: E402
from jetgp.core.likelihood import PENALTY, Likelihood  # noqa: E402

ON_CPU = _core.backend() in ("OpenMP", "Serial")

# 15 cases with a condition number below 1e9, computed with hundreds of digits by code that shares nothing with the core
REFERENCE = json.loads((Path(__file__).parent / "data" / "core_likelihood_reference.json").read_text())


@pytest.mark.parametrize("case", REFERENCE, ids=lambda c: c["name"].replace(" ", "-"))
def test_eight_digits(case):
    o = Observations(case["X"], [(points, [np.array(v) for v in along]) for points, along in case["blocks"]])
    e = Likelihood(o, case["y"], case["kernel"], case["smoothness"], case["sigma_data"], case["isotropic"]).evaluate(case["x0"])
    right = np.array(case["gradient"])
    assert not e.failed
    assert abs(e.value - case["L"]) < 1e-8 * abs(case["L"])
    assert np.abs(e.gradient - right).max() < 1e-8 * np.abs(right).max()


@pytest.mark.parametrize("kernel", ["SE", "Matern"])
@pytest.mark.parametrize("name,order,known", [("degp", 1, False), ("degp", 2, False), ("ddegp", 1, False), ("gddegp", 1, True), ("gddegp", 2, False)])
def test_matches_todays_models(name, order, known, kernel):
    from jetgp.full_ddegp.ddegp import ddegp
    from jetgp.full_degp.degp import degp
    from jetgp.full_gddegp.gddegp import gddegp
    rng = np.random.default_rng(2)
    n, d = 15, 2
    X, w = rng.uniform(-1, 1, (n, d)), np.array([1.7, -0.9])
    spec = [[[[1, 1]], [[2, 1]]], [[[1, 2]], [[1, 1], [2, 1]], [[2, 2]]]][:order]
    flat = [e for level in spec for e in level]
    along = {"degp": [np.tile(e, (n, 1)) for e in np.eye(2)], "ddegp": [np.tile(v, (n, 1)) for v in rng.standard_normal((2, 2))],
             "gddegp": list(rng.standard_normal((2, n, 2)))}[name]
    y, blocks = [np.sin(X @ w)], [(range(n), [])]
    for e in flat:
        directions = [along[t - 1] for t, times in e for _ in range(times)]
        y.append([np.sin, np.cos, lambda u: -np.sin(u)][len(directions)](X @ w) * np.prod([v @ w for v in directions], axis=0))
        blocks.append((range(n), directions))
    sigma = rng.uniform(0.01, 0.1, n * len(y)) if known else None
    common = dict(derivative_locations=[list(range(n))] * len(flat), normalize=False, kernel=kernel, kernel_type="anisotropic", sigma_data=sigma)
    if kernel == "Matern":
        common["smoothness_parameter"] = order
    Y = [v.reshape(-1, 1) for v in y]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if name == "degp":
            m = degp(X, Y, order, d, spec, **common)
        elif name == "ddegp":
            m = ddegp(X, Y, order, spec, np.array([v[0] for v in along]).T, **common)
        else:
            m = gddegp(X, Y, order, [v.T for v in along], spec, **common)
    x = np.array([0.1, 0.2, 0.1, -2.0])
    value, slopes = m.optimizer.nll_and_grad(x)
    e = Likelihood(Observations(X, blocks), np.concatenate(y), kernel, order if kernel == "Matern" else None, sigma).evaluate(x)
    np.testing.assert_allclose(e.value, value, rtol=1e-8)
    np.testing.assert_allclose(e.gradient, np.ravel(slopes), atol=1e-8 * np.abs(slopes).max())


def _same(one, other):
    """To the last bit on the CPU. On a GPU the gradient's sums are added in whatever order the threads arrive."""
    if ON_CPU:
        return one.value == other.value and (one.gradient == other.gradient).all()
    return abs(one.value - other.value) < 1e-12 * abs(other.value) and np.abs(one.gradient - other.gradient).max() < 1e-12 * np.abs(other.gradient).max()


@pytest.fixture
def mixed():
    """Orders 0 to 3, axes and rays, at some points only."""
    rng = np.random.default_rng(1)
    X, e, r = rng.uniform(-1, 1, (9, 3)), np.eye(3), rng.standard_normal((9, 3))
    o = Observations(X, [(range(9), []), (range(0, 9, 2), [e[0]]), (range(9), [r]), ([1, 3], [e[1], r[1]]), ([2, 5, 8], [e[2], e[2]]), ([4, 1], [e[0], r[0], r[0]])])
    return o, rng.standard_normal(len(o)), np.array([-0.1, 0.15, 0.05, 0.1, -1.0])


@pytest.mark.parametrize("kernel,smoothness", [("SE", None), ("Matern", 3), ("Matern", 5)])
@pytest.mark.parametrize("isotropic", [False, True])
def test_gradient_is_the_slope_of_the_value(mixed, kernel, smoothness, isotropic):
    o, y, x = mixed
    x = x[2:] if isotropic else x
    like = Likelihood(o, y, kernel, smoothness, known_noise=np.linspace(0, 0.2, len(o)), isotropic=isotropic)
    h, slopes = 1e-3, []
    for i in range(len(x)):
        step = h * np.eye(len(x))[i]
        slopes.append(sum(w * like.evaluate(x + k * step, gradient=False).value for k, w in [(-2, 1), (-1, -8), (1, 8), (2, -1)]) / (12 * h))
    g = like.evaluate(x).gradient
    np.testing.assert_allclose(g, slopes, atol=1e-7 * np.abs(g).max())


@pytest.mark.parametrize("kernel,smoothness", [("SE", None), ("Matern", 2)])
@pytest.mark.parametrize("orders", [(0, 1), (0, 2), (1, 2), (0, 1, 2), (0, 2, 3)])
@pytest.mark.parametrize("points", [7, 25])                     # few directions, and more than get a table of their pairs
def test_the_order_of_the_observations_does_not_matter(points, orders, kernel, smoothness):
    """Reversed, every pair of orders meets the other way round in the triangle that is filled: values after slopes, slopes after second derivatives."""
    if kernel == "Matern" and max(orders) > smoothness:
        smoothness = max(orders)
    rng = np.random.default_rng(6)
    X = rng.uniform(-1, 1, (points, 2))
    blocks = [(range(points), [rng.standard_normal((points, 2)) for _ in range(m)]) for m in orders]
    y, x = rng.standard_normal((len(orders), points)), np.array([0.1, -0.2, 0.1, -1.0])
    one = Likelihood(Observations(X, blocks), y.ravel(), kernel, smoothness).evaluate(x)
    other = Likelihood(Observations(X, blocks[::-1]), y[::-1].ravel(), kernel, smoothness).evaluate(x)
    assert abs(one.value - other.value) < 1e-10 * abs(one.value)
    np.testing.assert_allclose(one.gradient, other.gradient, atol=1e-10 * np.abs(one.gradient).max())


def test_many_different_rays():
    """More pairs of directions than are tabled."""
    rng = np.random.default_rng(3)
    n = 270
    X, r = rng.uniform(-1, 1, (n, 2)), rng.standard_normal((n, 2))
    o = Observations(X, [(range(0, n, 3), []), (range(n), [r])])
    like, x = Likelihood(o, rng.standard_normal(len(o)), "Matern", 2), np.array([0.6, 0.5, 0.0, -0.5])
    e, h = like.evaluate(x), 1e-3
    for i in range(4):
        step = h * np.eye(4)[i]
        slope = sum(w * like.evaluate(x + k * step, gradient=False).value for k, w in [(-2, 1), (-1, -8), (1, 8), (2, -1)]) / (12 * h)
        assert abs(e.gradient[i] - slope) < 1e-7 * np.abs(e.gradient).max()


def test_one_object_again_and_again(mixed, monkeypatch):
    """An evaluation leaves nothing behind: not at other hyperparameters, not after a failure of either kind."""
    o, y, x = mixed
    fresh = Likelihood(o, y).evaluate(x)
    used = Likelihood(o, y)
    for before in [x + 0.3, np.full(5, 400.0), np.array([np.nan, 0, 0, 0, -1])]:
        used.evaluate(before)
        again = used.evaluate(x)
        assert _same(again, fresh) and not again.failed
    for bad in [np.full(5, 400.0), np.array([np.nan, 0, 0, 0, -1])]:
        e = used.evaluate(bad)
        assert e.failed and e.value == PENALTY and (e.gradient == 0).all()
    twice = Likelihood(Observations(np.zeros((2, 1)), [([0, 1], [])]), [1.0, 1.0])       # one point twice and no noise: not positive definite
    monkeypatch.setattr(nugget, "EPS", 0.0)
    assert twice.evaluate([0.0, 0.0, -30.0]).failed
    assert not twice.evaluate([0.0, 0.0, -1.0]).failed


def test_threads_share_one_object(mixed):
    o, y, x = mixed
    like = Likelihood(o, y)
    places = [x + 0.002 * k for k in range(100)]
    alone = [like.evaluate(p) for p in places]
    with ThreadPoolExecutor(8) as pool:
        together = list(pool.map(like.evaluate, places))
    for one, other in zip(alone, together):
        assert _same(one, other)


def test_refuses_what_does_not_fit(mixed):
    o, y, x = mixed
    for bad in [dict(y=y[:-1]), dict(y=np.r_[y[:-1], np.nan]), dict(y=y, known_noise=[0.1]), dict(y=y, kernel="Cubic"), dict(y=y, kernel="Matern", smoothness=2)]:
        with pytest.raises(ValueError):
            Likelihood(o, **bad)
    with pytest.raises(ValueError, match="hyperparameters"):
        Likelihood(o, y).evaluate(x[:-1])
    with pytest.raises(ValueError, match="at least one"):
        Likelihood(Observations(np.zeros((1, 1)), []), [])


PROCESS = """
import ctypes, gc, os, signal, sys, threading, time
if sys.platform == "linux": ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)     # a crash leaves no dump behind
signal.alarm(120)
import numpy as np
from jetgp.core.covariance import Observations
from jetgp.core.likelihood import Likelihood, _core
assert _core.backend() == BACKEND                                      # the build under test, not another one
def make():
    X = np.random.default_rng(0).uniform(-1, 1, (40, 3))
    return Likelihood(Observations(X, [(range(40), [])] + [(range(40), [e]) for e in np.eye(3)]), np.ones(160))
x = np.array([0.1, 0.1, 0.1, 0.0, -1.0])
"""
CASES = {
    "kept-until-the-end": "model = make(); model.evaluate(x); unused = make()",
    "in-a-cycle": "gc.disable(); a = make(); a.evaluate(x); a.itself = a; del a",
    "deleted-while-another-thread-evaluates": """
        other = make(); stop = threading.Event()
        def work():
            while not stop.is_set(): other.evaluate(x)
        t = threading.Thread(target=work); t.start()
        for _ in range(100): make().evaluate(x)
        stop.set(); t.join()""",
    "threads-still-making-models-at-exit": """
        def work():
            while True: make().evaluate(x)
        for _ in range(3): threading.Thread(target=work, daemon=True).start()
        time.sleep(0.3)""",
    "out-of-memory-at-the-first-gradient": """
        import resource
        n = 2100                                       # three tables of 35 MB: from 32 MB on, each needs fresh memory from the system
        o = Observations(np.random.default_rng(0).uniform(-1, 1, (n, 1)), [(range(50), []), (range(n), [np.ones(1)])]); y, p = np.ones(len(o)), np.array([1.0, 0.0, -1.0])
        right, failed = Likelihood(o, y, "Matern").evaluate(p), []
        for room in range(5, 130, 20):                 # MB: from none of the tables to all of them
            like = Likelihood(o, y, "Matern"); like.evaluate(p, gradient=False)
            now = int([l for l in open("/proc/self/status") if "VmSize" in l][0].split()[1]) * 1024
            resource.setrlimit(resource.RLIMIT_AS, (now + room * 2 ** 20, resource.RLIM_INFINITY))
            try: like.evaluate(p)
            except MemoryError as error: failed.append(str(error))
            resource.setrlimit(resource.RLIMIT_AS, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
            assert np.allclose(like.evaluate(p).gradient, right.gradient, rtol=1e-9), room
        print("failed", failed, "of 7")
        assert 3 <= len(failed) < 7 and any(text.startswith("not enough memory for a table of ") for text in failed)""",
    "in-a-forked-child": """
        model = make(); model.evaluate(x)
        if os.fork() == 0:
            signal.alarm(20)
            try: model.evaluate(x)
            except RuntimeError as error: assert "forked" in str(error); del model; gc.collect(); sys.exit(7)
            os._exit(1)
        assert os.waitstatus_to_exitcode(os.wait()[1]) == 7""",
}


@pytest.mark.skipif(sys.platform != "linux", reason="os.fork, /proc")
@pytest.mark.parametrize("case", CASES)
def test_objects_and_the_end_of_a_process(case, tmp_path):
    """An object holds memory that must be freed before Kokkos shuts down, whatever Python does with the object."""
    from jetgp.kernel_funcs.kernel_funcs import _spawn       # subprocess fails once another test has loaded pyoti
    if case == "out-of-memory-at-the-first-gradient" and not ON_CPU:
        pytest.skip("it limits the computer's memory; on a GPU the tables are on the card")
    _spawn([sys.executable, "-c", f"BACKEND = {_core.backend()!r}\n" + PROCESS + textwrap.dedent(CASES[case])], str(tmp_path / "output.txt"))      # raises if the process fails


ON_THE_CARD = {
    "full": """
        held = []
        try:
            for _ in range(40): held.append(Likelihood(Observations(np.random.default_rng(0).uniform(size=(9000, 2))), np.ones(9000)))
            sys.exit("40 matrices of 618 MB fitted")
        except MemoryError as error: assert "not enough memory on the graphics card for a table of" in str(error), str(error)
        held.clear(); gc.collect(); assert not make().evaluate(x).failed""",
    "hidden": """
        for _ in range(2):
            try: make(); sys.exit("no error")
            except RuntimeError as error: assert "built for an NVIDIA graphics card, and none can be used" in str(error), str(error)""",
}


@pytest.mark.skipif(ON_CPU, reason="needs the GPU build")
@pytest.mark.parametrize("card", ON_THE_CARD)
def test_what_a_user_reads_if_the_card_is(card, tmp_path):
    from jetgp.kernel_funcs.kernel_funcs import _spawn
    hide = ["env", "CUDA_VISIBLE_DEVICES="] if card == "hidden" else []
    _spawn(hide + [sys.executable, "-c", f"BACKEND = {_core.backend()!r}\n" + PROCESS + textwrap.dedent(ON_THE_CARD[card])], str(tmp_path / "output.txt"))


@pytest.mark.skipif(_core.backend() != "Cuda" or shutil.which("nvidia-smi") is None, reason="needs the GPU build and nvidia-smi")
def test_many_small_likelihoods_fit_on_the_card(tmp_path):
    """Training in groups keeps hundreds of them. Each once had solver handles of its own, 46 MB on the card."""
    from jetgp.kernel_funcs.kernel_funcs import _spawn       # not subprocess: another test may have loaded pyoti

    def used():
        _spawn(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], str(tmp_path / "MB.txt"))
        return int((tmp_path / "MB.txt").read_text().split()[-1])
    X = np.random.default_rng(0).uniform(size=(5, 2))
    make = lambda: Likelihood(Observations(X, [(np.arange(5), [])]), np.sin(X[:, 0]))
    held = [make()]
    held[0].evaluate(np.array([0.0, 0.0, 0.0, -3.0]))
    before = used()
    held += [make() for _ in range(20)]
    values = {held[k].evaluate(np.array([0.0, 0.0, 0.0, -3.0])).value for k in range(21)}
    assert used() - before < 300 and max(values) - min(values) < 1e-9
