"""jetgp.core: the covariance matrix of values and derivatives along any directions, against today's DEGP, DDEGP and GDDEGP, high-precision derivatives
of the kernels, and finite differences. Needs the compiled part (python -m jetgp.core.build); skipped without it."""
import itertools
import sys
import textwrap
import warnings
from concurrent.futures import ThreadPoolExecutor

import mpmath as mp
import numpy as np
import pytest

pytest.importorskip("jetgp.core._core", reason="jetgp.core is not built: python -m jetgp.core.build", exc_type=ImportError)
from jetgp.core import _core  # noqa: E402
from jetgp.core.covariance import MAX_ORDER, Observations, covariance  # noqa: E402

FIRST = [[[1, 1]], [[2, 1]]]
SECOND = [[[1, 2]], [[1, 1], [2, 1]], [[2, 2]]]                 # with the mixed one
# model, inputs, points, direction types, order, derivatives, at some points only
CASES = [("gddegp", 4, 12, 2, 1, [FIRST], False), ("gddegp", 4, 12, 2, 1, [FIRST], True), ("gddegp", 3, 8, 2, 2, [FIRST, SECOND], False),
         ("gddegp", 3, 8, 1, 3, [[[[1, 1]]], [[[1, 2]]], [[[1, 3]]]], False), ("ddegp", 4, 10, 2, 2, [FIRST, SECOND], False),
         ("degp", 3, 10, 3, 1, [[[[k, 1]] for k in (1, 2, 3)]], False), ("degp", 2, 8, 2, 2, [FIRST, SECOND], False),
         ("degp", 10, 25, 10, 1, [[[[k, 1]] for k in range(1, 11)]], False)]


def _today(case, kernel, smoothness):
    """(the training matrix of today's model, its points, the same observations as blocks, theta, signal variance)"""
    from jetgp.full_ddegp.ddegp import ddegp
    from jetgp.full_degp import degp_utils
    from jetgp.full_degp.degp import degp
    from jetgp.full_gddegp.gddegp import gddegp
    name, d, n, types, order, spec, some = case
    rng = np.random.default_rng(3)
    X = rng.uniform(-1, 1, (n, d))
    flat = [e for level in spec for e in level]
    place = [sorted(rng.choice(n, n - 4, replace=False).tolist()) if some else list(range(n)) for _ in range(types)]
    locs = place if some else [list(range(n))] * len(flat)
    y = [rng.standard_normal((n, 1))] + [rng.standard_normal((len(l), 1)) for l in locs]
    kw = dict(derivative_locations=locs, normalize=False, kernel=kernel, kernel_type="anisotropic")
    if kernel == "Matern":
        kw["smoothness_parameter"] = smoothness
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if name == "gddegp":
            rays = [rng.standard_normal((d, len(p))) for p in place]
            m, along = gddegp(X, y, order, rays, spec, **kw), [r.T for r in rays]
        elif name == "ddegp":
            shared = rng.standard_normal((d, types))
            m, along = ddegp(X, y, order, spec, shared, **kw), list(shared.T)
        else:
            m, along = degp(X, y, order, d, spec, **kw), list(np.eye(d))
    x = np.r_[rng.uniform(-0.3, 0.3, d), 0.1, -3.0]
    phi = m.kernel_func(m.differences_by_dim, x[:-1])
    bases = m.n_bases if name == "gddegp" else phi.get_active_bases()[-1]
    expanded = m.optimizer._expand_derivs(phi, bases, 2 * order)
    if hasattr(m.optimizer, "_build_K"):
        K = m.optimizer._build_K(expanded, phi, bases)
    else:
        m.optimizer._ensure_kernel_plan(bases)
        K = degp_utils.rbf_kernel_fast(expanded.reshape(expanded.shape[0], *phi.shape), m.optimizer._kernel_plan)
    blocks = [(range(n), [])] + [(l, [along[t - 1] for t, times in e for _ in range(times)]) for e, l in zip(flat, locs)]
    return np.array(K), X, blocks, 10 ** x[:d], 10 ** (2 * x[d])


def _apart(K, reference):
    """The largest difference, each entry relative to the prior standard deviations of its two observations."""
    sd = np.sqrt(np.diag(reference))
    return (np.abs(K - reference) / np.outer(sd, sd)).max()


@pytest.mark.parametrize("kernel,extra", [("SE", 0), ("Matern", 0), ("Matern", 1)])
@pytest.mark.parametrize("case", CASES, ids=lambda c: f"{c[0]}-{c[1]}d-order{c[4]}{'-some' if c[6] else ''}")
def test_matches_todays_models(case, kernel, extra):
    smoothness = case[4] + extra
    today, X, blocks, theta, sf2 = _today(case, kernel, smoothness)
    K = covariance(Observations(X, blocks), theta=theta, signal_variance=sf2, kernel=kernel, smoothness=smoothness)
    assert K.shape == today.shape
    assert _apart(K, today) < 1e-12


def _g(kernel, p, s):
    if kernel == "SE":
        return mp.exp(-s / 2)
    nu = mp.mpf(p) + 0.5
    z = mp.sqrt(2 * nu * s)
    return 2 ** (1 - nu) / mp.gamma(nu) * z ** nu * mp.besselk(nu, z)


@pytest.mark.parametrize("kernel,p", [("SE", 0), ("Matern", 1), ("Matern", 2), ("Matern", 4), ("Matern", 7)])
@pytest.mark.parametrize("s", [1e-6, 1e-3, 0.3, 4.0, 60.0])
def test_kernel_derivatives_against_60_digits(kernel, p, s):
    """Down to nearly coincident points, where differentiating sqrt(s) would lose digits."""
    n = 7
    with mp.workdps(60):
        exact = [mp.factorial(k) * c for k, c in enumerate(mp.taylor(lambda t: _g(kernel, p, t), mp.mpf(s), n, h=mp.mpf(s) * mp.mpf(10) ** -30 if s < 1e-2 else None)
                                                           if s < 1e-2 else mp.taylor(lambda t: _g(kernel, p, t), mp.mpf(s), n))]
        for ours, right in zip(_core.jet(kernel, p, n, s), exact):
            assert abs(ours / right - 1) < 1e-12


def test_matern_at_a_point_with_itself():
    """g(0) = 1, g'(0) = -nu / (2p - 1), and so on; beyond the p-th, 0 (they only multiply zeros)."""
    np.testing.assert_allclose(_core.jet("Matern", 2, 5, 0.0), [1, -2.5 / 3, 2.5 ** 2 / 3, 0, 0, 0], rtol=1e-15)


@pytest.fixture
def mixed():
    """Two sets of observations with orders 0 to 3, axes and rays, every point different; one point is in both sets."""
    rng = np.random.default_rng(0)
    X, Z = rng.uniform(-1, 1, (6, 3)), rng.uniform(-1, 1, (4, 3))
    Z[1] = X[2]
    e = np.eye(3)
    r = rng.standard_normal((3, 3))
    return (X, [(range(6), []), ([0, 2, 5], [e[0]]), ([1, 2, 3], [r]), ([2], [e[1], r[1]]), ([4, 2], [e[2], e[2], e[0]])],
            Z, [([1, 3], [r[:2], e[1]]), (range(4), []), ([0, 1], [e[2]])], np.array([0.8, 1.3, 0.5]))


@pytest.mark.parametrize("kernel", ["SE", "Matern"])
def test_two_sets_are_a_block_of_the_joint_matrix(mixed, kernel):
    X, bx, Z, bz, theta = mixed
    a, b = Observations(X, bx), Observations(Z, bz)
    joint = Observations(np.vstack([X, Z]), bx + [(np.asarray(p) + 6, d) for p, d in bz])
    kw = dict(theta=theta, signal_variance=1.7, kernel=kernel, smoothness=3)
    K, C = covariance(joint, **kw), covariance(a, b, **kw)
    assert C.shape == (len(a), len(b))
    np.testing.assert_allclose(C, K[:len(a), len(a):], rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(covariance(b, a, **kw), C.T, rtol=1e-12, atol=1e-13)
    assert np.linalg.eigvalsh(K).min() > -1e-10 * np.linalg.eigvalsh(K).max()


@pytest.mark.parametrize("kernel,smoothness", [("SE", None), ("Matern", 4)])
def test_each_direction_is_a_derivative(kernel, smoothness):
    """Adding one direction to an observation differentiates its row along it, on either side, up to order 4 on one side."""
    rng = np.random.default_rng(4)
    x, z, theta = rng.uniform(-1, 1, (1, 3)), rng.uniform(-1, 1, (1, 3)), np.array([0.8, 1.3, 0.5])
    d = rng.standard_normal((6, 3))
    kw = dict(theta=theta, kernel=kernel, smoothness=smoothness)

    def k(x, z, left, right):
        return covariance(Observations(x, [([0], left)]), Observations(z, [([0], right)]), **kw)[0, 0]
    h = 1e-3
    for left, right in itertools.product(range(4), range(3)):
        L, R, v = list(d[:left]), list(d[4:4 + right]), d[3]
        steps = [(-2, 1), (-1, -8), (1, 8), (2, -1)]             # fourth-order central difference
        first = sum(w * k(x + t * h * v, z, L, R) for t, w in steps) / (12 * h)
        second = sum(w * k(x, z + t * h * v, L, R) for t, w in steps) / (12 * h)
        scale = max(1.0, abs(first))
        assert abs(k(x, z, L + [v], R) - first) < 1e-6 * scale
        assert abs(k(x, z, L, R + [v]) - second) < 1e-6 * max(1.0, abs(second))


@pytest.mark.parametrize("order", [1, 2])
def test_many_different_rays(order):
    """With more than 256 x 256 pairs of directions their products are not tabled in advance: the same numbers must come out."""
    rng = np.random.default_rng(5)
    n = 300
    X, rays = rng.uniform(-1, 1, (n, 4)), rng.standard_normal((n, 4))
    some = np.arange(0, n, 7)
    kw = dict(theta=np.array([0.8, 1.3, 0.5, 1.0]))
    K = covariance(Observations(X, [(range(n), []), (range(n), [rays] * order)]), **kw)
    small = covariance(Observations(X, [(some, []), (some, [rays[some]] * order)]), **kw)
    keep = np.r_[some, n + some]
    np.testing.assert_allclose(K[np.ix_(keep, keep)], small, rtol=1e-13, atol=1e-14)


@pytest.mark.parametrize("d", [200, 1700])
def test_many_directions_at_one_point(d):
    """Gradients in many inputs at one place; from 257 directions on, their products are not tabled."""
    a = Observations(np.zeros((2, d)), [([p] * d, [np.eye(d)]) for p in (0, 1)])
    np.testing.assert_allclose(covariance(a, theta=np.ones(d), signal_variance=2.0), 2 * np.kron(np.ones((2, 2)), np.eye(d)), atol=0)


def test_highest_order_runs():
    """A pure 6th derivative in one input: var = E[(d6 f)^2] = 11!! theta^12 for the squared-exponential kernel."""
    a = Observations(np.zeros((1, 1)), [([0], [np.ones(1)] * MAX_ORDER)])
    np.testing.assert_allclose(covariance(a, theta=[1.5])[0, 0], 10395 * 1.5 ** 12, rtol=1e-12)


def test_fills_a_given_array():
    a = Observations(np.random.default_rng(6).uniform(-1, 1, (5, 2)), [(range(5), []), (range(5), [np.array([1.0, 2.0])])])
    buffer = np.full((10, 10), np.nan)
    assert covariance(a, theta=[1, 2], out=buffer) is buffer
    np.testing.assert_array_equal(buffer, covariance(a, theta=[1, 2]))
    for wrong in (np.empty((9, 10)), np.empty((10, 10), order="F"), np.empty((10, 10), dtype=np.float32)):
        with pytest.raises(ValueError, match="out"):
            covariance(a, theta=[1, 2], out=wrong)


def test_the_compiled_part_checks_its_own_input():
    """Offsets, points and directions that do not fit are refused before anything is read with them, also without the Python class in front."""
    X, V = np.zeros((2, 3)), np.eye(3)
    _core.Observations(X, V, [0, 1], [0, 1, 2], [0, 2])
    for V_, point, start, dirs in [(V, [0, 1], [0, 5, 2], [0, 2]), (V, [0, 1], [0, 1], [0]), (V, [0, 1], [1, 1, 2], [0, 2]), (V, [0, 1], [0, 1, 9], [0, 2]),
                                   (V, [0, 2], [0, 1, 2], [0, 2]), (V, [-1, 1], [0, 1, 2], [0, 2]), (V, [0, 1], [0, 1, 2], [0, 3]), (V, [0, 1], [0, 1, 2], [-1, 2]),
                                   (np.eye(2), [0, 1], [0, 1, 2], [0, 1]), (V, [0, 1], [], []), (V, [0], [0, 7], [0] * 7)]:
        with pytest.raises(ValueError):
            _core.Observations(X, V_, np.array(point, int), np.array(start, int), np.array(dirs, int))


def test_empty_sets(mixed):
    X, bx, _, _, theta = mixed
    a, nothing = Observations(X, bx), Observations(X, [])
    assert covariance(nothing, theta=theta).shape == (0, 0)
    assert covariance(a, nothing, theta=theta).shape == (len(a), 0)
    assert covariance(nothing, a, theta=theta).shape == (0, len(a))
    assert covariance(Observations(np.zeros((0, 3)), []), a, theta=theta).shape == (0, len(a))


@pytest.mark.parametrize("kernel", ["SE", "Matern"])
def test_a_set_with_itself_or_with_its_copy(mixed, kernel):
    """The first way computes one triangle, the second every entry."""
    X, bx, _, _, theta = mixed
    a, kw = Observations(X, bx), dict(theta=theta, kernel=kernel, smoothness=3)
    np.testing.assert_allclose(covariance(a, **kw), covariance(a, Observations(X, bx), **kw), rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("kernel", ["SE", "Matern"])
def test_two_large_sets_of_rays(order, kernel):
    """Two different sets with too many pairs of directions for a table, against small calls that use one."""
    rng = np.random.default_rng(8)
    X, Z, rx, rz = rng.uniform(-1, 1, (300, 3)), rng.uniform(-1, 1, (260, 3)), rng.standard_normal((300, 3)), rng.standard_normal((260, 3))
    kw = dict(theta=np.array([0.8, 1.3, 0.5]), kernel=kernel, smoothness=2)
    C = covariance(Observations(X, [(range(300), [rx] * order)]), Observations(Z, [(range(260), [rz] * order)]), **kw)
    i, j = np.arange(0, 300, 11), np.arange(0, 260, 9)
    small = covariance(Observations(X, [(i, [rx[i]] * order)]), Observations(Z, [(j, [rz[j]] * order)]), **kw)
    np.testing.assert_allclose(C[np.ix_(i, j)], small, rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("kernel", ["SE", "Matern"])
def test_refilling_the_same_memory(mixed, kernel):
    """A second fill with other hyperparameters leaves nothing of the first."""
    X, bx, _, _, theta = mixed
    a = Observations(X, bx)
    fresh = covariance(a, theta=theta, kernel=kernel, smoothness=3)
    np.testing.assert_array_equal(_core.refill(a._core, kernel, 3, [list(3 * theta[::-1]), list(theta)], 1.0), fresh)


def test_every_pair_of_orders_up_to_the_highest():
    """The squared-exponential kernel in two inputs is a product of Hermite functions: all 28 x 28 derivatives up to order 6, two points apart."""
    theta, x, z = np.array([0.9, 1.4]), np.array([[0.3, -0.2]]), np.array([[-0.5, 0.4]])
    orders = [(i, j) for i in range(MAX_ORDER + 1) for j in range(MAX_ORDER + 1 - i)]
    e = np.eye(2)
    blocks = [([0], [e[0]] * i + [e[1]] * j) for i, j in orders]
    K = covariance(Observations(x, blocks), Observations(z, blocks), theta=theta)
    t = theta * (x - z)[0]

    def one(input, left, right):
        m = left + right
        return (-1) ** left * theta[input] ** m * np.polynomial.hermite_e.hermeval(t[input], np.eye(m + 1)[m]) * np.exp(-t[input] ** 2 / 2)
    exact = np.array([[one(0, i, k) * one(1, j, l) for k, l in orders] for i, j in orders])
    sd = np.sqrt([covariance(Observations(x, [b]), theta=theta)[0, 0] for b in blocks])
    assert (np.abs(K - exact) / np.outer(sd, sd)).max() < 1e-11


PROCESS = """
    import atexit, ctypes, os, signal, sys, threading, time
    if sys.platform == "linux": ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)     # a crash leaves no dump behind
    signal.alarm(30)                              # a hang ends here
    {first}
    import numpy as np
    import jetgp.core.covariance as C
    assert C._core.backend() == "{backend}"          # the build under test, not another one
    a = C.Observations(np.random.default_rng(0).uniform(-1, 1, (60, 3)), [(range(60), [])] + [(range(60), [e]) for e in np.eye(3)])
    def use():
        try:
            C.covariance(a, theta=np.ones(3)); return "worked"
        except RuntimeError as error:
            return "refused: " + str(error)
    {then}
"""
WORKER = """
    stop, lock = threading.Event(), threading.Lock()
    def work():
        while not stop.is_set():
            with lock:
                for _ in range(20): C.covariance(a, theta=np.ones(3))
            time.sleep(0.0005)
    worker = threading.Thread(target=work, daemon=True)
    def end():
        {end}
        print("stopped")
    {register}
    worker.start(); time.sleep(0.2)
"""
FORK = """
    if os.fork() == 0:
        signal.alarm(20); print(use(), flush=True); os._exit(0)
    os.wait()
"""


@pytest.mark.skipif(sys.platform == "win32", reason="os.fork")
@pytest.mark.parametrize("first,then,said", [
    ("atexit.register(lambda: print(use()))", "use()", "refused: jetgp.core is not running"),
    ("", """
    def loop():
        while True: C.covariance(a, theta=np.ones(3))
    for _ in range(3): threading.Thread(target=loop, daemon=True).start()
    time.sleep(0.2); print("end")""", "end"),
    ("", "\n    use()" + FORK, "refused: jetgp.core was used before this process was forked"),
    ("", FORK, "worked"),
    ("", WORKER.format(end="stop.set(); worker.join()", register="atexit.register(end)"), "stopped"),
    ("atexit.register(lambda: end())", WORKER.format(end="stop.set(); worker.join()", register=""), "stopped"),
    ("", WORKER.format(end="lock.acquire()", register="atexit.register(end)"), "stopped"),
    ("", """
    atexit.register(lambda: (time.sleep(0.2), print("end")))
    def late():
        time.sleep(0.1)
        while True: C.covariance(a, theta=np.ones(3))
    threading.Thread(target=late, daemon=True).start()""", "end")],
    ids=["call-after-shutdown", "threads-running-at-exit", "fork-after-use", "fork-before-use", "worker-stopped-at-exit", "worker-stopped-by-an-earlier-handler", "worker-holding-a-lock", "first-use-while-closing"])
def test_the_end_of_a_process_and_forks(first, then, said, tmp_path):
    """Left alone, Kokkos aborts, crashes or hangs in most of these; here they end in a Python error or quietly. The last four are Safety_Wren's."""
    from jetgp.kernel_funcs.kernel_funcs import _spawn       # subprocess fails once another test has loaded pyoti
    log = tmp_path / "output.txt"
    _spawn([sys.executable, "-c", textwrap.dedent(PROCESS).format(backend=_core.backend(), first=first, then=textwrap.dedent(then))], str(log))     # raises if the process fails
    assert log.read_text().startswith(said)


def test_calls_from_several_threads(mixed):
    """Python's lock is released during a call, so calls overlap: each must get its own numbers."""
    X, bx, Z, bz, theta = mixed
    a, b = Observations(X, bx), Observations(Z, bz)
    scales = np.linspace(0.5, 2.0, 200)
    alone = [covariance(a, b, theta=theta * t) for t in scales]
    with ThreadPoolExecutor(8) as pool:
        together = list(pool.map(lambda t: covariance(a, b, theta=theta * t), scales))
    for one, other in zip(alone, together):
        np.testing.assert_array_equal(one, other)


def test_refuses_what_it_cannot_do():
    X = np.zeros((3, 2))
    with pytest.raises(ValueError, match="highest order"):
        Observations(X, [([0], [np.ones(2)] * (MAX_ORDER + 1))])
    with pytest.raises(ValueError, match="outside"):
        Observations(X, [([3], [])])
    with pytest.raises(ValueError, match="direction needs shape"):
        Observations(X, [([0], [np.ones(3)])])
    second = Observations(X, [([0], [np.ones(2)] * 2)])
    with pytest.raises(ValueError, match="smoothness"):
        covariance(second, theta=[1, 1], kernel="Matern", smoothness=1)
    with pytest.raises(ValueError, match="unknown kernel"):
        covariance(second, theta=[1, 1], kernel="Cubic")
    with pytest.raises(ValueError, match="inputs differ"):
        covariance(second, theta=[1, 1, 1])
    with pytest.raises(ValueError, match="inputs differ"):
        covariance(second, Observations(np.zeros((3, 3))), theta=[1, 1])
