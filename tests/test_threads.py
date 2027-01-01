"""BLAS thread limit applied while JetGP trains and predicts (jetgp.threads).

JetGP limits BLAS to the physical core count inside each model's optimize_hyperparameters and
predict, unless the user has set a thread variable or JETGP_BLAS_THREADS says otherwise, and restores
the previous setting afterwards. Run with: python -m pytest tests/test_threads.py
"""
import os
import sys
import threading
import warnings

import numpy as np
import pytest
from threadpoolctl import threadpool_info, threadpool_limits

warnings.filterwarnings("ignore")
from jetgp import threads  # noqa: E402

USER_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "JETGP_BLAS_THREADS")


def blas_threads():
    return [i["num_threads"] for i in threadpool_info() if i["user_api"] == "blas"]


@pytest.fixture
def clean_env(monkeypatch):
    for v in USER_VARS:
        monkeypatch.delenv(v, raising=False)
    return monkeypatch


def test_physical_cores_is_positive_or_unknown():
    n = threads.physical_cores()
    assert n is None or n >= 1


def test_default_is_physical_cores(clean_env):
    clean_env.setattr(threads, "_teams", 1)
    assert threads.blas_thread_limit() == threads.physical_cores()


SOME_CORES = """
import os
os.sched_setaffinity(0, {cpus})         # before any library starts its threads, as in a job on a cluster
import numpy as np
from threadpoolctl import threadpool_info
from jetgp import threads

{first}
assert threads.physical_cores() == {cores}, threads.physical_cores()
with threads.limit_blas_threads():
    inside = [i["num_threads"] for i in threadpool_info() if i["user_api"] == "blas"]
assert inside and all(n <= {cores} for n in inside), inside
"""


def _siblings():
    """The logical CPUs of each core this process may use."""
    if not hasattr(os, "sched_getaffinity"):
        pytest.skip("this system does not say which CPUs a process may use")
    cores = {}
    try:
        for cpu in sorted(os.sched_getaffinity(0)):
            with open(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list") as f:
                cores.setdefault(f.read().strip(), []).append(cpu)
    except OSError:
        pytest.skip("this system does not say which CPUs share a core")
    return list(cores.values())


@pytest.mark.parametrize("bind", ["false", "spread"])
@pytest.mark.parametrize("n, both", [(1, True), (2, False), (2, True)])
def test_a_job_with_some_of_the_cores_gets_no_more_threads(clean_env, tmp_path, n, both, bind):
    """``bind``: OpenMP ties the main thread to one core at its first use, which must not count as a job with one core."""
    from jetgp.kernel_funcs.kernel_funcs import _spawn       # a fresh process: the libraries start their threads once
    cores = _siblings()
    if len(cores) <= n:
        pytest.skip("needs a machine with more cores")
    cpus = {cpu for core in cores[:n] for cpu in (core if both else core[:1])}
    first = "try:\n    from jetgp.core import _core; _core.initialize(0)\nexcept ImportError:\n    pass"
    clean_env.setenv("OMP_PROC_BIND", bind)
    _spawn([sys.executable, "-c", SOME_CORES.format(cpus=cpus, cores=n, first=first)], str(tmp_path / "output.txt"))     # raises if the process fails


@pytest.mark.parametrize("hidden, psutils, expected", [((), None, 1), (("/sys/",), None, 1), (("/sys/", "/proc/cpuinfo"), 8, 2), (("/sys/", "/proc/cpuinfo"), None, None)])
def test_the_cores_are_counted_without_sys_or_psutil(monkeypatch, hidden, psutils, expected):
    """Both hardware threads of one core allowed. In a sandbox /sys can be missing, and psutil need not be installed; psutil knows the machine only."""
    core = next((c for c in _siblings() if len(c) == 2), None)
    if core is None:
        pytest.skip("needs two hardware threads per core")
    real = open

    def some_hidden(path, *args, **kwargs):
        if str(path).startswith(hidden):
            raise PermissionError(path)
        return real(path, *args, **kwargs)

    monkeypatch.setattr("builtins.open", some_hidden)
    monkeypatch.setitem(sys.modules, "psutil", psutils and type("psutil", (), {"cpu_count": staticmethod(lambda logical: psutils)}))
    monkeypatch.setattr(threads, "_allowed_cpus", lambda: set(core))
    assert threads.physical_cores.__wrapped__() == expected


TWO_TEAMS = """
import os
os.sched_setaffinity(0, {cpus})
from jetgp import threads

assert threads.blas_thread_limit() == (None if "OMP_NUM_THREADS" in os.environ else 4)      # BLAS alone, as with the older models
from jetgp.core.covariance import _core, _start
_start()
assert (_core.threads(), threads.blas_thread_limit()) == ({core}, {blas}), (_core.threads(), threads.blas_thread_limit())
os.environ["OPENBLAS_NUM_THREADS"] = "3"                    # a number for BLAS alone is exact
assert threads.blas_thread_limit() is None
"""


@pytest.mark.parametrize("both, users, core, blas", [(False, None, 2, 2), (True, None, 3, 4), (False, "4", 2, 2), (False, "1", 1, 1), (True, "4", 3, 4), (True, "3,2", 3, 3), (True, "8", 3, 4), (True, "many", 3, 4)])
def test_the_new_core_and_blas_share_the_cpus(clean_env, tmp_path, both, users, core, blas):
    """Four cores: with one hardware thread each there is no room for two teams of four, and with two a quarter of the CPUs stays free. ``users``: OMP_NUM_THREADS, the most a team gets."""
    pytest.importorskip("jetgp.core._core")
    from jetgp.kernel_funcs.kernel_funcs import _spawn
    cores = _siblings()
    if len(cores) < 4 or both and len(cores[0]) < 2:
        pytest.skip("needs a machine with more cores, or with two hardware threads per core")
    cpus = {cpu for core in cores[:4] for cpu in (core[:2] if both else core[:1])}
    if users:
        clean_env.setenv("OMP_NUM_THREADS", users)
    _spawn([sys.executable, "-c", TWO_TEAMS.format(cpus=cpus, core=core, blas=blas)], str(tmp_path / "output.txt"))


@pytest.mark.parametrize("cpus, each", [(8, 4), (16, 8), (None, 8)])
def test_the_cpus_are_shared_where_the_system_does_not_say_which_ones_are_allowed(monkeypatch, cpus, each):
    """As on macOS and Windows. Eight cores, with one hardware thread each or with two; or a machine that says nothing at all."""
    monkeypatch.setattr(threads, "_allowed_cpus", lambda: None)
    monkeypatch.setattr(threads, "physical_cores", lambda: 8)
    monkeypatch.setattr(os, "cpu_count", lambda: cpus)
    assert threads._threads_each.__wrapped__(2) == each and threads._threads_each.__wrapped__(1) == 8


@pytest.mark.parametrize("cores, cpus, core, blas", [(8, 16, 5, 8), (8, 8, 3, 4), (32, 64, 29, 32), (64, 64, 29, 32), (4, 8, 3, 4), (5, 5, 2, 3), (1, 1, 1, 1), (1, 2, 1, 1), (2, 2, 1, 1), (3, 3, 2, 2),
                                                     (2, 4, 2, 2), (4, 4, 2, 2), (3, 6, 3, 3), (6, 6, 3, 3)])
def test_some_cpus_are_left_to_other_programs(clean_env, cores, cpus, core, blas):
    """The two teams share the thread that calls: together they keep core + blas - 1 CPUs busy."""
    clean_env.setattr(threads, "_teams", 2)
    clean_env.setattr(threads, "_threads_each", threads._threads_each.__wrapped__)
    clean_env.setattr(threads, "physical_cores", lambda: cores)
    clean_env.setattr(threads, "_allowed_cpus", lambda: set(range(cpus)))
    assert (threads.core_threads.__wrapped__(), threads.blas_thread_limit()) == (core, blas)


OWN_NUMBER = """
import os
os.sched_setaffinity(0, {cpus})
from jetgp import threads
from jetgp.core.covariance import _core, _start
_start()
assert _core.threads() == {core}, _core.threads()
threads._blas_threads_now = None                            # asking BLAS takes a millisecond: once is enough
_start()
"""


@pytest.mark.parametrize("variables, core", [({"OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}, 1), ({"JETGP_BLAS_THREADS": "4"}, 1), ({"JETGP_BLAS_THREADS": "3"}, 1), ({"JETGP_BLAS_THREADS": "2"}, 2),
                                             ({"OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}, 2), ({"JETGP_BLAS_THREADS": "off"}, 1)])
def test_the_new_core_takes_what_the_users_number_for_blas_leaves(clean_env, tmp_path, variables, core):
    """Four cores with one hardware thread each. Job scripts often set all three variables to the number of cores. "off": BLAS starts a thread for every CPU."""
    pytest.importorskip("jetgp.core._core")
    from jetgp.kernel_funcs.kernel_funcs import _spawn
    cores = _siblings()
    if len(cores) < 4:
        pytest.skip("needs a machine with more cores")
    for name, value in variables.items():
        clean_env.setenv(name, value)
    _spawn([sys.executable, "-c", OWN_NUMBER.format(cpus={c[0] for c in cores[:4]}, core=core)], str(tmp_path / "output.txt"))


FEWER_CORES = """
import os
from jetgp import threads

os.sched_setaffinity(0, {two})
listdir = os.listdir
os.listdir = lambda path: listdir(path) + ["4194304"]       # a thread that has ended since: no process has this number
assert threads.physical_cores() == 2
os.listdir = listdir
pid = os.fork()
if pid == 0:                            # the child is given one core, and must not use its parent's count
    os.sched_setaffinity(0, {one})
    os._exit(threads.physical_cores())
assert os.waitpid(pid, 0)[1] == 1 << 8
"""


def test_the_count_survives_a_thread_that_ends_and_a_forked_child_counts_anew(clean_env, tmp_path):
    from jetgp.kernel_funcs.kernel_funcs import _spawn       # a fresh process: fork fails once another test has loaded pyoti
    cores = _siblings()
    if len(cores) <= 2:
        pytest.skip("needs a machine with more cores")
    _spawn([sys.executable, "-c", FEWER_CORES.format(two=set(cores[0] + cores[1]), one=set(cores[0]))], str(tmp_path / "output.txt"))


@pytest.mark.parametrize("value, expected", [("3", 3), ("off", None), ("0", None)])
def test_jetgp_variable(clean_env, value, expected):
    clean_env.setenv("JETGP_BLAS_THREADS", value)
    assert threads.blas_thread_limit() == expected


def test_invalid_jetgp_variable_is_ignored_with_warning(clean_env):
    clean_env.setenv("JETGP_BLAS_THREADS", "lots")
    with pytest.warns(UserWarning, match="JETGP_BLAS_THREADS"):
        assert threads.blas_thread_limit() is None


@pytest.mark.parametrize("var", ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"])
def test_user_thread_setting_is_respected(clean_env, var):
    clean_env.setattr(threads, "_teams", 1)
    clean_env.setenv(var, "5")
    assert threads.blas_thread_limit() is None


def test_limit_applies_inside_and_restores_after(clean_env):
    clean_env.setenv("JETGP_BLAS_THREADS", "2")
    before = blas_threads()
    with threads.limit_blas_threads():
        assert all(n == 2 for n in blas_threads())
    assert blas_threads() == before


def test_a_smaller_number_of_the_users_is_kept(clean_env):
    """Our limit is the most, not a number to reach: joblib and others give each of their jobs few threads. JETGP_BLAS_THREADS is exact (Performance_wren, Safety_Wren)."""
    clean_env.setattr(threads, "physical_cores", lambda: 3)
    clean_env.setattr(threads, "team_threads", lambda: 3)
    for users, ours in ((2, 2), (1, 1), (4, 3)):
        with threadpool_limits(limits=users, user_api="blas"):
            before = blas_threads()
            with threads.limit_blas_threads():
                assert blas_threads() == [min(ours, n) for n in before]
            assert blas_threads() == before
    clean_env.setenv("JETGP_BLAS_THREADS", "3")
    with threadpool_limits(limits=2, user_api="blas"):
        with threads.limit_blas_threads():
            assert all(n == 3 for n in blas_threads())
        assert all(n == 2 for n in blas_threads())


def test_threads_that_overlap_restore_the_users_setting(clean_env):
    """The setting belongs to the whole process: the first thread in applies the limit, the last one out restores."""
    clean_env.setenv("JETGP_BLAS_THREADS", "2")
    before = blas_threads()
    if all(n == 2 for n in before):
        pytest.skip("BLAS already has 2 threads: the limit would change nothing")
    first_is_in, second_is_in, first_is_out = (threading.Event() for _ in range(3))
    seen = {}

    def first():
        with threads.limit_blas_threads():
            first_is_in.set()
            second_is_in.wait(10)
        first_is_out.set()

    def second():
        first_is_in.wait(10)
        with threads.limit_blas_threads():
            second_is_in.set()
            first_is_out.wait(10)
            seen["second, alone inside"] = blas_threads()

    both = [threading.Thread(target=first), threading.Thread(target=second)]
    for t in both:
        t.start()
    for t in both:
        t.join()
    after = blas_threads()
    for info, n in zip([i for i in threadpool_info() if i["user_api"] == "blas"], before):
        if info["num_threads"] != n:        # leave the other tests as they were
            threadpool_limits(limits=n, user_api="blas")
    assert all(n == 2 for n in seen["second, alone inside"])
    assert after == before


def test_an_error_inside_restores_and_calls_can_be_nested(clean_env):
    clean_env.setenv("JETGP_BLAS_THREADS", "2")
    before = blas_threads()
    with pytest.raises(RuntimeError, match="inside"):
        with threads.limit_blas_threads():
            with threads.limit_blas_threads():
                pass
            assert all(n == 2 for n in blas_threads())
            raise RuntimeError("inside")
    assert blas_threads() == before


@pytest.mark.parametrize("exact", [True, False])
def test_after_a_ctrl_c_at_any_step_the_next_call_restores(clean_env, exact):
    """Entering and leaving, interrupted before every bytecode in turn; a lock left taken must not hang the next call either."""
    if exact:
        clean_env.setenv("JETGP_BLAS_THREADS", "2")
    else:
        clean_env.setattr(threads, "team_threads", lambda: 2)
    clean_env.setattr(threads, "_PATIENCE", 0.01, raising=False)

    def enter_and_leave():
        with threads.limit_blas_threads():
            pass

    def interrupted_at(step):
        """Where the call was interrupted, or None if it has fewer steps."""
        left, where, tracing = step, None, sys.gettrace()

        def trace(frame, event, arg):
            nonlocal left, where
            frame.f_trace_opcodes = True
            if event == "opcode":
                if left == 0:
                    where = f"step {step}, {frame.f_code.co_name}, line {frame.f_lineno}"
                    sys.settrace(None)
                    left = -1
                    raise KeyboardInterrupt
                left -= 1
            return trace
        try:
            sys.settrace(trace)
            enter_and_leave()
        except KeyboardInterrupt:
            pass
        finally:
            sys.settrace(tracing)
        return where

    enter_and_leave()                       # the first call also looks for the BLAS libraries
    before, step = blas_threads(), 0
    if all(n == 2 for n in before):
        pytest.skip("BLAS already has 2 threads: the limit would change nothing")
    try:
        while True:
            where = interrupted_at(step)
            if where is None:
                break
            enter_and_leave()
            assert blas_threads() == before, where
            step += 1
    finally:
        threadpool_limits(limits=max(before), user_api="blas")
    assert step > 100


def test_more_threads_than_the_library_takes(clean_env):
    """OpenBLAS stops at a number of its own: that is still ours, not the user's choice (Performance_wren)."""
    clean_env.setenv("JETGP_BLAS_THREADS", "100000")
    with threadpool_limits(limits=2, user_api="blas"):
        with threads.limit_blas_threads():
            assert all(2 < n < 100000 for n in blas_threads())
        assert all(n == 2 for n in blas_threads())


def test_what_an_interrupted_call_left_is_told_from_the_users_choice(clean_env):
    """A Ctrl-C while leaving, under the user's own limit, which ends just after: the next call must not bring that limit back (Safety_Wren)."""
    clean_env.setattr(threads, "team_threads", lambda: 2)
    before = blas_threads()
    if min(before) < 3:
        pytest.skip("our limit would be the number that BLAS has anyway: then nothing tells them apart")
    try:
        for users in (1, 4):
            with threadpool_limits(limits=users, user_api="blas"):
                threads._saved = [(library, users, min(2, users)) for library in threads._libraries()]
                for library, _, ours in threads._saved:
                    library.set_num_threads(ours)                   # as it was when the call was interrupted
            with threads.limit_blas_threads():
                assert blas_threads() == [min(2, n) for n in before]
            assert blas_threads() == before
    finally:
        threads._saved = None
        threadpool_limits(limits=max(before), user_api="blas")


FORK = """
import os
import scipy.linalg
from threadpoolctl import threadpool_info
from jetgp import threads

def blas_threads():
    return [i["num_threads"] for i in threadpool_info() if i["user_api"] == "blas"]

def while_a_thread_is_changing_the_limit():
    with threads._changing:             # the thread that holds it does not exist in the child
        return in_a_child(lambda: threads._changing.acquire(timeout=5))

def inside_the_limit():
    limit = threads.limit_blas_threads()
    def leaves_and_comes_back():
        limit.__exit__(None, None, None)
        restored = blas_threads() == before
        with threads.limit_blas_threads():
            limited = blas_threads() == [2] * len(before)
        return restored and limited and blas_threads() == before
    with limit:
        return in_a_child(leaves_and_comes_back)

def in_a_child(check):
    pid = os.fork()
    if pid == 0:
        os._exit(0 if check() else 1)
    return os.waitpid(pid, 0)[1] == 0

before = blas_threads()
assert {case}()
assert blas_threads() == before
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
@pytest.mark.parametrize("case", ["while_a_thread_is_changing_the_limit", "inside_the_limit"])
def test_a_forked_child(clean_env, case, tmp_path):
    from jetgp.kernel_funcs.kernel_funcs import _spawn       # a fresh process: fork fails once another test has loaded pyoti
    clean_env.setenv("JETGP_BLAS_THREADS", "2")
    _spawn([sys.executable, "-c", FORK.format(case=case)], str(tmp_path / "output.txt"))     # raises if the process fails


def test_model_methods_run_under_the_limit(clean_env):
    from jetgp.full_degp.degp import degp

    clean_env.setenv("JETGP_BLAS_THREADS", "2")
    rng = np.random.default_rng(0)
    X = rng.random((6, 2))
    y = np.sin(3 * X[:, 0]) + X[:, 1] ** 2
    g = np.column_stack([3 * np.cos(3 * X[:, 0]), 2 * X[:, 1]])
    model = degp(X, [y.reshape(-1, 1), g[:, :1], g[:, 1:]], n_order=1, n_bases=2,
                 der_indices=[[[[1, 1]], [[2, 1]]]], normalize=True, kernel="SE", kernel_type="anisotropic")
    seen = {}

    def fake_optimize(*args, **kwargs):
        seen["threads"] = blas_threads()
        return np.array([0.5 * (lo + hi) for lo, hi in model.bounds])

    clean_env.setattr(model.optimizer, "optimize_hyperparameters", fake_optimize)
    before = blas_threads()
    model.optimize_hyperparameters()
    assert all(n == 2 for n in seen["threads"])
    assert blas_threads() == before
