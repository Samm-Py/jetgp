"""
Limit BLAS threads to the number of physical cores while JetGP trains and predicts.

OpenBLAS starts one thread per logical CPU, which on CPUs with simultaneous
multithreading means two threads per core. For JetGP's dense linear algebra
(Cholesky factorisation, triangular solves, inverses) that is slower than one
thread per physical core: on an 8-core / 16-thread laptop, training a
30-input first-order DEGP was 1.21-1.39x faster with 8 BLAS threads than with
16, across 10 to 100 training points, with identical results. PyTorch already
defaults to the physical core count.

The limit applies only inside the decorated JetGP methods (training and ``predict`` of each
model, and the scores of active learning) and the previous setting is restored afterwards,
so code outside JetGP is unaffected. The setting belongs to the whole process: when
several threads are inside such methods at the same time, the first one in applies the
limit and the last one out restores the setting.

Control it with the ``JETGP_BLAS_THREADS`` environment variable:

- unset (default): limit to at most the number of physical cores this process may use (on a cluster,
  those the job was given; fewer if ``jetgp.core`` needs some of them, see :func:`team_threads`).
  If the user has set ``OPENBLAS_NUM_THREADS`` or ``MKL_NUM_THREADS``, JetGP leaves BLAS threads
  alone. With ``OMP_NUM_THREADS`` it does so too, unless ``jetgp.core`` is in use: then the number
  is the most that each of the two gets. A smaller number set in the program, with
  threadpoolctl for example, is kept;
- a positive integer: use exactly that many BLAS threads;
- ``off`` (or ``0``): never change BLAS threads.

If threadpoolctl is not installed, or the number of physical cores cannot be
determined, JetGP leaves BLAS threads alone.
"""
import contextlib
import functools
import os
import threading
import warnings
import weakref

_BLAS_THREAD_VARS = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
_controller = None  # cached threadpoolctl.ThreadpoolController (creating one costs ~0.6 ms)
_changing = threading.Lock()  # guards the two names below; take it with _lock()
_PATIENCE = 1.0  # seconds to wait for it: it is needed for microseconds
_inside = weakref.WeakSet()  # the calls inside limit_blas_threads() now, over all threads
_teams = 1  # of threads: BLAS's, and those of jetgp.core once it is imported
_saved = None  # (library, the user's number, ours) of each, from before the first of them came in until the users' are restored


class _Call:
    """One call inside limit_blas_threads(). One that a Ctrl-C kept from leaving goes with its last reference, and does not count for ever."""


def _after_fork():
    """In a forked child: another thread of the parent may have held the lock or been inside, and is gone; and the cores are counted anew."""
    global _changing, _inside
    _changing, _inside = threading.Lock(), weakref.WeakSet()
    physical_cores.cache_clear()  # a child can be given fewer cores than its parent
    _threads_each.cache_clear()
    core_threads.cache_clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def _allowed_cpus():
    """
    The logical CPUs this process may use, or None where the system does not say (macOS, Windows).

    All threads are asked: OpenMP can tie each of its threads, the main one included, to one core (``OMP_PROC_BIND``).
    """
    cpus = set()
    try:
        for thread in os.listdir("/proc/self/task"):
            try:
                cpus |= os.sched_getaffinity(int(thread))
            except ProcessLookupError:  # it has ended since
                pass
    except (AttributeError, OSError):
        return None
    return cpus or None


def _cores_from_sys(cpus):
    """The cores of these logical CPUs: those of one core all name the same siblings."""
    cores = set()
    for cpu in cpus:
        with open(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list") as f:
            cores.add(f.read().strip())
    if "" in cores:
        raise LookupError("a CPU without siblings, not even itself")
    return cores


def _cores_from_cpuinfo(cpus):
    """The same from /proc/cpuinfo, which has a block for every logical CPU: the numbers of its processor and of its core."""
    with open("/proc/cpuinfo") as f:
        blocks = [dict(map(str.strip, line.split(":", 1)) for line in block.splitlines() if ":" in line) for block in f.read().split("\n\n")]
    cores = {int(b["processor"]): (b["physical id"], b["core id"]) for b in blocks if "processor" in b}
    return {cores[cpu] for cpu in cpus}


@functools.lru_cache(maxsize=1)
def physical_cores():
    """
    Number of physical CPU cores this process may use, or None if it cannot be determined.

    That can be fewer than the machine has: a job on a cluster often gets some of them only.
    """
    allowed = _allowed_cpus()
    for cores_of in (_cores_from_sys, _cores_from_cpuinfo) if allowed else ():
        try:
            return len(cores_of(allowed))
        except (OSError, LookupError, ValueError):  # not there, for example in a sandbox, or without the cores
            pass
    try:
        import psutil
        n = psutil.cpu_count(logical=False)
    except Exception:
        return None
    return min(n, len(allowed)) if n and allowed else n or None


def share_with_blas():
    """``jetgp.core`` calls this when it is imported: from then on there are two teams of threads (:func:`team_threads`)."""
    global _teams
    _teams = 2


def _cpus():
    """How many logical CPUs this process may use. The system may not say which: then all of them."""
    return len(_allowed_cpus() or ()) or os.cpu_count()


@functools.lru_cache(maxsize=2)
def _threads_each(teams):
    cores, cpus = physical_cores(), _cpus()
    return min(cores, (cpus + teams - 1) // teams) if cores and cpus else cores


def _users_threads():
    """The number in ``OMP_NUM_THREADS`` (the first one of a list, which is the one for us), or None."""
    first = os.environ.get("OMP_NUM_THREADS", "").split(",")[0].strip()
    return int(first) if first.isdecimal() and int(first) > 0 else None


def team_threads():
    """
    One thread per physical core or, if there is no room for two such teams, half of the CPUs for each. None if the cores cannot be determined.

    ``jetgp.core`` has threads of its own beside BLAS's. They take turns, but a team keeps spinning for a while after its work. With two hardware threads per core
    both fit. With one, as on many clusters, they block each other: a training step on 40 points took 190 ms on 8 cores, and 0.9 ms with 4 threads each.

    ``OMP_NUM_THREADS`` is the most a team gets: on a cluster it is often the number of cores of the job, which has to do for both.

    This is BLAS's number. ``jetgp.core`` can get fewer: :func:`core_threads`.
    """
    return min((n for n in (_users_threads(), _threads_each(_teams)) if n), default=None)


@functools.lru_cache(maxsize=1)  # asked before every covariance, but Kokkos starts only once
def core_threads():
    """
    The number of threads for ``jetgp.core``: as BLAS's, or fewer, so that the two teams together leave a quarter of the CPUs (at most 4) to other programs.

    A step waits for its last thread, and a spinning thread does not make way. With every CPU taken, one other busy program can be enough to make training many
    times slower: next to 4 of them, a step on 40 points took 80 ms on a laptop with 8 cores, and 1.1 ms with 5 threads here and BLAS's 8. BLAS keeps its number,
    also one that you chose: on big problems it does most of the work. None if the cores cannot be determined.
    """
    most, cpus, blas = team_threads(), _cpus(), blas_thread_limit() or _blas_threads_now()
    if not (most and cpus and blas):
        return most
    return max(1, min(most, cpus - min(4, cpus // 4) - blas + 1))       # + 1: the thread that calls is in both teams


def _blas_threads_now():
    """The number BLAS has when JetGP leaves it alone, or None if threadpoolctl cannot tell."""
    try:
        from threadpoolctl import threadpool_info
        return max((library["num_threads"] for library in threadpool_info() if library["user_api"] == "blas"), default=None)
    except Exception:
        return None


def blas_thread_limit():
    """The BLAS thread count JetGP will apply, or None if it leaves BLAS threads alone."""
    setting = os.environ.get("JETGP_BLAS_THREADS", "").strip().lower()
    if setting in ("off", "0", "false", "none"):
        return None
    if setting:
        try:
            n = int(setting)
            if n > 0:
                return n
        except ValueError:
            pass
        warnings.warn(f"Ignoring JETGP_BLAS_THREADS={setting!r}: expected a positive integer or 'off'.")
        return None
    if any(os.environ.get(v) for v in _BLAS_THREAD_VARS) or (os.environ.get("OMP_NUM_THREADS") and _teams == 1):
        return None
    return team_threads()


def _libraries():
    """threadpoolctl's objects for the BLAS libraries that say how many threads they have; none if that is not possible."""
    global _controller
    try:
        if _controller is None:
            from threadpoolctl import ThreadpoolController
            _controller = ThreadpoolController()
        return [library for library in _controller.lib_controllers if library.user_api == "blas" and library.num_threads]
    except Exception:  # threadpoolctl missing or unable to inspect the BLAS library
        return []


def _restore():
    """Give the libraries the user's numbers back. One that no longer has ours has been given another since, and keeps it."""
    for library, users, ours in _saved or ():
        if library.num_threads == ours:
            library.set_num_threads(users)


def _lock():
    """Take the lock and return it. A Ctrl-C that comes just as it is given back leaves it taken: then a new one replaces it."""
    global _changing
    while True:
        lock = _changing
        if lock.acquire(timeout=_PATIENCE):
            return lock
        if _changing is lock:
            _changing = threading.Lock()


@contextlib.contextmanager
def _limited(n, exact):
    """
    The first call in applies the limit, the last one out restores the user's setting (if each did both, one that
    came in during another would take the limit for the user's setting, and leave it behind).

    A Ctrl-C can come between any two steps. So the setting is saved before it is changed and forgotten after it is
    restored: what an interrupted call left undone, the next one does.
    """
    global _saved
    call = _Call()
    try:
        lock = _lock()
        try:
            _inside.add(call)
            if len(_inside) == 1:
                _restore()                      # an interrupted call may have left its limit behind
                _saved = [(library, library.num_threads, n if exact else min(n, library.num_threads)) for library in _libraries()]
                for library, _, ours in _saved:
                    library.set_num_threads(ours)
                _saved = [(library, users, library.num_threads) for library, users, _ in _saved]    # a library can take fewer than it is asked for
        finally:
            lock.release()
        yield
    finally:
        lock = _lock()
        try:
            _inside.discard(call)
            if not _inside and _saved is not None:
                _restore()
                _saved = None
        finally:
            lock.release()


def limit_blas_threads():
    """Context manager applying blas_thread_limit() to BLAS libraries; a no-op if it is None."""
    n = blas_thread_limit()
    return contextlib.nullcontext() if n is None else _limited(n, exact=bool(os.environ.get("JETGP_BLAS_THREADS", "").strip()))


def blas_limited(method):
    """Decorator: run ``method`` inside limit_blas_threads()."""
    @functools.wraps(method)
    def wrapper(*args, **kwargs):
        with limit_blas_threads():
            return method(*args, **kwargs)
    return wrapper
