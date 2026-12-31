"""
Limit BLAS threads to the number of physical cores while JetGP trains and predicts.

OpenBLAS starts one thread per logical CPU, which on CPUs with simultaneous
multithreading means two threads per core. For JetGP's dense linear algebra
(Cholesky factorisation, triangular solves, inverses) that is slower than one
thread per physical core: on an 8-core / 16-thread laptop, training a
30-input first-order DEGP was 1.21-1.39x faster with 8 BLAS threads than with
16, across 10 to 100 training points, with identical results. PyTorch already
defaults to the physical core count.

The limit applies only inside the decorated JetGP methods (``optimize_hyperparameters``
and ``predict`` of each model) and the previous setting is restored afterwards,
so code outside JetGP is unaffected. The setting belongs to the whole process: when
several threads are inside such methods at the same time, the first one in applies the
limit and the last one out restores the setting.

Control it with the ``JETGP_BLAS_THREADS`` environment variable:

- unset (default): limit to the number of physical cores, unless the user has set
  ``OPENBLAS_NUM_THREADS``, ``OMP_NUM_THREADS`` or ``MKL_NUM_THREADS``, in which
  case JetGP leaves BLAS threads alone;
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

_USER_THREAD_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
_controller = None  # cached threadpoolctl.ThreadpoolController (creating one costs ~0.6 ms)
_changing = threading.Lock()  # guards the three names around it
_inside = 0  # how many calls are inside limit_blas_threads() now, over all threads
_applied = None  # the limit they share; leaving it restores the user's setting


def _after_fork():
    """In a forked child: another thread of the parent may have held the lock or been inside, and is gone."""
    global _changing, _inside
    _changing, _inside = threading.Lock(), 0


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


@functools.lru_cache(maxsize=1)
def physical_cores():
    """Number of physical CPU cores, or None if it cannot be determined."""
    try:
        import psutil
        n = psutil.cpu_count(logical=False)
        if n:
            return int(n)
    except Exception:
        pass
    try:  # Linux / WSL: count distinct (physical id, core id) pairs
        cores, phys, core = set(), None, None
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("physical id"):
                    phys = line.split(":", 1)[1].strip()
                elif line.startswith("core id"):
                    core = line.split(":", 1)[1].strip()
                elif not line.strip():
                    if core is not None:
                        cores.add((phys, core))
                    phys = core = None
        if core is not None:
            cores.add((phys, core))
        return len(cores) or None
    except OSError:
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
    if any(os.environ.get(v) for v in _USER_THREAD_VARS):
        return None
    return physical_cores()


def _apply(n):
    """Limit BLAS to n threads now; leaving the returned context manager restores the setting."""
    global _controller
    try:
        if _controller is None:
            from threadpoolctl import ThreadpoolController
            _controller = ThreadpoolController()
        return _controller.limit(limits=n, user_api="blas")
    except Exception:  # threadpoolctl missing or unable to inspect the BLAS library
        return contextlib.nullcontext()


@contextlib.contextmanager
def _limited(n):
    """The first call in applies the limit, the last one out restores the user's setting (if each did both, one that
    came in during another would take the limit for the user's setting, and leave it behind)."""
    global _inside, _applied
    with _changing:
        if _inside == 0:
            _applied = _apply(n)
        _inside += 1
    try:
        yield
    finally:
        with _changing:
            _inside = max(_inside - 1, 0)  # 0 already in a child forked in here
            if _inside == 0:
                _applied.__exit__(None, None, None)


def limit_blas_threads():
    """Context manager applying blas_thread_limit() to BLAS libraries; a no-op if it is None."""
    n = blas_thread_limit()
    return contextlib.nullcontext() if n is None else _limited(n)


def blas_limited(method):
    """Decorator: run ``method`` inside limit_blas_threads()."""
    @functools.wraps(method)
    def wrapper(*args, **kwargs):
        with limit_blas_threads():
            return method(*args, **kwargs)
    return wrapper
