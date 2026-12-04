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
so code outside JetGP is unaffected.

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
import warnings

_USER_THREAD_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
_controller = None  # cached threadpoolctl.ThreadpoolController (creating one costs ~0.6 ms)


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


def limit_blas_threads():
    """Context manager applying blas_thread_limit() to BLAS libraries; a no-op if it is None."""
    global _controller
    n = blas_thread_limit()
    if n is None:
        return contextlib.nullcontext()
    try:
        if _controller is None:
            from threadpoolctl import ThreadpoolController
            _controller = ThreadpoolController()
        return _controller.limit(limits=n, user_api="blas")
    except Exception:  # threadpoolctl missing or unable to inspect the BLAS library
        return contextlib.nullcontext()


def blas_limited(method):
    """Decorator: run ``method`` inside limit_blas_threads()."""
    @functools.wraps(method)
    def wrapper(*args, **kwargs):
        with limit_blas_threads():
            return method(*args, **kwargs)
    return wrapper
