"""Auto-compiling a missing pyoti static module must not depend on fork().

Importing pyoti reserves tens of GB of virtual memory. Under Linux's default overcommit heuristic,
fork() from such a process fails with ENOMEM on machines with less RAM + swap than that, so the
auto-compile in get_oti_module (which started cmake, make and gcc through subprocess) always fell
back to the much slower pyoti.sparse there. The build steps now start through _spawn
(os.posix_spawn), and the Cython step runs in a fresh interpreter that never imports pyoti.

pyoti.core is imported below so every test runs in the same state as a real auto-compile.
Run with: python -m pytest tests/test_oti_autocompile.py
"""
import os
import sys

import pytest

import pyoti.core  # noqa: F401
from jetgp.kernel_funcs.kernel_funcs import _spawn

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_spawn_runs_command_and_logs_both_streams(tmp_path):
    log = tmp_path / "build.log"
    _spawn([sys.executable, "-c", "import sys; print('to-stdout'); print('to-stderr', file=sys.stderr)"],
           str(log))
    text = log.read_text()
    assert "to-stdout" in text and "to-stderr" in text


def test_spawn_raises_with_log_tail_on_failure(tmp_path):
    log = tmp_path / "build.log"
    with pytest.raises(RuntimeError, match="exit code 3") as excinfo:
        _spawn([sys.executable, "-c", "print('boom'); raise SystemExit(3)"], str(log))
    assert "boom" in str(excinfo.value)


def test_spawn_reports_missing_executable(tmp_path):
    with pytest.raises(RuntimeError, match="not found on PATH"):
        _spawn(["no-such-build-tool-xyz"], str(tmp_path / "build.log"))


def test_build_static_child_never_imports_pyoti(tmp_path):
    """`python -m jetgp.build_static ... --output-base DIR` must not load pyoti (or distutils
    cannot fork gcc). A nonexistent otilib path makes it stop before compiling anything."""
    log = tmp_path / "build.log"
    script = (
        "import runpy, sys\n"
        "sys.argv = ['build_static', 'm5n2', '/nonexistent-otilib', '--output-base', '/tmp']\n"
        "try:\n"
        "    runpy.run_module('jetgp.build_static', run_name='__main__')\n"
        "except RuntimeError as e:\n"
        "    print('stopped:', e)\n"
        "print('pyoti loaded:', any(m == 'pyoti' or m.startswith('pyoti.') for m in sys.modules))\n"
    )
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in (REPO_ROOT, os.environ.get("PYTHONPATH")) if p))
    _spawn([sys.executable, "-c", script], str(log), env=env)
    text = log.read_text()
    assert "Cython source not found" in text
    assert "pyoti loaded: False" in text
