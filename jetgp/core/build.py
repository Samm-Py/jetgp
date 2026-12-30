"""
Compile the C++ part of :mod:`jetgp.core`: ``python -m jetgp.core.build``.

The first build downloads pinned versions of Kokkos and Sparrow and compiles Kokkos; later ones only compile what changed. It needs CMake 3.24 or
later and a C++20 compiler (GCC 10.4 or later); set ``CXX`` to choose one. Further arguments go to CMake, for example ``-DJETGP_NATIVE=OFF``.

For an NVIDIA GPU (GCC 11 or later): put CUDA's ``bin`` on the path, set ``NVCC_WRAPPER_DEFAULT_COMPILER`` to the C++ compiler and ``CXX`` to Kokkos's
``bin/nvcc_wrapper`` (after a first build, in ``jetgp/core/cpp/build/_deps/kokkos-src``), and add ``-DKokkos_ENABLE_CUDA=ON`` and the card's
``-DKokkos_ARCH_...=ON``; use a build folder of its own (``build(folder=...)``).
"""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def find_compiler():
    """``$CXX``, or the first g++ on the path that is new enough for Kokkos."""
    if os.environ.get("CXX"):
        return os.environ["CXX"]
    for name in ["g++"] + [f"g++-{v}" for v in range(16, 9, -1)]:
        path = shutil.which(name)
        if path is None:
            continue
        version = subprocess.run([path, "-dumpfullversion"], capture_output=True, text=True).stdout
        if tuple(int(v) for v in re.findall(r"\d+", version)[:2]) >= (10, 4):
            return path
    raise SystemExit("No C++20 compiler found: install GCC 10.4 or later, or set CXX.")


def build(cmake_args=(), folder=None, jobs=None):
    """Configure and compile in ``folder`` (default ``jetgp/core/cpp/build``); the module lands beside this file."""
    folder = Path(folder) if folder else HERE / "cpp" / "build"
    configure = ["cmake", "-S", str(HERE / "cpp"), "-B", str(folder), f"-DPython_EXECUTABLE={sys.executable}"]
    if not any(a.startswith("-DCMAKE_CXX_COMPILER=") for a in cmake_args):
        configure.append(f"-DCMAKE_CXX_COMPILER={find_compiler()}")
    try:
        import pybind11
        configure.append(f"-Dpybind11_DIR={pybind11.get_cmake_dir()}")
    except ImportError:
        pass                                            # CMake downloads it
    subprocess.run(configure + list(cmake_args), check=True)
    subprocess.run(["cmake", "--build", str(folder), "--parallel", str(jobs or max(1, (os.cpu_count() or 2) // 2))], check=True)


if __name__ == "__main__":
    build(sys.argv[1:])
