import numpy as np
import jetgp.utils
from line_profiler import profile
import importlib
import shutil
import subprocess
import sys
import os
import warnings


def get_oti_module(n_bases, n_order, auto_compile=True, otilib_path=None, use_sparse=False):
    """
    Dynamically import the correct PyOTI static library.
    If the module doesn't exist and auto_compile=True, attempts to compile it.
    Falls back to pyoti.sparse if compilation fails or is disabled.

    Parameters
    ----------
    n_bases : int
        Number of bases (dimension of the input space).
    n_order : int
        Derivative order for the GP. The OTI order will be 2*n_order.
    auto_compile : bool, optional (default=False)
        If True, attempt to compile missing modules automatically.
        Requires jetgp.cmod_writer and jetgp.build_static to be available.
    otilib_path : str, optional
        Path to otilib-master directory. If None, attempts auto-detection.

    -------
    module
        The appropriate pyoti.static.onummXnY module, or pyoti.sparse as fallback.
    """
    if n_order == 0:
        module_name = "pyoti.real"
        return importlib.import_module(module_name)

    oti_order = 2 * n_order
    module_name = f"pyoti.static.onumm{n_bases}n{oti_order}"
    if use_sparse:
        return importlib.import_module("pyoti.sparse")
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError:
        if not auto_compile:
            warnings.warn(
                f"PyOTI static module '{module_name}' not found. "
                f"Falling back to pyoti.sparse which is significantly slower.\n"
                f"For better performance, compile the static module manually:\n"
                f"  1. cd /path/to/otilib-master/build\n"
                f"  2. cmake ..\n"
                f"  3. make m{n_bases}n{oti_order} -j8\n"
                f"  4. python build_static.py m{n_bases}n{oti_order}",
                UserWarning
            )
            return importlib.import_module("pyoti.sparse")

        # Check if auto-compile tools are available
        try:
            from jetgp.cmod_writer import writer
            from jetgp.build_static import build_module
        except ImportError:
            warnings.warn(
                f"PyOTI static module '{module_name}' not found and auto-compile "
                f"tools (jetgp.cmod_writer, jetgp.build_static) are not available.\n"
                f"Falling back to pyoti.sparse which is significantly slower.\n"
                f"For better performance, compile the static module manually:\n"
                f"  1. cd /path/to/otilib-master/build\n"
                f"  2. cmake ..\n"
                f"  3. make m{n_bases}n{oti_order} -j8\n"
                f"  4. python build_static.py m{n_bases}n{oti_order}",
                UserWarning
            )
            return importlib.import_module("pyoti.sparse")

        print(f"Module '{module_name}' not found. Attempting to compile...")

        try:
            _compile_oti_module(n_bases, oti_order, otilib_path)

            # Clear import caches and retry
            importlib.invalidate_caches()

            return importlib.import_module(module_name)
        except Exception as e:
            warnings.warn(
                f"Failed to compile PyOTI static module '{module_name}': {e}\n"
                f"Falling back to pyoti.sparse which is significantly slower.\n"
                f"For better performance, compile the static module manually:\n"
                f"  1. cd /path/to/otilib-master/build\n"
                f"  2. cmake ..\n"
                f"  3. make m{n_bases}n{oti_order} -j8\n"
                f"  4. python build_static.py m{n_bases}n{oti_order}",
                UserWarning
            )
            return importlib.import_module("pyoti.sparse")


def _get_otilib_path(otilib_path=None):
    """
    Auto-detect otilib path from the installed pyoti package location.

    Parameters
    ----------
    otilib_path : str, optional
        Override path to otilib-master directory.

    Returns
    -------
    otilib_path : str
        Path to otilib-master directory.
    """
    # Use explicit argument if provided
    if otilib_path is not None:
        if not os.path.isdir(otilib_path):
            raise RuntimeError(f"otilib path does not exist: {otilib_path}")
        return otilib_path

    # Check environment variable
    otilib_path = os.environ.get('OTILIB_PATH')
    if otilib_path is not None:
        if not os.path.isdir(otilib_path):
            raise RuntimeError(f"OTILIB_PATH does not exist: {otilib_path}")
        return otilib_path

    # Check config file written by setup_otilib
    from pathlib import Path
    config_file = Path.home() / ".config" / "jetgp" / "otilib_path"
    if config_file.exists():
        candidate = config_file.read_text().strip()
        if os.path.isdir(candidate):
            return candidate

    # Auto-detect from installed pyoti
    try:
        import pyoti

        # Get the pyoti package location
        if hasattr(pyoti, '__path__'):
            pyoti_install_path = pyoti.__path__[0]
        elif hasattr(pyoti, '__file__'):
            pyoti_install_path = os.path.dirname(pyoti.__file__)
        else:
            raise AttributeError("Cannot determine pyoti installation path")

        # Navigate up from pyoti to find otilib root
        # Typical structure: otilib-master/src/python/pyoti/pyoti/__init__.py
        current = pyoti_install_path
        for _ in range(6):  # Navigate up to 6 levels
            parent = os.path.dirname(current)

            # Check if this looks like otilib root
            # Must have BOTH CMakeLists.txt AND src/ directory (not just build dir)
            potential_cmake = os.path.join(parent, 'CMakeLists.txt')
            potential_src = os.path.join(parent, 'src')
            potential_include = os.path.join(parent, 'include')

            if (os.path.isfile(potential_cmake) and
                os.path.isdir(potential_src) and
                    os.path.isdir(potential_include)):
                otilib_path = parent
                break

            current = parent

    except ImportError:
        pass

    # Final validation
    if otilib_path is None:
        raise RuntimeError(
            "Could not auto-detect otilib path. Please either:\n"
            "  1. Set the OTILIB_PATH environment variable\n"
            "  2. Pass otilib_path explicitly to get_oti_module()\n"
            "  3. Ensure pyoti is installed from the otilib source tree"
        )

    if not os.path.isdir(otilib_path):
        raise RuntimeError(f"otilib path does not exist: {otilib_path}")

    return otilib_path


def _compile_oti_module(n_bases, oti_order, otilib_path=None):
    """
    Compile a PyOTI static module.

    Parameters
    ----------
    n_bases : int
        Number of bases.
    oti_order : int
        OTI order (already multiplied by 2).
    otilib_path : str, optional
        Path to otilib-master directory.
    """
    # Auto-detect path
    otilib_path = _get_otilib_path(otilib_path)

    build_dir = os.path.join(otilib_path, 'build')
    module_target = f"m{n_bases}n{oti_order}"
    os.makedirs(build_dir, exist_ok=True)
    log_dir = os.path.join(build_dir, 'build_logs')
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"autocompile_{module_target}.log")
    open(log_path, 'w').close()

    print(f"Compiling OTI module: {module_target}")
    print(f"  otilib_path: {otilib_path}")
    print(f"  build_dir: {build_dir}")
    print(f"  log: {log_path}")

    # Step 1: Generate C code using cmod_writer (from jetgp). Runs in this
    # process; it needs pyoti.core but starts no child processes.
    print(f"Step 1/4: Generating C code for m={n_bases}, n={oti_order}...")
    _run_cmod_writer(n_bases, oti_order, otilib_path)

    # Steps 2-4 start child processes through _spawn (see its docstring for why
    # not subprocess).
    print("Step 2/4: Running cmake...")
    _run_cmake(build_dir, log_path)

    print(f"Step 3/4: Compiling {module_target}...")
    _run_make(build_dir, module_target, log_path)

    print(f"Step 4/4: Building Python module...")
    _run_build_static(build_dir, module_target, otilib_path, log_path)

    print(f"Successfully compiled {module_target}")


def _spawn(argv, log_path, env=None):
    """
    Run a command to completion, appending its stdout and stderr to log_path.

    Uses os.posix_spawn rather than subprocess. Importing pyoti reserves tens of
    GB of virtual memory; under Linux's default overcommit heuristic, fork()
    from such a process fails with ENOMEM on machines with less RAM + swap than
    that, and subprocess on Python < 3.10 forks. posix_spawn starts the child
    without duplicating the parent's address space, so it is unaffected.

    Raises RuntimeError with the tail of the log if the command fails.
    """
    exe = argv[0] if os.path.isabs(argv[0]) else shutil.which(argv[0])
    if exe is None:
        raise RuntimeError(f"'{argv[0]}' not found on PATH")
    env = dict(os.environ) if env is None else env

    if hasattr(os, 'posix_spawn'):
        file_actions = [
            (os.POSIX_SPAWN_OPEN, 0, os.devnull, os.O_RDONLY, 0),
            (os.POSIX_SPAWN_OPEN, 1, log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644),
            (os.POSIX_SPAWN_DUP2, 1, 2),
        ]
        pid = os.posix_spawn(exe, [exe] + list(argv[1:]), env, file_actions=file_actions)
        _, status = os.waitpid(pid, 0)
        code = os.WEXITSTATUS(status) if os.WIFEXITED(status) else -os.WTERMSIG(status)
    else:
        with open(log_path, 'a') as log:
            code = subprocess.run([exe] + list(argv[1:]), stdin=subprocess.DEVNULL,
                                  stdout=log, stderr=subprocess.STDOUT, env=env).returncode

    if code != 0:
        with open(log_path, errors='replace') as log:
            tail = ''.join(log.readlines()[-20:])
        raise RuntimeError(
            f"'{' '.join(argv)}' failed with exit code {code}. "
            f"Last lines of {log_path}:\n{tail}"
        )


def _run_cmod_writer(n_bases, oti_order, otilib_path):
    """Generate C code using cmod_writer from jetgp."""
    from jetgp.cmod_writer import writer

    w = writer(nbases=n_bases, order=oti_order)
    w.write_files(base_dir=otilib_path)


def _run_cmake(build_dir, log_path):
    """Configure the otilib build tree (equivalent to `cd build_dir && cmake ..`)."""
    source_dir = os.path.dirname(os.path.abspath(build_dir))
    _spawn(['cmake', '-S', source_dir, '-B', build_dir], log_path)


def _run_make(build_dir, module_target, log_path, n_jobs=8):
    """Run make for the specific module target."""
    _spawn(['make', '-C', build_dir, module_target, f'-j{n_jobs}'], log_path)


def _run_build_static(build_dir, module_target, otilib_path, log_path):
    """
    Build and install the Python module with jetgp.build_static, in a fresh
    interpreter that never imports pyoti, so distutils can fork gcc.
    """
    import pyoti
    output_base = os.path.dirname(pyoti.__path__[0])

    # Make sure the child can import this copy of jetgp even if the parent
    # found it through a sys.path edit rather than PYTHONPATH.
    jetgp_parent = os.path.dirname(os.path.dirname(os.path.abspath(jetgp.utils.__file__)))
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join(
        p for p in (jetgp_parent, env.get('PYTHONPATH', '')) if p)

    _spawn([sys.executable, '-m', 'jetgp.build_static', module_target, otilib_path,
            '--output-base', output_base, '--build-dir', build_dir],
           log_path, env=env)


class KernelFactory:
    """
    Factory for generating different kernel functions (SE, RQ, SineExp, Matérn)
    in isotropic and anisotropic forms with caching for improved performance.

    Attributes
    ----------
    dim : int
        Dimensionality of the input space.
    normalize : bool
        Whether to normalize inputs (scaling differences to [-3, 3]).
    differences_by_dim : list of arrays
        Pairwise differences between input points, by dimension.
    true_noise_std : float, optional
        Known noise standard deviation (for adjusting noise bounds).
    bounds : list of tuples
        Hyperparameter bounds (log10 space).
    nu : float
        Smoothness parameter for the Matérn kernel.
    n_order : int
        Order of derivatives for kernel smoothness.
    """

    def __init__(self, dim, normalize, differences_by_dim, n_order,
                 true_noise_std=None, smoothness_parameter=None, oti_module=None,
                 sparse_diffs=True, difference_structure=None):
        self.dim = dim
        self.normalize = normalize
        self.differences_by_dim = differences_by_dim
        self.true_noise_std = true_noise_std
        self.bounds = []
        self.oti = oti_module
        # These cached buffers are reused across kernel evaluations. They must
        # start zeroed because some fused OTI kernels only write the components
        # they touch, leaving any uninitialized entries to leak NaNs/Infs.
        self._alloc = oti_module.zeros
        self.sparse_diffs = sparse_diffs
        # Structure of differences_by_dim (GDDEGP training differences), used to build their
        # squared distance directly when the kernel is called with that same list.
        self.difference_structure = difference_structure
        if smoothness_parameter is not None:
            self.alpha = smoothness_parameter
            self.nu = smoothness_parameter + 0.5
        else:
            self.alpha = 1
            self.nu = 1.5
        self.n_order = n_order
        # Dynamic OTI import

        # Initialize caching infrastructure
        self._init_caches()

    # -------------------------------------------------------------------
    # Caching Infrastructure
    # -------------------------------------------------------------------

    def _init_caches(self):
        """Initialize all cache variables."""
        # Temporary array cache
        self._cached_shape = None
        self._tmp1 = None
        self._tmp2 = None
        self._sqdist = None

        # Hyperparameter cache
        self._cached_length_scales = None
        self._cached_ell = None
        self._cached_sigma_f_sq = None
        self._cached_alpha = None
        self._cached_p = None
        self._cached_pi_over_p = None

        # Fused sqdist cache
        self._cached_ell_sq = None
        self._has_fused_sqdist_sparse = None
        self._has_fused_sqdist_linear = None
        self._has_fused_sqdist = None

    def clear_caches(self):
        """Clear all caches. Call when training data changes."""
        self._init_caches()

    def _ensure_temp_arrays(self, shape):
        """
        Ensure temporary arrays exist with correct shape.

        Parameters
        ----------
        shape : tuple
            Required shape for temporary arrays.

        Returns
        -------
        tuple
            (tmp1, tmp2, sqdist) temporary arrays.
        """
        if shape != self._cached_shape:
            self._cached_shape = shape
            self._tmp1 = self._alloc(shape)
            self._tmp2 = self._alloc(shape)
            self._sqdist = self._alloc(shape)
        return self._tmp1, self._tmp2, self._sqdist

    def _reset_sqdist(self):
        """Reset sqdist accumulator to zero."""
        if self._sqdist is None:
            return
        # Use the most efficient method available in oti
        if hasattr(self._sqdist, 'fill'):
            self._sqdist.fill(0)
        elif hasattr(self.oti, 'set_zero'):
            self.oti.set_zero(self._sqdist)
        else:
            # Fallback: multiply by zero
            self.oti.mul(0.0, self._sqdist, out=self._sqdist)

    def _init_fused_sqdist_caps(self, sqdist):
        """Lazily detect which fused squared-distance kernels are available."""
        if self._has_fused_sqdist_sparse is None:
            self._has_fused_sqdist_sparse = (
                self.sparse_diffs and hasattr(sqdist, 'fused_sqdist_sparse')
            )
        if self._has_fused_sqdist_linear is None:
            self._has_fused_sqdist_linear = hasattr(sqdist, 'fused_sqdist_linear')
        if self._has_fused_sqdist is None:
            self._has_fused_sqdist = hasattr(sqdist, 'fused_sqdist')

    @profile
    def _structured_sqdist(self, differences_by_dim, w, sqdist):
        """
        Build sqdist = sum_k w_k diff_k**2 from the structure of the training differences
        (difference_structure, e.g. jetgp.full_gddegp.structured.TrainingStructure) when the
        kernel is called with those differences and the OTI module can set derivative arrays
        (set_all_derivs_fast). Returns False otherwise.
        """
        if (self.difference_structure is None
                or differences_by_dim is not self.differences_by_dim
                or not hasattr(sqdist, 'set_all_derivs_fast')):
            return False
        self.difference_structure.write_sqdist(np.ascontiguousarray(w, dtype=np.float64), sqdist)
        return True

    def _compute_sqdist_aniso(self, differences_by_dim, ell, sqdist, tmp1, tmp2):
        """Compute sqdist = Σ ell[i]² * diff[i]², using fused C kernel when available."""
        if self._structured_sqdist(differences_by_dim, ell ** 2, sqdist):
            return
        self._init_fused_sqdist_caps(sqdist)
        if self._has_fused_sqdist_sparse:
            ell_sq = np.ascontiguousarray(ell ** 2, dtype=np.float64)
            sqdist.fused_sqdist_sparse(differences_by_dim, ell_sq)
        elif self._has_fused_sqdist_linear:
            ell_sq = np.ascontiguousarray(ell ** 2, dtype=np.float64)
            sqdist.fused_sqdist_linear(differences_by_dim, ell_sq)
        elif self._has_fused_sqdist:
            ell_sq = np.ascontiguousarray(ell ** 2, dtype=np.float64)
            sqdist.fused_sqdist(differences_by_dim, ell_sq)
        else:
            self._reset_sqdist()
            for i in range(self.dim):
                self.oti.mul(ell[i], differences_by_dim[i], out=tmp1)
                self.oti.mul(tmp1, tmp1, out=tmp2)
                self.oti.sum(sqdist, tmp2, out=sqdist)

    def _compute_sqdist_iso(self, differences_by_dim, ell, sqdist, tmp1, tmp2):
        """Compute sqdist = Σ ell² * diff[i]², using fused C kernel when available."""
        if self._structured_sqdist(differences_by_dim, np.full(self.dim, float(ell) ** 2), sqdist):
            return
        self._init_fused_sqdist_caps(sqdist)
        if self._has_fused_sqdist_sparse:
            ell_sq_val = float(ell) ** 2
            ell_sq = np.full(self.dim, ell_sq_val, dtype=np.float64)
            sqdist.fused_sqdist_sparse(differences_by_dim, ell_sq)
        elif self._has_fused_sqdist_linear:
            ell_sq_val = float(ell) ** 2
            ell_sq = np.full(self.dim, ell_sq_val, dtype=np.float64)
            sqdist.fused_sqdist_linear(differences_by_dim, ell_sq)
        elif self._has_fused_sqdist:
            ell_sq_val = float(ell) ** 2
            ell_sq = np.full(self.dim, ell_sq_val, dtype=np.float64)
            sqdist.fused_sqdist(differences_by_dim, ell_sq)
        else:
            self._reset_sqdist()
            for i in range(self.dim):
                self.oti.mul(ell, differences_by_dim[i], out=tmp1)
                self.oti.mul(tmp1, tmp1, out=tmp2)
                self.oti.sum(sqdist, tmp2, out=sqdist)
    @profile
    def _compute_neg_half_sqdist_aniso(self, differences_by_dim, ell, sqdist, tmp1, tmp2):
        """Compute -0.5 * Σ ell[i]² * diff[i]² directly, absorbing the -0.5 into ell_sq
        on the fused path to avoid a separate mul step."""
        if self._structured_sqdist(differences_by_dim, -0.5 * ell ** 2, sqdist):
            return
        self._init_fused_sqdist_caps(sqdist)
        if self._has_fused_sqdist_sparse:
            ell_sq = np.ascontiguousarray(-0.5 * ell ** 2, dtype=np.float64)
            sqdist.fused_sqdist_sparse(differences_by_dim, ell_sq)
        elif self._has_fused_sqdist_linear:
            ell_sq = np.ascontiguousarray(-0.5 * ell ** 2, dtype=np.float64)
            sqdist.fused_sqdist_linear(differences_by_dim, ell_sq)
        elif self._has_fused_sqdist:
            ell_sq = np.ascontiguousarray(-0.5 * ell ** 2, dtype=np.float64)
            sqdist.fused_sqdist(differences_by_dim, ell_sq)
        else:
            self._reset_sqdist()
            for i in range(self.dim):
                self.oti.mul(ell[i], differences_by_dim[i], out=tmp1)
                self.oti.mul(tmp1, tmp1, out=tmp2)
                self.oti.sum(sqdist, tmp2, out=sqdist)
            self.oti.mul(-0.5, sqdist, out=sqdist)

    def _compute_neg_half_sqdist_iso(self, differences_by_dim, ell, sqdist, tmp1, tmp2):
        """Compute -0.5 * Σ ell² * diff[i]² directly, absorbing the -0.5 into ell_sq
        on the fused path to avoid a separate mul step."""
        if self._structured_sqdist(differences_by_dim, np.full(self.dim, -0.5 * float(ell) ** 2), sqdist):
            return
        self._init_fused_sqdist_caps(sqdist)
        if self._has_fused_sqdist_sparse:
            ell_sq_val = -0.5 * float(ell) ** 2
            ell_sq = np.full(self.dim, ell_sq_val, dtype=np.float64)
            sqdist.fused_sqdist_sparse(differences_by_dim, ell_sq)
        elif self._has_fused_sqdist_linear:
            ell_sq_val = -0.5 * float(ell) ** 2
            ell_sq = np.full(self.dim, ell_sq_val, dtype=np.float64)
            sqdist.fused_sqdist_linear(differences_by_dim, ell_sq)
        elif self._has_fused_sqdist:
            ell_sq_val = -0.5 * float(ell) ** 2
            ell_sq = np.full(self.dim, ell_sq_val, dtype=np.float64)
            sqdist.fused_sqdist(differences_by_dim, ell_sq)
        else:
            self._reset_sqdist()
            for i in range(self.dim):
                self.oti.mul(ell, differences_by_dim[i], out=tmp1)
                self.oti.mul(tmp1, tmp1, out=tmp2)
                self.oti.sum(sqdist, tmp2, out=sqdist)
            self.oti.mul(-0.5, sqdist, out=sqdist)

    def _compute_scaled_sqdist_aniso(self, differences_by_dim, ell, scale, sqdist, tmp1, tmp2):
        """Compute scale * Σ ell[i]² * diff[i]², absorbing scale into ell_sq on the fused
        path to avoid a separate mul step after sqdist construction."""
        if self._structured_sqdist(differences_by_dim, scale * ell ** 2, sqdist):
            return
        self._init_fused_sqdist_caps(sqdist)
        if self._has_fused_sqdist_sparse:
            ell_sq = np.ascontiguousarray(scale * ell ** 2, dtype=np.float64)
            sqdist.fused_sqdist_sparse(differences_by_dim, ell_sq)
        elif self._has_fused_sqdist_linear:
            ell_sq = np.ascontiguousarray(scale * ell ** 2, dtype=np.float64)
            sqdist.fused_sqdist_linear(differences_by_dim, ell_sq)
        elif self._has_fused_sqdist:
            ell_sq = np.ascontiguousarray(scale * ell ** 2, dtype=np.float64)
            sqdist.fused_sqdist(differences_by_dim, ell_sq)
        else:
            self._reset_sqdist()
            for i in range(self.dim):
                self.oti.mul(ell[i], differences_by_dim[i], out=tmp1)
                self.oti.mul(tmp1, tmp1, out=tmp2)
                self.oti.sum(sqdist, tmp2, out=sqdist)
            self.oti.mul(scale, sqdist, out=sqdist)

    def _compute_scaled_sqdist_iso(self, differences_by_dim, ell, scale, sqdist, tmp1, tmp2):
        """Compute scale * Σ ell² * diff[i]², absorbing scale into ell_sq on the fused
        path to avoid a separate mul step after sqdist construction."""
        if self._structured_sqdist(differences_by_dim, np.full(self.dim, scale * float(ell) ** 2), sqdist):
            return
        self._init_fused_sqdist_caps(sqdist)
        if self._has_fused_sqdist_sparse:
            ell_sq_val = scale * float(ell) ** 2
            ell_sq = np.full(self.dim, ell_sq_val, dtype=np.float64)
            sqdist.fused_sqdist_sparse(differences_by_dim, ell_sq)
        elif self._has_fused_sqdist_linear:
            ell_sq_val = scale * float(ell) ** 2
            ell_sq = np.full(self.dim, ell_sq_val, dtype=np.float64)
            sqdist.fused_sqdist_linear(differences_by_dim, ell_sq)
        elif self._has_fused_sqdist:
            ell_sq_val = scale * float(ell) ** 2
            ell_sq = np.full(self.dim, ell_sq_val, dtype=np.float64)
            sqdist.fused_sqdist(differences_by_dim, ell_sq)
        else:
            self._reset_sqdist()
            for i in range(self.dim):
                self.oti.mul(ell, differences_by_dim[i], out=tmp1)
                self.oti.mul(tmp1, tmp1, out=tmp2)
                self.oti.sum(sqdist, tmp2, out=sqdist)
            self.oti.mul(scale, sqdist, out=sqdist)

    # -------------------------------------------------------------------
    # Hyperparameter Caching Methods
    # -------------------------------------------------------------------

    def _cache_se_params_aniso(self, length_scales):
        """Cache anisotropic SE kernel hyperparameters."""
        ls_tuple = tuple(float(x) for x in length_scales)
        if self._cached_length_scales != ('se_aniso', ls_tuple):
            self._cached_length_scales = ('se_aniso', ls_tuple)
            self._cached_ell = 10 ** np.array(length_scales[:-1])
            self._cached_sigma_f_sq = (10 ** length_scales[-1]) ** 2
        return self._cached_ell, self._cached_sigma_f_sq

    def _cache_se_params_iso(self, length_scales):
        """Cache isotropic SE kernel hyperparameters."""
        ls_tuple = tuple(float(x) for x in length_scales)
        if self._cached_length_scales != ('se_iso', ls_tuple):
            self._cached_length_scales = ('se_iso', ls_tuple)
            self._cached_ell = 10 ** length_scales[0]
            self._cached_sigma_f_sq = (10 ** length_scales[-1]) ** 2
        return self._cached_ell, self._cached_sigma_f_sq

    def _cache_rq_params_aniso(self, length_scales):
        """Cache anisotropic RQ kernel hyperparameters."""
        ls_tuple = tuple(float(x) for x in length_scales)
        if self._cached_length_scales != ('rq_aniso', ls_tuple):
            self._cached_length_scales = ('rq_aniso', ls_tuple)
            self._cached_ell = 10 ** np.array(length_scales[:self.dim])
            self._cached_alpha = 10 ** length_scales[self.dim]
            self._cached_sigma_f_sq = (10 ** length_scales[-1]) ** 2
        return self._cached_ell, self._cached_alpha, self._cached_sigma_f_sq

    def _cache_rq_params_iso(self, length_scales):
        """Cache isotropic RQ kernel hyperparameters."""
        ls_tuple = tuple(float(x) for x in length_scales)
        if self._cached_length_scales != ('rq_iso', ls_tuple):
            self._cached_length_scales = ('rq_iso', ls_tuple)
            self._cached_ell = 10 ** length_scales[0]
            self._cached_alpha = np.exp(length_scales[1])
            self._cached_sigma_f_sq = (10 ** length_scales[-1]) ** 2
        return self._cached_ell, self._cached_alpha, self._cached_sigma_f_sq

    def _cache_sine_exp_params_aniso(self, length_scales):
        """Cache anisotropic Sine-Exponential kernel hyperparameters."""
        ls_tuple = tuple(float(x) for x in length_scales)
        if self._cached_length_scales != ('sine_exp_aniso', ls_tuple):
            self._cached_length_scales = ('sine_exp_aniso', ls_tuple)
            self._cached_ell = 10 ** np.array(length_scales[:self.dim])
            self._cached_p = 10 ** np.array(length_scales[self.dim:2*self.dim])
            self._cached_pi_over_p = np.pi / self._cached_p
            self._cached_sigma_f_sq = (10 ** length_scales[-1]) ** 2
        return self._cached_ell, self._cached_pi_over_p, self._cached_sigma_f_sq

    def _cache_sine_exp_params_iso(self, length_scales):
        """Cache isotropic Sine-Exponential kernel hyperparameters."""
        ls_tuple = tuple(float(x) for x in length_scales)
        if self._cached_length_scales != ('sine_exp_iso', ls_tuple):
            self._cached_length_scales = ('sine_exp_iso', ls_tuple)
            self._cached_ell = 10 ** length_scales[0]
            self._cached_p = 10 ** length_scales[1]
            self._cached_pi_over_p = np.pi / self._cached_p
            self._cached_sigma_f_sq = (10 ** length_scales[-1]) ** 2
        return self._cached_ell, self._cached_pi_over_p, self._cached_sigma_f_sq

    def _cache_matern_params_aniso(self, length_scales):
        """Cache anisotropic Matern kernel hyperparameters."""
        ls_tuple = tuple(float(x) for x in length_scales)
        if self._cached_length_scales != ('matern_aniso', ls_tuple):
            self._cached_length_scales = ('matern_aniso', ls_tuple)
            self._cached_ell = 10 ** np.array(length_scales[:-1])
            self._cached_sigma_f_sq = (10 ** length_scales[-1]) ** 2
        return self._cached_ell, self._cached_sigma_f_sq

    def _cache_matern_params_iso(self, length_scales):
        """Cache isotropic Matern kernel hyperparameters."""
        ls_tuple = tuple(float(x) for x in length_scales)
        if self._cached_length_scales != ('matern_iso', ls_tuple):
            self._cached_length_scales = ('matern_iso', ls_tuple)
            self._cached_ell = 10 ** length_scales[0]
            self._cached_sigma_f_sq = (10 ** length_scales[-1]) ** 2
        return self._cached_ell, self._cached_sigma_f_sq

    def _cache_si_params_aniso(self, length_scales):
        """Cache anisotropic SI kernel hyperparameters."""
        ls_tuple = tuple(float(x) for x in length_scales)
        if self._cached_length_scales != ('si_aniso', ls_tuple):
            self._cached_length_scales = ('si_aniso', ls_tuple)
            self._cached_ell = 10 ** np.array(length_scales[:-1])
            self._cached_sigma_f_sq = (10 ** length_scales[-1]) ** 2
        return self._cached_ell, self._cached_sigma_f_sq

    def _cache_si_params_iso(self, length_scales):
        """Cache isotropic SI kernel hyperparameters."""
        ls_tuple = tuple(float(x) for x in length_scales)
        if self._cached_length_scales != ('si_iso', ls_tuple):
            self._cached_length_scales = ('si_iso', ls_tuple)
            self._cached_ell = 10 ** length_scales[0]
            self._cached_sigma_f_sq = (10 ** length_scales[-1]) ** 2
        return self._cached_ell, self._cached_sigma_f_sq

    # -------------------------------------------------------------------
    # Bounds and Factory Methods
    # -------------------------------------------------------------------

    def get_bounds_from_data(self):
        """
        Computes bounds for hyperparameters based on the observed data range.
        """
        self.bounds = []
        for diffs in self.differences_by_dim:
            min_val = float(diffs.real.min())
            max_val = float(diffs.real.max())
            self.bounds.append((-3, np.log(max_val)))

    def create_kernel(self, kernel_name, kernel_type, prewarm=True):
        """
        Returns a kernel function based on specified name and type.

        Parameters
        ----------
        kernel_name : str
            Name of the kernel ('SE', 'RQ', 'SineExp', 'Matern').
        kernel_type : str
            Type of kernel ('anisotropic' or 'isotropic').
        prewarm : bool, default=True
            Allocate the temporary arrays for the training shape now. Models that never
            evaluate this kernel on the full training set (SDEGP with submodel views) pass False.

        Returns
        -------
        callable
            The selected kernel function.

        Raises
        ------
        ValueError
            For a Matern kernel whose smoothness_parameter is not a non-negative integer,
            or with nu <= n_order: the process has no derivative of order n_order.
        """
        if kernel_name == "Matern":
            # The kernel is built for half-integer nu = p + 1/2 only (a polynomial times an
            # exponential). For any other nu the Bessel function stays symbolic: the model
            # was built, and its first likelihood evaluation failed inside sympy.
            if not (float(self.alpha).is_integer() and self.alpha >= 0):
                raise ValueError(
                    "kernel='Matern' needs smoothness_parameter to be a non-negative integer p "
                    f"(nu = p + 1/2: 0, 1, 2 give Matern 1/2, 3/2, 5/2); got {self.alpha}.")
            # A Matern process has derivatives of order k only when nu > k. Beyond that the
            # covariances of its derivatives do not exist: the kernel's even Taylor terms
            # still give numbers, but K is not positive definite and a variance comes out
            # negative. Every model, predict at a higher order and the active-learning
            # adapters build their kernels here, so this covers them all.
            if self.nu <= self.n_order:
                raise ValueError(
                    f"kernel='Matern' with smoothness_parameter={self.alpha} (nu = {self.nu}) "
                    f"supports derivatives up to order {int(np.ceil(self.nu)) - 1}; order "
                    f"{self.n_order} (n_order, or a derivative to predict) needs "
                    f"smoothness_parameter >= {self.n_order}.")

        # Clear caches when creating a new kernel
        self.clear_caches()

        if not self.normalize:
            self.get_bounds_from_data()

        if kernel_type == "anisotropic":
            kernel_func = self._create_anisotropic(kernel_name)
        elif kernel_type == "isotropic":
            kernel_func = self._create_isotropic(kernel_name)
        else:
            raise ValueError("Invalid kernel_type")

        # Pre-warm the temp array cache for the training shape so the first
        # optimizer call hits immediately instead of allocating on the fly.
        if prewarm and self.differences_by_dim is not None and len(self.differences_by_dim) > 0:
            self._ensure_temp_arrays(self.differences_by_dim[0].shape)

        return kernel_func

    def _create_anisotropic(self, kernel):
        """
        Sets bounds and returns the anisotropic kernel function.

        Returns
        -------
        callable
            The anisotropic kernel function.
        """
        sigma_n_bound = (-16, -3)

        if kernel == "SE":
            self._add_bounds([(-1, 5), sigma_n_bound])
            return self.se_kernel_anisotropic
        elif kernel == "RQ":
            # alpha (first pair) up to 1e3: pow(1 + s / (2 alpha), -alpha) rounds K by about
            # alpha x 1.1e-16 relative, which has to stay below the nugget (jetgp.nugget)
            self._add_bounds([(-1, 3), (-1, 5), sigma_n_bound])
            return self.rq_kernel_anisotropic
        elif kernel == "SineExp":
            self._add_bounds([(0.0, 5)] * self.dim + [(-1, 5), sigma_n_bound])
            return self.sine_exp_kernel_anisotropic
        elif kernel == "Matern":
            self._add_bounds([(-1, 5), sigma_n_bound])
            self.matern_kernel_prebuild = jetgp.utils.matern_kernel_builder(
                self.nu, oti_module=self.oti)
            return self.matern_kernel_anisotropic
        elif kernel == "SI":
            self._add_bounds([(-5, 5), sigma_n_bound])
            self.SI_kernel_prebuild = jetgp.utils.generate_bernoulli_lambda(
                self.alpha)
            return self.SI_kernel_anisotropic
        else:
            raise NotImplementedError("Anisotropic kernel not implemented")

    def _create_isotropic(self, kernel):
        """
        Sets bounds and returns the isotropic kernel function.

        Returns
        -------
        callable
            The isotropic kernel function.
        """
        sigma_n_bound = (-16, -3)

        if self.normalize:
            core_bounds = [(-3, 3)]
        else:
            self.get_bounds_from_data()
            core_bounds = [(
                float(min([d.real.min() for d in self.differences_by_dim])),
                float(max([d.real.max() for d in self.differences_by_dim]))
            )]

        if kernel == "SE":
            self.bounds = core_bounds + [(-1, 5), sigma_n_bound]
            return self.se_kernel_isotropic
        elif kernel == "RQ":
            self.bounds = core_bounds + [(-1, 5), (-1, 5), sigma_n_bound]
            return self.rq_kernel_isotropic
        elif kernel == "SineExp":
            self.bounds = core_bounds + [(0.0, 3.0), (-1, 5), sigma_n_bound]
            return self.sine_exp_kernel_isotropic
        elif kernel == "Matern":
            self.bounds = core_bounds + [(-1, 5), sigma_n_bound]
            self.matern_kernel_prebuild = jetgp.utils.matern_kernel_builder(
                self.nu, oti_module=self.oti)
            return self.matern_kernel_isotropic
        elif kernel == "SI":
            self.bounds = core_bounds + [(-5, 5), sigma_n_bound]
            self.SI_kernel_prebuild = jetgp.utils.generate_bernoulli_lambda(
                self.alpha)
            return self.SI_kernel_isotropic
        else:
            raise NotImplementedError("Isotropic kernel not implemented")

    def _add_bounds(self, extra_bounds):
        """
        Append additional hyperparameter bounds to the kernel's configuration.

        Parameters
        ----------
        extra_bounds : list of tuple
            Bounds to append, where each tuple is a (min, max) pair in log10 scale.
        """
        if self.normalize:
            self.bounds = [(-2, 1)] * self.dim + extra_bounds
        else:
            self.bounds += extra_bounds

    # -------------------------------------------------------------------
    # Anisotropic Kernel Implementations with Caching
    # -------------------------------------------------------------------

    @profile
    def se_kernel_anisotropic(self, differences_by_dim, length_scales):
        """
        Anisotropic Squared Exponential (SE) kernel with caching.

        Parameters
        ----------
        differences_by_dim : list of ndarray
            Pairwise differences by dimension.
        length_scales : list
            Hyperparameters: [ell_1, ..., ell_dim, sigma_f]

        Returns
        -------
        ndarray
            Kernel matrix values.
        """
        ell, sigma_f_sq = self._cache_se_params_aniso(length_scales)
        tmp1, tmp2, sqdist = self._ensure_temp_arrays(differences_by_dim[0].shape)
        self._compute_neg_half_sqdist_aniso(differences_by_dim, ell, sqdist, tmp1, tmp2)

        # TODO (performance): oti.exp dominates kernel cost (~48% of kernel time).
        # The full N×N OTI phi array is computed, but the final kernel matrix K is
        # symmetric — only the upper triangle is needed. For DEGP, phi[j,i] equals
        # phi[i,j] with first-order OTI epsilon components negated (second-order
        # unchanged), so a C-level `fused_mirror` op could reconstruct the lower
        # triangle from the upper without re-evaluating oti.exp, halving its cost.
        # For GDDEGP, odd/even OTI basis tags are fully swapped between phi[i,j] and
        # phi[j,i], requiring an odd↔even component remapping — more complex but
        # follows the same principle. Both require otilib C/Cython changes.
        self.oti.exp(sqdist, out=tmp1)
        self.oti.mul(sigma_f_sq, tmp1, out=tmp2)
        return tmp2

    def rq_kernel_anisotropic(self, differences_by_dim, length_scales):
        """
        Anisotropic Rational Quadratic (RQ) kernel with caching.

        Parameters
        ----------
        differences_by_dim : list of ndarray
            Pairwise differences by dimension.
        length_scales : list
            Hyperparameters: [ell_1, ..., ell_dim, alpha, sigma_f]

        Returns
        -------
        ndarray
            Kernel matrix values.
        """
        ell, alpha, sigma_f_sq = self._cache_rq_params_aniso(length_scales)
        tmp1, tmp2, sqdist = self._ensure_temp_arrays(differences_by_dim[0].shape)

        # (1 + sqdist / (2 * alpha))^(-alpha)
        inv_2alpha = 1.0 / (2 * alpha)
        self._compute_scaled_sqdist_aniso(differences_by_dim, ell, inv_2alpha, sqdist, tmp1, tmp2)
        self.oti.sum(1.0, sqdist, out=tmp1)
        self.oti.pow(tmp1, -alpha, out=tmp2)
        self.oti.mul(sigma_f_sq, tmp2, out=tmp1)
        return tmp1

    def sine_exp_kernel_anisotropic(self, differences_by_dim, length_scales):
        """
        Anisotropic Sine-Exponential (Periodic) kernel with caching.

        Parameters
        ----------
        differences_by_dim : list of ndarray
            Pairwise differences by dimension.
        length_scales : list
            Hyperparameters: [ell_1, ..., ell_dim, p_1, ..., p_dim, sigma_f]

        Returns
        -------
        ndarray
            Kernel matrix values.
        """
        ell, pi_over_p, sigma_f_sq = self._cache_sine_exp_params_aniso(
            length_scales)
        tmp1, tmp2, sqdist = self._ensure_temp_arrays(differences_by_dim[0].shape)
        self._reset_sqdist()

        for i in range(self.dim):
            self.oti.mul(pi_over_p[i], differences_by_dim[i], out=tmp1)
            self.oti.sin(tmp1, out=tmp2)
            self.oti.mul(ell[i], tmp2, out=tmp1)
            self.oti.mul(tmp1, tmp1, out=tmp2)
            self.oti.sum(sqdist, tmp2, out=sqdist)

        self.oti.mul(-2.0, sqdist, out=tmp1)
        self.oti.exp(tmp1, out=tmp2)
        self.oti.mul(sigma_f_sq, tmp2, out=tmp1)
        return tmp1

    def matern_kernel_anisotropic(self, differences_by_dim, length_scales):
        """
        Anisotropic Matérn kernel (half-integer ν) with caching.

        Parameters
        ----------
        differences_by_dim : list of ndarray
            Pairwise differences by dimension.
        length_scales : list
            Hyperparameters: [ell_1, ..., ell_dim, sigma_f]

        Returns
        -------
        ndarray
            Kernel matrix values.
        """
        ell, sigma_f_sq = self._cache_matern_params_aniso(length_scales)
        tmp1, tmp2, sqdist = self._ensure_temp_arrays(differences_by_dim[0].shape)

        # Compute scaled squared distance using fused op if available
        self._compute_sqdist_aniso(differences_by_dim, ell, sqdist, tmp1, tmp2)

        # k(r) with r = sqrt(sqdist); exact at coincident points (jetgp.utils.matern_from_sqdist)
        return sigma_f_sq * jetgp.utils.matern_from_sqdist(
            self.oti, sqdist, self.matern_kernel_prebuild, self.nu)

    def SI_kernel_anisotropic(self, differences_by_dim, length_scales):
        """
        Anisotropic SI kernel with caching.

        Parameters
        ----------
        differences_by_dim : list of ndarray
            Pairwise differences by dimension.
        length_scales : list
            Hyperparameters: [ell_1, ..., ell_dim, sigma_f]

        Returns
        -------
        ndarray
            Kernel matrix values.
        """
        ell, sigma_f_sq = self._cache_si_params_aniso(length_scales)

        val = 1
        for i in range(self.dim):
            val = val * \
                (1 + ell[i] * self.SI_kernel_prebuild(differences_by_dim[i]))
        return sigma_f_sq * val

    # -------------------------------------------------------------------
    # Isotropic Kernel Implementations with Caching
    # -------------------------------------------------------------------

    def se_kernel_isotropic(self, differences_by_dim, length_scales):
        """
        Isotropic Squared Exponential (SE) kernel with caching.

        Parameters
        ----------
        differences_by_dim : list of ndarray
            Pairwise differences by dimension.
        length_scales : list
            Hyperparameters: [ell, sigma_f]

        Returns
        -------
        ndarray
            Kernel matrix values.
        """
        ell, sigma_f_sq = self._cache_se_params_iso(length_scales)
        tmp1, tmp2, sqdist = self._ensure_temp_arrays(differences_by_dim[0].shape)
        self._compute_neg_half_sqdist_iso(differences_by_dim, ell, sqdist, tmp1, tmp2)

        self.oti.exp(sqdist, out=tmp1)
        self.oti.mul(sigma_f_sq, tmp1, out=tmp2)
        return tmp2

    def rq_kernel_isotropic(self, differences_by_dim, length_scales):
        """
        Isotropic Rational Quadratic (RQ) kernel with caching.

        Parameters
        ----------
        differences_by_dim : list of ndarray
            Pairwise differences by dimension.
        length_scales : list
            Hyperparameters: [ell, alpha, sigma_f]

        Returns
        -------
        ndarray
            Kernel matrix values.
        """
        ell, alpha, sigma_f_sq = self._cache_rq_params_iso(length_scales)
        tmp1, tmp2, sqdist = self._ensure_temp_arrays(differences_by_dim[0].shape)

        # (1 + sqdist / (2 * alpha))^(-alpha)
        inv_2alpha = 1.0 / (2 * alpha)
        self._compute_scaled_sqdist_iso(differences_by_dim, ell, inv_2alpha, sqdist, tmp1, tmp2)
        self.oti.sum(1.0, sqdist, out=tmp1)
        self.oti.pow(tmp1, -alpha, out=tmp2)
        self.oti.mul(sigma_f_sq, tmp2, out=tmp1)
        return tmp1

    def sine_exp_kernel_isotropic(self, differences_by_dim, length_scales):
        """
        Isotropic Sine-Exponential (Periodic) kernel with caching.

        Parameters
        ----------
        differences_by_dim : list of ndarray
            Pairwise differences by dimension.
        length_scales : list
            Hyperparameters: [ell, p, sigma_f]

        Returns
        -------
        ndarray
            Kernel matrix values.
        """
        ell, pi_over_p, sigma_f_sq = self._cache_sine_exp_params_iso(
            length_scales)
        tmp1, tmp2, sqdist = self._ensure_temp_arrays(differences_by_dim[0].shape)
        self._reset_sqdist()

        for i in range(self.dim):
            self.oti.mul(pi_over_p, differences_by_dim[i], out=tmp1)
            self.oti.sin(tmp1, out=tmp2)
            self.oti.mul(ell, tmp2, out=tmp1)
            self.oti.mul(tmp1, tmp1, out=tmp2)
            self.oti.sum(sqdist, tmp2, out=sqdist)

        self.oti.mul(-2.0, sqdist, out=tmp1)
        self.oti.exp(tmp1, out=tmp2)
        self.oti.mul(sigma_f_sq, tmp2, out=tmp1)
        return tmp1

    def matern_kernel_isotropic(self, differences_by_dim, length_scales):
        """
        Isotropic Matérn kernel (half-integer ν) with caching.

        Parameters
        ----------
        differences_by_dim : list of ndarray
            Pairwise differences by dimension.
        length_scales : list
            Hyperparameters: [ell, sigma_f]

        Returns
        -------
        ndarray
            Kernel matrix values.
        """
        ell, sigma_f_sq = self._cache_matern_params_iso(length_scales)
        tmp1, tmp2, sqdist = self._ensure_temp_arrays(differences_by_dim[0].shape)

        # Compute scaled squared distance using fused op if available
        self._compute_sqdist_iso(differences_by_dim, ell, sqdist, tmp1, tmp2)

        # k(r) with r = sqrt(sqdist); exact at coincident points (jetgp.utils.matern_from_sqdist)
        return sigma_f_sq * jetgp.utils.matern_from_sqdist(
            self.oti, sqdist, self.matern_kernel_prebuild, self.nu)

    def SI_kernel_isotropic(self, differences_by_dim, length_scales):
        """
        Isotropic SI kernel with caching.

        Parameters
        ----------
        differences_by_dim : list of ndarray
            Pairwise differences by dimension.
        length_scales : list
            Hyperparameters: [ell, sigma_f]

        Returns
        -------
        ndarray
            Kernel matrix values.
        """
        ell, sigma_f_sq = self._cache_si_params_iso(length_scales)

        val = 1
        for i in range(self.dim):
            val = val * \
                (1 + ell * self.SI_kernel_prebuild(differences_by_dim[i]))
        return sigma_f_sq * val
