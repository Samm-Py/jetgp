# JetGP: working notes

Derivative-enhanced Gaussian processes on hypercomplex (OTI) automatic differentiation.
Models: `jetgp/full_degp`, `full_ddegp`, `full_gddegp`, `wdegp`, `sdegp` (the sparse variants left
main on 2026-12-21, tag `archive/sparse-models`); each has a model class (`optimize_hyperparameters`, `predict`) and an `optimizer.py`.
Read `STATUS.md` first; rewrite it (don't append) when things change.

## Environment

- Conda env `jetgp` (`environment.yml`, Python 3.9). pyoti comes from a built otilib checkout;
  missing static modules (`onumm{bases}n{2*order}`) are auto-compiled on first use. otilib needs
  CMake ≥ 3.20: the env's (`envs/jetgp/bin/cmake`, 4.3) must come first on PATH, since
  `/usr/bin/cmake` is 3.16. A failed compile falls back to `pyoti.sparse` but leaves generated
  sources and `static.h`/`static.pxi`/`static.c` entries in otilib and resets its CMake cache.
  Launch sessions from the activated env (check `which cmake python` first). To see whether a
  module exists, use `importlib.util.find_spec('pyoti.static.onumm2n2')`: `get_oti_module`
  compiles missing ones.
- `jetgp/cmod_writer.py` generates the static modules. After changing it, rebuild the modules in
  use with `jetgp.kernel_funcs.kernel_funcs._compile_oti_module(n_bases, 2 * n_order)` (~30 s
  each; back up the `.so` files in otilib's `build/pyoti/static` first). Code using a new module
  method must fall back when it is missing (`hasattr`), since other installs have older modules.
- Importing pyoti reserves a lot of virtual memory (~2.75 GB per OpenMP thread). After that,
  `fork()` can fail with ENOMEM: don't call `subprocess` or `multiprocessing` from a process that
  imported pyoti; use `os.posix_spawn` (see `kernel_funcs._spawn`) or separate scripts.
- In the `jetgp` env, `site-packages/conda.pth` points at `/root/jetgp-main` (since 2026-12-04; it
  used to point at an old partial copy, `/root/Research/jetgp`), so `import jetgp` gets the working
  copy from any folder; study scripts need no `PYTHONPATH`.
- BLAS threads are limited to physical cores inside model methods (`jetgp/threads.py`);
  `JETGP_BLAS_THREADS=<n>|off` overrides.

## The new core (`jetgp/core`, in progress)

- What users see is `from jetgp.core import GP, Data` (`jetgp/core/gp.py`); it needs no pyoti.
- `python -m jetgp.core.build` compiles it (about 45 s the first time, with downloads; about 10 s after a change to the C++). Its tests, `tests/test_core_*.py`, are skipped when it is not built: rebuild
  after switching branches. The plan and the decisions: `/root/Research/jetgp_sparrow_backend/PLAN.md`.
- One C++ source serves the CPU and the GPU. The GPU build is described in `jetgp/core/build.py`; on this laptop: g++-11, CUDA in `/usr/local/cuda-12.5`, `-DKokkos_ARCH_TURING75=ON`, and
  `LD_LIBRARY_PATH=/usr/lib/wsl/lib` to run. Run the core's tests on it before merging changes to the C++: it finds mistakes the CPU build accepts.
- Memory checks, after changes to the C++: a build in a folder of its own with `-DKokkos_ENABLE_DEBUG_BOUNDS_CHECK=ON` (works on the GPU too) and, on the CPU, `-DCMAKE_CXX_FLAGS="-fsanitize=address,undefined"`;
  run Python with g++'s `libasan.so` and `libstdc++.so` in `LD_PRELOAD` and without the tests against today's models (pyoti does not load under it).

## Checks

- `python -m pytest tests/ -q` (~1.2 min, about 1000 tests).
- `MPLBACKEND=Agg python -m pytest unit_tests -q -p no:cacheprovider` (~50 s, 306 tests).
  `pytest.ini` widens the file pattern so that files like `DEGP_unit_test_2.py` are
  collected (pytest's defaults skip them): name a new test file `test_*.py`, `*_test.py` or
  `*_test_*.py`.
- `python -m pytest` imports `jetgp` from the current directory, ahead of `PYTHONPATH`: to test
  another copy (a worktree), run the checks from inside it.

## Docs

- `cd docs && make html` (~5 min): runs `unit_tests` under coverage, then executes every example
  page; output in `docs/build/html`. `conf.py` sets `OMP_NUM_THREADS=2` (pyoti's memory
  reservation otherwise breaks the notebook kernels' fork) and puts the repo first on the kernels'
  `PYTHONPATH` (so they never import another jetgp from the environment).
- Pages that use `jetgp.core` need its compiled part in the checkout the docs are built from: `python -m jetgp.core.build` first.
- The build rewrites tracked files (`docs/source/coverage/`, `docs/gddegp_mixed_coverage.png`):
  restore them with `git checkout -- <paths>` unless updating them on purpose.
- Publishing: copy `docs/build/html/` into the `gh-pages` branch through a worktree, commit
  "Rebuild documentation", and ask before pushing.
- Docstrings: put formulas with `|x|` (norms, multi-index orders) in double backticks; RST reads
  `|r_t|` as a substitution reference and the API build warns. After a build, check warnings for every
  changed page and docstring (incremental builds re-emit a page's old warnings only when it changes).
- Citations: `:footcite:` after a statement, `:footcite:t:` where the citation is a noun in the
  sentence ("Following Han et al. [1], ..."), and one `.. footbibliography::` under a "References"
  heading at the end of the page, so that each page lists the works it cites. Not `:cite:` with
  `.. bibliography::`: that list repeats every cited work on every page and warns about duplicates.

## Proofs

- `proofs/derivative_worth/`: Lean proofs of what a derivative can be worth (its README has the statements and the commands). Separate from the
  Python code and from its tests; nothing imports it.
- Trusted files: `DerivativeWorth/Defs.lean` and `Challenge.lean`. After changing any Lean file, `lake build` and `lake comparator` must pass,
  and `lake comparator --paranoid` before a merge (about 5 min). Say in the docs only what `Challenge.lean` states.
  `lake comparator` needs bubblewrap 0.5.0 or later first on PATH; this laptop's is in `/root/anaconda3/envs/lean-tools/bin` (the system's 0.4.0 stops at once).

## Conventions

- Work on a branch (`feat/`, `fix/`, `perf/`, `chore/`, `docs/`) and open a PR into `main`; the
  maintainer merges. Ask before pushing. Commit messages state what changed, why, and measured
  results.
- Line endings vary: `jetgp/utils.py` is CRLF, `jetgp/kernel_funcs/kernel_funcs.py` is mixed. Edit
  without normalizing them, and check `git diff --stat` against `--ignore-cr-at-eol`. Python
  edit scripts must use `open(path, newline='')`: plain `open()` rewrites every line ending.
- Numerical changes: record a baseline first (NLL and gradient at fixed hyperparameters, plus a
  training run) and compare. Compare gradients at a well-conditioned point: near-singular K
  amplifies rounding differences (roughly cond(K) × 1e-18 relative), whatever the method.
- Timing: the development laptop varies ~20% run to run; use ≥ 3 seeds, run cases sequentially, and
  run nothing else meanwhile. Long runs import JetGP from the working copy: don't switch branches
  while they run (inspect other branches with `git show <branch>:<path>` or a worktree).
  Time optimizer methods (`nll_wrapper`, `nll_and_grad`) inside `jetgp.threads.limit_blas_threads()`,
  as training does: outside it, BLAS thread oversubscription dominates small kernels (DDEGP, d = 5,
  n = 30: 28 ms vs 0.7 ms).
- `predict` memory: OTI test–train arrays scale with n_test · n_train · d · n_coef. Every model
  splits test points into blocks itself (`utils.PREDICT_MEMORY_BYTES` = 256 MB;
  `utils.predict_in_blocks`, WDEGP's weighted mode has its own loop); variances use only the
  diagonal of the test covariance, in sub-blocks.
