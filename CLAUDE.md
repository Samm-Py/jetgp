# JetGP: working notes

Derivative-enhanced Gaussian processes on hypercomplex (OTI) automatic differentiation.
Models: `jetgp/full_degp`, `full_ddegp`, `full_gddegp`, `wdegp`, `sdegp` and the `*_sparse`
variants; each has a model class (`optimize_hyperparameters`, `predict`) and an `optimizer.py`.
Read `STATUS.md` first; rewrite it (don't append) when things change.

## Environment

- Conda env `jetgp` (`environment.yml`, Python 3.9). pyoti comes from a built otilib checkout;
  missing static modules (`onumm{bases}n{2*order}`) are auto-compiled on first use.
- Importing pyoti reserves a lot of virtual memory (~2.75 GB per OpenMP thread). After that,
  `fork()` can fail with ENOMEM: don't call `subprocess` or `multiprocessing` from a process that
  imported pyoti; use `os.posix_spawn` (see `kernel_funcs._spawn`) or separate scripts.
- BLAS threads are limited to physical cores inside model methods (`jetgp/threads.py`);
  `JETGP_BLAS_THREADS=<n>|off` overrides.

## Checks

- `python -m pytest tests/ -q` (~40 s).
- `MPLBACKEND=Agg python -m pytest unit_tests -q -p no:cacheprovider` (~1.5 min). One known
  failure on main: `GDDEGP_unit_test.py::test_cholesky_vs_fallback_consistency` (absolute tolerance).

## Conventions

- Work on a branch (`fix/`, `perf/`, `chore/`, `docs/`) and open a PR into `main`; the maintainer
  merges. Ask before pushing. Commit messages state what changed, why, and measured results.
- Line endings vary: `jetgp/utils.py` is CRLF, `jetgp/kernel_funcs/kernel_funcs.py` is mixed. Edit
  without normalizing them, and check `git diff --stat` against `--ignore-cr-at-eol`.
- Numerical changes: record a baseline first (NLL and gradient at fixed hyperparameters, plus a
  training run) and compare. Compare gradients at a well-conditioned point: near-singular K
  amplifies rounding differences (roughly cond(K) × 1e-18 relative), whatever the method.
- Timing: the development laptop varies ~20% run to run; use ≥ 3 seeds, run cases sequentially, and
  run nothing else meanwhile. Long runs import JetGP from the working copy: don't switch branches
  while they run (inspect other branches with `git show <branch>:<path>` or a worktree).
- `predict` at high dimension: batch test points; OTI test–train arrays scale with
  n_test · n_train · d · n_coef.
