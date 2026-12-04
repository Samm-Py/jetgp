# JetGP status

Last updated 2026-12-03. History lives in git; this file is where things stand now.

## Where we are

Merged 2026-12-03 (PRs #5–#9):

- #5 untrack cache/profiler output; #6 auto-compile pyoti static modules without `fork()`.
- #7 form K⁻¹ for the NLL gradient with LAPACK `dpotri` (all 8 optimizers).
- #8 limit BLAS threads to physical cores inside `optimize_hyperparameters`/`predict` (`jetgp/threads.py`, `JETGP_BLAS_THREADS`).
- #9 SDEGP builds each submodel's kernel on its own points (`_SubmodelView`).

Training time on the development laptop (Ryzen 7 5800HS, WSL2), first-order, n = 100, mean of 3 seeds,
identical results before/after:

| Case | Before | After |
|---|---|---|
| Full DEGP, 30D Rosenbrock | 74 s | 46 s |
| Full DEGP, Morris 20D | 34 s | 22 s |
| SDEGP m = 13, 30D Rosenbrock | 26 s | 11 s |

Full DEGP vs SDEGP on Morris n = 100: DEGP 22 s / NRMSE 0.0142; SDEGP m = 9 7.5 s / 0.0168;
m = 13 5.9 s / 0.0197 (one test function).

GPyTorch comparison (Morris, n = 100): the paper's GPyTorch used PyTorch's default Adam rate 0.001
(chosen for stability with GPyTorch's iterative solver) and was still improving at 1000 iterations.
At GPyTorch's documented rate 0.1 it peaks around 100 iterations: 47 s, NRMSE 0.019. JetGP was
more accurate under every setting tried.

## Open

1. **Conditioning at the optimum.** In a 2D test the optimum had cond(K) ≈ 7e16 (noise bound allows
   σₙ = 1e-16), so gradients near the optimum are mostly rounding error. Plan: measure cond(K) at the
   optima of existing cases (30D n = 10–100, Morris n = 20/100, 3 seeds) and compare with optimizer
   evaluation counts; if common, test noise floors 1e-10/1e-8/1e-6 on Morris and confirm on held-out
   functions (borehole, OTL circuit).
2. `unit_tests/GDDEGP_unit_test.py::test_cholesky_vs_fallback_consistency` fails on main: absolute
   tolerance (1.5e-6) on predictions of size 4–220. Switch to a relative tolerance.
3. SDEGP follow-ups: shared blocks instead of per-submodel kernels (~18% est.); call LAPACK directly
   for the many tiny Cholesky factorizations and skip `check_finite` (~10% est.).
4. Unused `_subtract_outer` definitions in `sdegp/optimizer.py` and `wdegp/optimizer.py`.
5. Docs: performance notes (`JETGP_BLAS_THREADS`; batch `predict` at high dimension, since the OTI
   test–train arrays need ~n_test · n_train · d · n_coef · 8 bytes).
6. Paper/docs follow-ups from the 2026-11-20 review: Matérn guideline should be
   smoothness_parameter ≥ n_order (and add a check); `rays_list` vs `rays_array` naming; numeric slips.
   In future comparisons, state why GPyTorch used a small learning rate.

## Parked

- **pyoti's virtual-memory reservation.** `dhelp_load_tmps` reserves ~2.75 GB per OpenMP thread
  (44 GB at 16 threads), so `fork()` (subprocess, multiprocessing) fails after `import pyoti` on
  machines with less RAM + swap. JetGP uses no process parallelism; the auto-compile uses
  `posix_spawn`. Workaround: `OMP_NUM_THREADS` ≤ 4 on small machines. A fix in otilib
  (`mmap(MAP_NORESERVE)`) needs an ownership audit of the temp buffers; no upstream issue filed.
- **Streaming SDEGP.** A new point changes at most 3 submodels and slice splits are local, so the
  sliced likelihood suits streaming; prediction (one full DEGP) is the bottleneck. Would need a
  sliced/local predictor.
- **GPU support (idea).** Dense linear algebra (Cholesky, `dpotri`) would port easily (e.g. CuPy/torch),
  but the OTI kernel arithmetic is otilib C code, CPU-only: it would need CUDA kernels or a
  reimplementation. At N ≲ 3000 a GPU may not pay off; it matters for larger n.

## Next

The conditioning study (open item 1).

## Local study data (not in the repo)

`/root/Research/jetgp_30d_runtime/`: 30D timing study, GPyTorch learning-rate study, profiles,
SDEGP refactor baselines, DEGP vs SDEGP comparison.
