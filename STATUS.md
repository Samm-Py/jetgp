# JetGP status

Last updated 2026-12-04. History lives in git; this file is where things stand now.

## Where we are

Merged 2026-12-03 (PRs #5–#9):

- #5 untrack cache/profiler output; #6 auto-compile pyoti static modules without `fork()`.
- #7 form K⁻¹ for the NLL gradient with LAPACK `dpotri` (all 8 optimizers).
- #8 limit BLAS threads to physical cores inside `optimize_hyperparameters`/`predict` (`jetgp/threads.py`, `JETGP_BLAS_THREADS`).
- #9 SDEGP builds each submodel's kernel on its own points (`_SubmodelView`).
- #11 (2026-12-04) GDDEGP Cholesky-vs-fallback tests compare on the right scale; unit_tests all pass.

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
   functions (borehole, OTL circuit). Another data point: the GDDEGP Branin unit test's PSO optimum
   has σₙ = 10^-12.4 and σ_f = 10^2.83 on normalized data (prior variance 1.8e9 in data units).
   Also in the SDEGP getting-started doc (2026-12-04): DEGP's optimum has σₙ ≈ 1e-11 (first order),
   and the second-order DEGP prediction prints a Cholesky-fallback warning.
2. SDEGP follow-ups: shared blocks instead of per-submodel kernels (~18% est.); call LAPACK directly
   for the many tiny Cholesky factorizations and skip `check_finite` (~10% est.).
3. Docs: performance notes (`JETGP_BLAS_THREADS`; batch `predict` at high dimension, since the OTI
   test–train arrays need ~n_test · n_train · d · n_coef · 8 bytes).
4. Paper/docs follow-ups from the 2026-11-20 review: Matérn guideline should be
   smoothness_parameter ≥ n_order (and add a check); `rays_list` vs `rays_array` naming; numeric slips.
   In future comparisons, state why GPyTorch used a small learning rate.

5. **SDEGP partition options (in progress, 2026-12-04).** The sliced likelihood generalizes from a
   chain of slices to any tree of clusters: edge blocks weight +1, cluster i weight −(deg(i) − 1).
   The optimizer already accepts any weights. Prototype outside the package
   (`/root/Research/jetgp_sdegp_partition/`): k-means and balanced k-means (exact eq. 12 sizes via
   `linear_sum_assignment`) in √S-scaled coordinates, minimum spanning tree on centroids; the chain
   through the tree builder reproduces `build_sliced_submodels` bit for bit. 3 seeds, Morris n = 100
   (m = 9, 13), borehole and OTL n = 50 (m = 5): NRMSE within ~15% of slicing either way, no
   consistent winner; all within 1.1–1.5× of full DEGP. Plain k-means gave a 1-point cluster at
   m = 13; balanced k-means avoids that at equal accuracy. Larger m on Morris n = 100 (5 seeds):
   balanced k-means beat slicing in 17 of 20 seed comparisons (5/5 at m = 25); slicing's median
   NRMSE rises 24% from m = 9 to 25, balanced k-means' 11%. Timing re-done on a quiet machine
   (2026-12-04, 14:39–14:50, 5 seeds): full DEGP 20.6 s; SDEGP slicing 7.3 / 5.7 / 4.3 / 4.0 s and
   balanced k-means 7.1 / 5.3 / 3.7 / 3.5 s at m = 9 / 13 / 20 / 25 (fewer submodels). Balanced k-means
   at m = 20 (3.7 s, 1.8e-2) matches slicing at m = 13 (5.7 s, 1.8e-2). Held-out, method frozen (borehole,
   OTL, n = 100, m = 13/25, 5 seeds): balanced k-means won 15 of 20; borehole 9/10 (m = 13 median
   2.6e-4 vs 5.8e-4, equal to full DEGP), OTL 6/10 (a wash). Never systematically worse; worst seed
   2.3× worse (borehole m = 25). Borehole is noisy even for full DEGP (5× spread across seeds).
   Decided 2026-12-04: balanced k-means is the default (equal or better in every test, simpler to
   explain); this work may go public with the PR; a Benchmarks docs page (when SDEGP pays off;
   paper benchmarks rerun on current code, static results + scripts) follows as a separate PR.
   Also a follow-up PR (decided 2026-12-04): custom derivative sets in SDEGP (`der_indices`, as
   DEGP has, e.g. first order + pure second order). Decide there what the partition does when
   some first-order derivatives are missing (scale only those inputs / unscaled / error).
   Decided 2026-12-04: balanced k-means uses 10 restarts up to N = 2000 and 1 above (N = 5000:
   82 s -> 9 s, groups within 0.5% of the best spread; `retime/restart_check.json`).

## Parked

- **Input rotation by the gradient covariance (active subspace), 2026-12-04.** Full DEGP on inputs
  rotated by eig(C), C = E[g gᵀ] from training gradients (`/root/Research/jetgp_active_rotation/`,
  3 seeds): 9–51× lower NRMSE on the synthetic `active_subspace_10d`, but no gain on OTL or
  borehole and ~2× worse on Morris, despite C concentrating 95% of OTL's gradient energy in one
  oblique direction. Hypothesis (post hoc, same 5 functions): with gradient observations the
  relevant matrix is the curvature M = E[H H], which is axis-aligned for OTL and Morris and oblique
  for the control. Testing it needs held-out functions and a way to estimate M from first-order
  data. Also seen: at n ≤ 50, full DEGP on 30D Rosenbrock does worse than the constant predictor.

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

Decide on SDEGP partition options (open item 5), then the conditioning study (open item 1).

## Local study data (not in the repo)

`/root/Research/jetgp_30d_runtime/`: 30D timing study, GPyTorch learning-rate study, profiles,
SDEGP refactor baselines, DEGP vs SDEGP comparison.
`/root/Research/jetgp_active_rotation/`: rotation study and exploration scripts.
`/root/Research/jetgp_sdegp_partition/`: SDEGP partition prototype and results.
