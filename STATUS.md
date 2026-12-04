# JetGP status

Last updated 2026-12-04. History lives in git and the PR descriptions; this file is where things stand now.

## Where we are

Merged 2026-12-03/04:

- #5–#9: untrack cache/profiler output; pyoti auto-compile without `fork()`; K⁻¹ for the NLL gradient
  via LAPACK `dpotri`; BLAS threads limited to physical cores (`JETGP_BLAS_THREADS`); SDEGP builds
  each submodel's kernel on its own points.
- #11: GDDEGP Cholesky-vs-fallback tests compare on the right scale; unused helpers removed.
- #12: **SDEGP tree-structured sliced likelihood.** Groups joined by a tree (pair blocks +1, group
  blocks −(deg − 1)); `partition="balanced_kmeans"` (default: equal-size k-means in √S-scaled
  coordinates, minimum spanning tree; 10 restarts up to N = 2000, 1 above), `"slice"` (the paper's
  chain, unchanged), or a callable. Fixed output normalization (deduplicated by value). SDEGP
  getting-started doc revised; its kernel and likelihood figures were wrong and are fixed.
- #13, #14: docs source buttons point at `main`; `conf.py` sets `OMP_NUM_THREADS=2` and the kernels'
  `PYTHONPATH`, so `make html` works on this laptop. gh-pages rebuilt and published 2026-12-04.

Key numbers (development laptop, quiet machine, 5 seeds unless noted):

| Case | Time | NRMSE (median) |
|---|---|---|
| Full DEGP, Morris 20D, n = 100 | 20.6 s | 1.46e-2 |
| SDEGP balanced k-means, m = 9 / 20 | 7.1 / 3.7 s | 1.67e-2 / 1.82e-2 |
| SDEGP slicing, m = 9 / 13 | 7.3 / 5.7 s | 1.80e-2 / 1.83e-2 |
| Full DEGP, 30D Rosenbrock, n = 100 (3 seeds, 12-03) | 74 s → 46 s after #7/#8 | — |

Balanced k-means vs slicing: 17/20 seed wins on Morris (m = 9–25), 15/20 held out (borehole, OTL),
7/10 on Branin at N = 15. At N = 15 (the tutorial) SDEGP is 2–4× slower than DEGP; it pays off as
n and d grow. GPyTorch comparison (Morris): JetGP more accurate under every learning rate tried; the
paper's GPyTorch used Adam's default 0.001 for stability, worth stating in future comparisons.

## Open

1. **Conditioning at the optimum.** Optima often sit at near-singular K: cond(K) ≈ 7e16 in a 2D test,
   σₙ = 10^-12.4 in the GDDEGP Branin unit test, σₙ ≈ 1e-11 in the SDEGP tutorial (whose second-order
   prediction prints a Cholesky-fallback warning). Plan: measure cond(K) at existing optima and compare
   with optimizer evaluation counts; if common, test noise floors 1e-10/1e-8/1e-6 on Morris and confirm
   on held-out functions.
2. **Follow-up PRs (decided 2026-12-04):** (a) a Benchmarks docs page: when SDEGP pays off, and the
   paper's benchmarks rerun on current code (static results + scripts); (b) custom derivative sets in
   SDEGP (`der_indices`), deciding there what the partition does with incomplete first-order data.
3. Candidate chore: untrack `docs/source/coverage/` (generated; every docs build rewrites it).
4. SDEGP speed: shared blocks instead of per-submodel kernels (~18% est.); LAPACK directly for the
   many tiny Cholesky factorizations (~10% est.).
5. Docs: performance notes (`JETGP_BLAS_THREADS`; batch `predict` at high dimension); the build reports
   276 warnings and 12 non-fatal errors (malformed tables in the three sparse pages, `np.ix_` in
   docstrings, autodoc entries for a nonexistent `jetgp.wddegp`).
6. Paper/docs follow-ups from the 2026-11-20 review: Matérn smoothness_parameter ≥ n_order (and a
   check); `rays_list` vs `rays_array` naming; numeric slips.

## Parked

- **Input rotation by the gradient covariance (active subspace).** Rotating inputs by eig(E[g gᵀ])
  helped only the synthetic `active_subspace_10d` (9–51×); no gain on OTL/borehole, ~2× worse on
  Morris. Post-hoc hypothesis: with gradient data the relevant matrix is the curvature E[H H]
  (axis-aligned for OTL and Morris). Needs held-out functions and an estimate of E[H H] from
  first-order data.
- **pyoti's virtual-memory reservation** (~2.75 GB per OpenMP thread): `fork()` fails after
  `import pyoti` on small machines. Handled for the auto-compile (`posix_spawn`) and the docs build
  (`OMP_NUM_THREADS=2`); a real fix in otilib (`mmap(MAP_NORESERVE)`) needs a buffer ownership audit.
- **Streaming SDEGP** (sliced likelihood updates locally; prediction is the bottleneck) and **GPU
  support** (dense algebra ports easily, OTI kernels are CPU-only C).

## Next

The conditioning study (open item 1), or one of the follow-up PRs (open item 2).

## Local study data (not in the repo)

- `/root/Research/jetgp_30d_runtime/`: 30D timing, GPyTorch learning-rate study, profiles, SDEGP baselines.
- `/root/Research/jetgp_active_rotation/`: rotation study, spectra, exploration scripts.
- `/root/Research/jetgp_sdegp_partition/`: partition prototype, results, Branin check, quiet-machine
  re-timing and restart check (`retime/`).
