# JetGP status

Last updated 2026-12-04 (late evening). History lives in git and the PR descriptions; this file is where things stand now.

## Where we are

- Merged 2026-12-03/04: #5–#9 (perf and build fixes), #11 (GDDEGP tests), #12 (SDEGP tree-structured
  sliced likelihood, balanced k-means partition), #13–#15 (docs build, gh-pages, status), and
  **#16: DEGP noise normalization** (function-value noise was never divided by std_y, derivative noise
  was misplaced with `derivative_locations` subsets, the caller's `sigma_data` was modified in place).
- **Open: #17, SDEGP matches DEGP's model capabilities**: `der_indices`, `derivative_locations`,
  `sigma_data` (accepted but unused before), `return_full_cov`, `n_order=0`, stored `params`; a fix
  to the gradient's slow path; docs Example 3 (incomplete derivative data, m = 3). Waiting on Sammie.

Key numbers (development laptop, quiet machine, 5 seeds unless noted):

| Case | Time | NRMSE (median) |
|---|---|---|
| Full DEGP, Morris 20D, n = 100 | 20.6 s | 1.46e-2 |
| SDEGP balanced k-means, m = 9 / 20 | 7.1 / 3.7 s | 1.67e-2 / 1.82e-2 |
| SDEGP slicing, m = 9 / 13 | 7.3 / 5.7 s | 1.80e-2 / 1.83e-2 |

## Decisions (2026-12-04)

- SDEGP mirrors DEGP's model capabilities; `grads` stays one padded `(N, n_der)` array.
- Partition with missing first derivatives: averaged over observed points; an input with none gets
  the mean of the known S_k (vs max / no scaling: 0.99 vs 1.01 / 1.14 of the oracle's NRMSE,
  held out on OTL 1.03 vs 0.98 / 1.08; mean and max indistinguishable at 5 seeds).
- Docs Example 3 uses m = 3: at 15 points, m = 5 (groups of 3) gave SDEGP 2–5× DEGP's median error.
- Observation noise gets its own docs page covering every model; DEGP gets the `grads=` array form
  in a separate, non-breaking PR.

## Open (in this order)

1. **Benchmarks docs page** (paper Sections 4.2–4.4 rerun, then SDEGP: when it pays off).
   Decided 2026-12-04: the paper's JADE budget (10 generations, pop 10: on borehole, OTL, Morris and
   active subspace, larger budgets reached the same or worse optima; a run's optimum depends on its
   starting population, e.g. pop 20 ended 60–130 NLL units worse on borehole/OTL); all of 4.2–4.4,
   not sparse DEGP; baselines re-timed on this laptop. **The paper's benchmarks ran on another machine
   (i7-10750H); this laptop is a Ryzen 7 5800HS**, so timings are compared within this laptop only.
   - Done: JetGP rerun of DEGP (4 functions), DDEGP (active subspace), GDDEGP (q = 1–3), standard
     WDEGP n = 20 (`/root/Research/jetgp_benchmarks/paper_rerun/`); reproduces July's errors to 7 figures.
   - Running overnight (started 22:47, ~midday 12-05): GEKPLS, GPyTorch 100/200/500/1000, GEKPLS-nDIM in
     env `jetgp_bench` (the paper's versions); first runs reproduce July's errors.
   - Next: **optimization pass** on DDEGP, GDDEGP, WDEGP and DEGP (Morris n = 200 is the slowest case),
     including **WDEGP memory**: standard WDEGP at n = 100 needs > 11.5 GB and was OOM-killed (July's file
     also has only n = 20; ask where the paper's n = 100/200 WDEGP numbers came from). Then rerun JetGP.
   - Decision 3 (SDEGP section) and the pinned Example 1 wording ("slightly better hyperparameters" at
     m = 5, N = 15 understates a median 4.7× error) are taken when writing the page.
2. **Observation Noise page** (all eight models): check `sigma_data` in each with the units-invariance
   test from #16 (WDEGP discards its normalized noise), fix, then write the examples.
3. **DEGP interface**: accept `grads=` (padded array, `n_bases` inferred, `der_indices` defaulting to
   all up to `n_order`) alongside the list form; one conversion helper shared with SDEGP; DEGP and
   sparse DEGP first.
4. **SDEGP acquisition functions**: rebuilt on the current class (they use an old constructor and
   import `line_profiler`); likely by delegating to DEGP's through the prediction model.
5. **A better optimizer** (Sammie, 2026-12-04): single JADE runs depend on their starting population
   (above) and short runs stop at noise-dependent points (Branin N = 15: 20 generations ended at NLL
   −91.1 to −92.1 depending on last-bit noise, 60 generations at −96.2 every time). Optima often sit at
   σₙ ≈ 1e-11, but evaluation at fixed hyperparameters is stable.

Smaller items: untrack `docs/source/coverage/` (every docs build rewrites it); SDEGP speed (shared
blocks ~18%, LAPACK for tiny Choleskys ~10%); docs performance notes and the build's 276 warnings;
Matérn: `smoothness_parameter` is the integer p in ν = p + ½, non-integers crash with a `besselk`
NameError (add a check, ≥ n_order); `rays_list` vs `rays_array` naming.

## Parked

- **Input rotation by the gradient covariance (active subspace)**: helped only the synthetic
  `active_subspace_10d`; hypothesis: the relevant matrix is the curvature E[H H].
- **pyoti's virtual-memory reservation** (~2.75 GB per OpenMP thread): handled for auto-compile and
  the docs build; a real fix in otilib needs a buffer ownership audit.
- **Streaming SDEGP** and **GPU support**.

## Local study data (not in the repo)

- `/root/Research/jetgp_30d_runtime/`: 30D timing, GPyTorch learning-rate study, SDEGP baselines.
- `/root/Research/jetgp_active_rotation/`: rotation study.
- `/root/Research/jetgp_sdegp_partition/`: partition prototype, results, re-timing.
- `/root/Research/jetgp_sdegp_der_indices/`: missing-derivative partition study (README has results).
