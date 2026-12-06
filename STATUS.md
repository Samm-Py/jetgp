# JetGP status

Last updated 2026-12-06. History lives in git and the PR descriptions; this file is where things stand now.

## Where we are

- Merged 2026-12-05, the optimization pass (#19–#26): prediction in blocks for every model (#19–#21;
  #21 also fixes WDEGP's DEGP-submodel derivative variances), structured squared distances and
  length-scale gradients for GDDEGP (#22–#23, new module method `set_all_derivs_fast`), DEGP and
  WDEGP (#24) and SDEGP (#25). Earlier: #5–#18.
- Paper benchmarks (Sections 4.2–4.4) all rerun on this laptop (`Research/jetgp_benchmarks/paper_rerun/`):
  - **JetGP** (2026-12-05, main at a4ca0db, static modules rebuilt; `data_jetgp_final/`): 32 cases ×
    5 seeds, no failures, accuracy matches July to 4 figures. Against 12-04 on this laptop: GDDEGP
    n = 200 with 1 / 2 / 3 directions 3.0 / 7.2 / 14.7 → 1.3 / 2.4 / 4.5 s, DEGP Morris n = 100 1.17×
    faster, cases under ~1 s within noise. Newly possible: DEGP Morris n = 200 (102 s), WDEGP
    n = 100 / 200 (standard 9.1 / 43.3 s, grouped 7.5 / 29.2 s).
  - **Baselines** (12-04/05, env `jetgp_bench`): GPyTorch errors match July, GEKPLS within 6%.
  - **GPyTorch Morris n = 200** (12-05/06): the 12-04 OOM came from the paper script's unbatched
    prediction with variances (training peaks at 1.8 GB). Rerun with the mean predicted in batches
    of 200 (`pred_mode = mean_only_batched_200`): 4 budgets × 5 seeds, no failures. NRMSE matches
    July within 0.5% per seed; training takes 1.34× July's (median 235 / 463 / 1164 / 2334 s at
    100 / 200 / 500 / 1000 iterations).
  - **SDEGP vs DEGP vs WDEGP** (Morris n = 20 / 100 / 200, 5 seeds, SDEGP at ~10 and ~5 points per
    group, m ≥ 3). At n = 200, NRMSE / training: DEGP 9.56e-3 / 102 s, SDEGP 1.26e-2 / 11.2 s (m = 20)
    and 1.34e-2 / 7.0 s (m = 40), WDEGP 2.49e-2 / 43 s (grouped 2.71e-2 / 29 s). SDEGP beats WDEGP
    on both at every n. Morris only.

## Decisions (2026-12-05 unless dated)

- Prediction blocks of 256 MB (`utils.PREDICT_MEMORY_BYTES`); variance diagonals from small
  test–test sub-blocks (GDDEGP's per-point rays make the derivative prior variance differ by point).
- Structured gradients: any order for GDDEGP; first order only for DEGP, WDEGP (DEGP submodels) and
  SDEGP. The squared-distance speedup needs modules rebuilt from the current `cmod_writer`
  (`onumm{2,4,6,8,10,20}n2` rebuilt here; others fall back).
- The Benchmarks page reports training time and NRMSE, not prediction times.
- (2026-12-06) Benchmarks page outline agreed (overview, setup, DEGP vs baselines, active subspace,
  GDDEGP, WDEGP, SDEGP, reproducing). Fig. 1 style: NRMSE and training time against N in two rows,
  log–log, ticks "6 (d)"; every point on its N (no sideways nudge); faint marks per seed, lines
  through the means. Colours: JetGP orange; GPyTorch a blue ramp, darker = more iterations; GEKPLS
  light aqua circles, GEKPLS-ndim dark teal squares (validated). Mock-up script in
  `Research/jetgp_benchmarks/paper_rerun/docs_figures/`.
- (2026-12-06) Benchmarks tables: absolute mean NRMSE and training time visible under each figure;
  the paper's ratios to JetGP in a collapsed `sphinx_design` dropdown below. The text stays in words,
  with at most one headline number per section (Sammie: ratios would swamp the prose). Keep the
  section texts short, about three sentences (Sammie: "short and sweet is fine on this page").
- (2026-12-06) The rerun's raw results replace July's in `tests/data/` (Sammie: keep this run's
  timings in the repo, not July's); July's stay reachable at the tag `softwarex-2026-data` (on
  `af9b05e`), named in `tests/data/README.md`. Benchmark scripts gain the optional `DATA_DIR`;
  new `gpytorch/gpytorch_morris_batched.py`, `jetgp_sdegp/jetgp_sdegp_morris.py`,
  `bash_scripts/run_jetgp_sdegp.sh`. The page's plotting script goes in `tests/plots/` and writes
  committed PNGs into `docs/source/benchmarks/`; the docs build does not re-plot.
- (2026-12-06) Benchmarks figures (`tests/plots/plot_benchmarks_page.py`): Figs. 1–4 in Fig. 1's line
  style, Fig. 5 (SDEGP) too: an accuracy–cost plot was tried and dropped, since it invites comparing
  SDEGP at N = 200 with DEGP at N = 100, i.e. twice the data; for expensive simulations compare at
  the same N (side agent's note, Sammie agreed). Each method keeps its colour on every figure; the section's own model is
  violet, SDEGP magenta. Figs. 2–4 show GPyTorch at 100 and 1000 iterations (violet fails against
  the middle blues); the tables list all four where the paper did.
- (2026-12-06) GPyTorch is reported as run: Adam at PyTorch's default learning rate (0.001), which the
  page states; no tuned rerun (Sammie: default settings are fair in one sense, unfair in another).
  Its error still falls from 100 to 1000 iterations, so phrase comparisons as "with default Adam
  settings". GEKPLS-ndim differs from GEKPLS by `extra_points = d` (not the PLS components; both use d).
- (2026-12-06) GPyTorch Morris n = 200 appears like the other cases, with a footnote: its posterior
  mean was predicted in batches of 200 test points to fit in 12 GB (training and NRMSE unaffected).
- (2026-12-06) The page's setup text, agreed: "All timings come from one laptop (AMD Ryzen 7 5800HS,
  8 cores, 12 GB under WSL 2), run one case at a time. JetGP and GEKPLS (SMT 2.10.1) use NumPy with
  OpenBLAS; GPyTorch 1.13 uses PyTorch 2.2.2 with Intel MKL. On this processor, MKL takes about
  1.25× as long as OpenBLAS to multiply double-precision matrices and factors them 2–3× faster, so
  part of a timing gap between libraries can come from the BLAS rather than the method." Measured
  2026-12-06, N = 2100 / 4200, 3 runs: matmul ratio 1.23–1.29 (one 1.50), Cholesky 0.31–0.56.
- (2026-12-06) The paper's WDEGP n = 100 / 200 numbers are confirmed by the rerun: DEGP/WDEGP NRMSE
  0.49 / 0.38 vs July's 0.52 / 0.39, training time 2.08 / 2.36 vs 1.93 / 2.16. July's raw results
  for them are missing (`results_wdegp_morris.json` holds only three n = 20 runs; the ratios survive
  in `benchmark_ratios_wdegp.csv`).

## Open (in this order)

1. **Benchmarks docs page**: written and reviewed paragraph by paragraph (2026-12-06), on
   `docs/benchmarks-page`, stacked on PR #29 (rerun data in `tests/data/`). Next: merge #29, then the
   page PR, then publish the docs (gh-pages; ask before pushing). Still open: the pinned Example 1
   wording (open until Sammie comes back to it).
2. **SDEGP in the front-facing docs** (Sammie, 2026-12-05): the GitHub README, the module overview
   page, possibly an SDEGP tab in the theory manual (sliced likelihood, partitions, when it pays
   off). Review paragraph by paragraph; build the docs on a quiet machine.
3. **Observation Noise page** (all eight models): check `sigma_data` with the units-invariance test
   from #16 (WDEGP discards its normalized noise), fix, then write the examples.
4. **DEGP interface**: accept `grads=` (padded array) alongside the list form; one helper shared
   with SDEGP.
5. **SDEGP acquisition functions**: rebuilt on the current class.
6. **A better optimizer** (Sammie, 2026-12-04): single JADE runs depend on their starting
   population and short runs stop at noise-dependent points.

Smaller items: reorganize `tests/` and `active_learning/` (Sammie, 2026-12-06: another time); WDEGP prediction is slow at n = 200 (~30 s for 2000 points; weights recomputed per
block); SDEGP prediction takes ~2× DEGP's (hypothesis: no cached Cholesky); rebuild further static
modules when a model needs the setter (e.g. `onumm2n4`); WDEGP with `n_order = 0` and several
submodels returns a standard deviation as its second output; untrack `docs/source/coverage/`; the
docs build's 276 warnings; Matérn `smoothness_parameter` must be an integer; `rays_list` vs
`rays_array` naming.

## Parked

- **Why DDEGP trails DEGP on the active subspace** (2026-12-06, untested): the gradient lies in
  span{w1, w2}, so the two directional derivatives determine it, yet DDEGP has ~1.7× DEGP's error at
  N = 50/100. Hypothesis: the full gradient also says the function is flat in the other 8 directions.
  Test: DDEGP with w1, w2 plus 8 orthogonal directions carrying zero derivatives; should match DEGP.
- **Higher-order structured gradients for the DEGP family** (Sammie, 2026-12-05: not needed yet):
  second-order DEGP at 20 inputs has 10,626 derivative slots instead of 231. Unmeasured.
- **Kernel derivatives from s through singleton/pair partitions** (Sammie and Claude, 2026-12-05;
  untested): s is quadratic in the OTI perturbations, so Faà di Bruno keeps only blocks of size 1
  and 2, D_α(κ∘s) = Σ_π κ^(|π|)(s) Π_{B∈π} D_B(s). With s from the rays (`TrainingStructure`), K would
  need only a one-variable jet of κ: no 2q-basis OTI numbers for GDDEGP, at any order. Open:
  repeated indices, fitting it into K's assembly.
- **Input rotation by the gradient covariance**, **pyoti's virtual-memory reservation**,
  **streaming SDEGP**, **GPU support** (see git history of this file).

## Local study data (not in the repo)

- `/root/Research/jetgp_benchmarks/`: paper rerun (`paper_rerun/`: scripts, logs, results; the
  GPyTorch Morris files as they were before the n = 200 rerun in `data_backup_2026-12-05/`; July's
  results in `/root/Research/jetgp_2/jetgp/tests/data/`), backups of the July static modules (`otilib_static_backup_2026-12-05/`).
- `/root/Research/jetgp_30d_runtime/`, `jetgp_active_rotation/`, `jetgp_sdegp_partition/`,
  `jetgp_sdegp_der_indices/` (each with its results).
