# JetGP status

Last updated 2026-12-05 (evening). History lives in git and the PR descriptions; this file is where things stand now.

## Where we are

- Merged 2026-12-05, the optimization pass: **#19–#21 prediction in blocks for every model** (memory
  no longer grows with the number of test points; variances from the diagonal only; #21 also fixes
  WDEGP's DEGP-submodel derivative variances, which were never divided by the input scales),
  **#22–#23 GDDEGP training** (squared distance and length-scale gradients from the structure of
  the differences; new generated module method `set_all_derivs_fast`), **#24 DEGP and WDEGP
  structured gradients**. Open: **#25 SDEGP structured gradients**, waiting on Sammie.
- Earlier: #5–#18 (perf, build, docs, SDEGP, DEGP noise normalization, SDEGP capabilities).

Key numbers (development laptop, Morris 20D, seed 1000, the paper's JADE budget; NRMSE unchanged):

| Case | Before (12-04) | Now |
|---|---|---|
| DEGP n = 200, predict 2000 points | OOM-killed (asked for 40 GB) | 2.7 s, 3.9 GB peak |
| DEGP n = 200, training | 111.6 s | 103.2 s |
| GDDEGP n = 200, training, 1 / 2 / 3 directions | 2.99 / 7.57 / 14.76 s | 1.39 / 2.82 / 4.54 s |
| standard WDEGP n = 100, training | 10.8 s | 8.2 s |
| SDEGP n = 100, m = 9, training | ~7.2 s | 6.05 s |

## Decisions (2026-12-05)

- Prediction blocks of 256 MB (`utils.PREDICT_MEMORY_BYTES`; 64–256 MB was fastest, 1 GB and 4 GB
  slower). Variance diagonals come from small test–test sub-blocks, not a one-point prior: GDDEGP's
  per-point rays make the derivative prior variance differ between points.
- Structured gradients: any order for GDDEGP; first order only for DEGP, WDEGP (DEGP submodels) and
  SDEGP. The squared-distance speedup needs modules rebuilt from the current `cmod_writer`
  (`onumm2n2`, `4n2`, `6n2` rebuilt here; others fall back until rebuilt).

## Open (in this order)

1. **Benchmarks docs page** (paper Sections 4.2–4.4 rerun, then SDEGP: when it pays off).
   - Baselines re-timed on this laptop overnight 12-04/05 (`Research/jetgp_benchmarks/paper_rerun/`,
     env `jetgp_bench`): GPyTorch errors match July exactly, GEKPLS within 6%; seed spread ≤ 10%.
     GPyTorch Morris n = 200 was OOM-killed 6/6: its training fits (1.8 GB peak), but the paper script's
     unbatched prediction with posterior variances needs > 11.5 GB. **Rerunning it overnight 12-05/06**
     with the mean predicted in batches of 200 (training unchanged; `run_gpytorch_morris200.sh`, results
     appended to `data/` with `pred_mode`; NRMSE matched July to 1.2e-4 in the check).
     Relative to the paper's Intel machine, GEKPLS runs 10–35% faster here and GPyTorch 30–45%
     slower at larger sizes; PyTorch uses MKL, whose float64 matmul is 15–35% slower than OpenBLAS
     on this AMD CPU (Cholesky 25–30% faster).
   - Corrections to 12-04: JetGP's DEGP Morris n = 200 had also failed silently (prediction OOM);
     WDEGP's n = 100 OOM was prediction, not training (training peaks at 2.0 GB). Both fixed by #19–#21.
   - **JetGP rerun done** (2026-12-05, 16:42–17:51, main at a4ca0db, all static modules rebuilt from the
     current `cmod_writer`; `paper_rerun/data_jetgp_final/`): 32 cases × 5 seeds, no failures, quiet
     machine. Accuracy matches July to 4 figures wherever July has data. Against Thursday's runs on this
     laptop: GDDEGP 1.7–3.3× faster (n ≥ 100), DEGP Morris n = 100 1.17×, cases under ~1 s within noise
     (a direct A/B shows the structured gradient faster per evaluation except at n = 8, by 0.05 ms).
     Newly possible: DEGP Morris n = 200 (102 s training, 2.7 s prediction), WDEGP n = 100/200
     (standard 9.1 / 43.3 s training, grouped 7.5 / 29.2 s). WDEGP prediction is slow at n = 200
     (~30 s for 2000 points; weights recomputed per block): a possible follow-up.
   - **SDEGP vs DEGP vs WDEGP** (decision 3, 2026-12-05: Morris, n = 20/100/200, the paper's protocol;
     SDEGP balanced k-means at ~10 and ~5 points per group, m >= 3): done. At n = 200, NRMSE / training:
     DEGP 9.56e-3 / 102 s, SDEGP 1.26e-2 / 11.2 s (m = 20) and 1.34e-2 / 7.0 s (m = 40), WDEGP 2.49e-2 /
     43 s (grouped 2.71e-2 / 29 s): SDEGP beats WDEGP on both at every n. Morris only, 5 seeds.
   - Decided 2026-12-05: the page reports training time and NRMSE, not prediction times.
   - Still to decide, one at a time: how to state the BLAS libraries (proposed: name them and give
     the same-machine numbers above); the pinned Example 1 wording. Ask Sammie where the paper's WDEGP n = 100/200 numbers came from: July's
     `benchmark_ratios_wdegp.csv` has ratios at n = 100/200, but `results_wdegp_morris.json` only n = 20
     (the submodel sweep used 1 generation, pop 20, no local optimizer, so it is not the source).
2. **SDEGP in the front-facing docs** (Sammie, 2026-12-05): add SDEGP to the GitHub README and the
   docs' module overview page, and possibly an SDEGP tab in the theory manual (the tree-structured
   sliced likelihood, its partitions and when it pays off, using the SDEGP vs DEGP vs WDEGP results).
   Text changes claims: review paragraph by paragraph; build the docs on a quiet machine.
3. **Observation Noise page** (all eight models): check `sigma_data` in each with the units-invariance
   test from #16 (WDEGP discards its normalized noise), fix, then write the examples.
4. **DEGP interface**: accept `grads=` (padded array) alongside the list form; one helper shared
   with SDEGP.
5. **SDEGP acquisition functions**: rebuilt on the current class.
6. **A better optimizer** (Sammie, 2026-12-04): single JADE runs depend on their starting
   population and short runs stop at noise-dependent points.

Smaller items: rebuild further static modules when a model needs the setter (e.g. second-order
GDDEGP, `onumm2n4`); WDEGP with `n_order = 0` and several submodels returns a standard deviation
as its second output; untrack `docs/source/coverage/`; docs performance notes and the build's 276
warnings; Matérn `smoothness_parameter` must be an integer p (non-integers crash in `besselk`);
`rays_list` vs `rays_array` naming.

## Parked

- **Higher-order structured gradients for the DEGP family** (Sammie, 2026-12-05: keep in mind, not
  needed yet): second-order DEGP at 20 inputs has 10,626 derivative slots instead of 231; the
  per-dimension terms would need a vectorized table. Unmeasured.
- **Kernel derivatives from s through singleton/pair partitions** (Sammie and Claude, 2026-12-05;
  untested, may not pay off): s is exactly quadratic in the OTI perturbations, so Faà di Bruno keeps
  only blocks of size 1 and 2, D_α(κ∘s) = Σ_π κ^(|π|)(s) Π_{B∈π} D_B(s) over partitions of α into
  singletons and pairs (Hermite polynomials for SE). With s built from the rays (`TrainingStructure`),
  K's derivative arrays would need only a one-variable jet of κ: no 2q-basis OTI numbers for GDDEGP,
  at any order. Open: counting with repeated indices (multisets), fitting it into K's assembly.
- **Input rotation by the gradient covariance**, **pyoti's virtual-memory reservation**,
  **streaming SDEGP**, **GPU support** (see git history of this file).

## Local study data (not in the repo)

- `/root/Research/jetgp_benchmarks/`: paper rerun (`paper_rerun/`, logs and results), backups of
  the July static modules (`otilib_static_backup_2026-12-05/`).
- `/root/Research/jetgp_30d_runtime/`, `jetgp_active_rotation/`, `jetgp_sdegp_partition/`,
  `jetgp_sdegp_der_indices/` (each with its results).
