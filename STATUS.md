# JetGP status

Last updated 2026-12-05 (afternoon). History lives in git and the PR descriptions; this file is where things stand now.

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
     **GPyTorch Morris n = 200 does not fit in 12 GB** (6/6 OOM-killed; July's machine had 32 GB).
     Relative to the paper's Intel machine, GEKPLS runs 10–35% faster here and GPyTorch 30–45%
     slower at larger sizes; PyTorch uses MKL, whose float64 matmul is 15–35% slower than OpenBLAS
     on this AMD CPU (Cholesky 25–30% faster).
   - Corrections to 12-04: JetGP's DEGP Morris n = 200 had also failed silently (prediction OOM);
     WDEGP's n = 100 OOM was prediction, not training (training peaks at 2.0 GB). Both fixed by #19–#21.
   - Next: **rerun JetGP's part** (all of 4.2–4.4, now including DEGP Morris n = 200 and WDEGP
     n = 100/200, standard and grouped) once #25 is merged, on a quiet machine.
   - Then decide, one at a time: how to show GPyTorch Morris n = 200 (proposed: "out of memory
     (12 GB)", ran on the paper's 32 GB machine); how to state the BLAS libraries (proposed: name
     them and give the same-machine numbers above); decision 3 (SDEGP section); the pinned
     Example 1 wording. Ask Sammie where the paper's WDEGP n = 100/200 numbers came from (July's
     file has only n = 20).
2. **Observation Noise page** (all eight models): check `sigma_data` in each with the units-invariance
   test from #16 (WDEGP discards its normalized noise), fix, then write the examples.
3. **DEGP interface**: accept `grads=` (padded array) alongside the list form; one helper shared
   with SDEGP.
4. **SDEGP acquisition functions**: rebuilt on the current class.
5. **A better optimizer** (Sammie, 2026-12-04): single JADE runs depend on their starting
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
