# JetGP status

Last updated 2026-12-07 (end of session). History lives in git, the PR descriptions and earlier
versions of this file; this file is where things stand now.

## Where we are

- **Unified SDEGP framework done** (12-06 to 12-07): `submodel_type` = `'degp'`, `'ddegp'` (global
  `rays`, #35), `'gddegp'` (per-point `rays_list`, each block a full GDDEGP model, #39), with
  `partition_scaling` (#40/#41) and the study that kept `"auto"` (#42). Structured gradients for
  DDEGP (#36), WDEGP/SDEGP `'ddegp'` (#38); the squared-distance structure without n × n × d
  arrays (#37). Morris 20D: DDEGP training 3.69 → 1.77 s (N = 200); SDEGP `'gddegp'` 3.1× faster
  than full GDDEGP at N = 500 (NRMSE 33% higher).
- **Benchmarks page live** (#29/#30, 12-06). Site last published 12-06 (4b24e89): today's features
  are not in the docs yet.
- Study data: `tests/data/` (benchmarks; `results_sdegp_partition_scaling_*.json`); local studies in
  `/root/Research/jetgp_*` (each with a README).

## Decisions (recent; older ones in git history of this file)

- (12-06) Unified SDEGP in place, small stacked PRs; `y_train` list-only; switch named `submodel_type`.
- (12-07) Directional partitions: plain balanced k-means by default (rays do not identify the
  coordinate S_k); `'slice'` needs estimated S_k. `partition_scaling`: `"projection"` (exact when the
  gradient direction is among the rays) or `"random_directions"` (only for random rays: wrong for
  chosen ones). PR 4 (Morris, held out on Borehole): even the true S_k gain ≤ 8%, so `"auto"` stays.
- (12-07) GDDEGP's real use is chosen directions (gradient direction plus others, active learning);
  DDEGP's a known active subspace (Sammie). Studies include those strategies, not only random ones.
- (12-07) `TrainingStructure` stores O(n·d); SDEGP's small blocks keep the fused squared distance
  (structured costs ~28 µs per call); no size rule for full models (negligible there).
- (12-07) Timings inside `jetgp.threads.limit_blas_threads()` (CLAUDE.md); earlier per-call timings
  were not (training-run gains were).
- (12-05) Prediction in 256 MB blocks; structured gradients need modules rebuilt from the current
  `cmod_writer` (`onumm{1,2,3,4,6,8,10,20}n2` here).

## Open (in this order)

1. **DEGP prediction without the n × n differences** (next PR). Full DEGP stores its 20 training
   difference arrays densely in the 20-basis order-2 OTI module: 231 coefficients per entry, 2 of
   them nonzero, 37 KB per pair (measured: +1.66 GB at N = 200, +3.74 GB at N = 300, 20D), so ~37 GB at
   N = 1000 while K is 3.5 GB. Plan: build the training K in row blocks (b × n OTI arrays, all kernels
   and orders), Cholesky in place: SDEGP's exact prediction to N ≈ 1500 in 20D. Beyond that K itself,
   (N(1 + d))², does not fit: approximate prediction (local DEGP, SDEGP-block predictor, iterative
   solver) is a decision for us. Study folder: `/root/Research/jetgp_sdegp_predict_scaling/`.
2. **Noise floor** (own PR): training may drive the noise to 1e-16; on Borehole (random directions,
   N ≥ 500) it reached 1e-7 – 1e-10, prediction's Cholesky failed (18 runs) and NRMSE grew with N.
3. **A better optimizer**: single JADE runs depend on their starting population (±30% NRMSE between
   near-identical runs, 12-07); L-BFGS returns its start unchanged when K fails Cholesky there.
4. **Front-facing SDEGP docs**: an SDEGP API reference page (none exists), today's features
   (`'ddegp'`, `'gddegp'`, `partition_scaling`), the README items and the SDEGP page's Example 1
   wording (pinned, below), then republish the site.
5. **Observation Noise page** (all eight models): `sigma_data` units-invariance test (#16), fix, examples.
6. **SDEGP acquisition functions** on the current class.

## Waiting on someone

- **Kanran (via Sammie's team, 12-07)**: poor hyperparameter updates in their BAL loop, no details yet.
  Questions to ask: model and kernel, `normalize`, optimizer and budget, re-optimized from scratch or
  warm-started, N and d where quality drops, "Cholesky decomposition failed" warnings. Items 2 and 3
  are likely suspects. Sammie to reply (Claude can draft).

## Pinned

- README (`docs/readme-sdegp`, local): merging WDEGP and SDEGP under one "For Large Training Sets"
  heading; the SDEGP page's Example 1 wording. Open until Sammie comes back to them.

## Smaller items

WDEGP prediction slow (~30 s for 2000 points at N = 200); SDEGP prediction ~2× DEGP's; WDEGP with
`n_order=0` and several submodels returns a standard deviation; DDEGP cannot predict with
`n_order=0`; DEGP with `n_order=0` and `derivative_locations=None` crashes in training; auto-compile
should use the env's `cmake` and clean up after a failure (CLAUDE.md); Matérn `smoothness_parameter`
must be an integer; `rays_list` vs `rays_array` naming; reorganize `tests/` and `active_learning/`;
untrack `docs/source/coverage/` and stale `jupyter_execute/` files; three sparse getting-started
pages in no toctree; the docs build's ~300 warnings.

## Parked

- **Active subspace** (12-06): DDEGP on w1, w2 had ~1.7× DEGP's error. Test DDEGP + all of W⊥ (zero
  derivatives) and Sammie's GDDEGP version, w1, w2 plus 1–2 random directions in W⊥ per point; with
  axis-aligned kernels an oblique W⊥ cannot enter the length scales, so pair it with input rotation.
- **Sequential active-learning directions** (12-07): one-shot max-variance directions all pick the
  same few coordinates (Morris: 97–99% on 3 inputs) and predict worse than random; update the
  posterior between points instead.
- **Faà di Bruno through singleton/pair partitions** (12-05; Sammie 12-07: its own study): K from a
  one-variable jet of κ, no OTI differences (~1 GB DDEGP, ~3 GB GDDEGP at N = 1000).
- **Accuracy follows the observation count** (12-06, one seed); **higher-order structured gradients
  for the DEGP family**; **input rotation by the gradient covariance**; **pyoti's virtual-memory
  reservation**; **streaming SDEGP**; **GPU support**.
