# JetGP status

Last updated 2026-12-08 (end of the long session). History lives in git, the PR descriptions and earlier versions
of this file; this file is where things stand now.

## Where we are

- **Active learning, `jetgp.active_learning`** (machinery, not a loop): observations of any order,
  posterior covariances, MSE / IMSE, best directions (#46, #47); GDDEGP adapter by polarization and
  SDEGP `'gddegp'` (#54); bundle constructors `jet`, `main_terms` (#56); `Action` and
  `Reference.best_action` over candidates (#57) and over a box (Sobol screening + L-BFGS-B, #58);
  `Posterior.condition` for batches and lookahead (#60); `Reference.select_greedy` (#61, open).
  Only `add` is missing for a complete suite. Design record:
  `/root/Research/jetgp_active_learning/README.md`.
- **Noise and weighting fixes (12-08)**, found while building the GDDEGP adapter: directional
  derivatives' noise now scales like the derivative in GDDEGP, DDEGP, SDEGP, WDEGP (#49, #50; before,
  DEGP and GDDEGP on the same data differed by 31-83% in variance); WDEGP uses `sigma_data` (#52;
  it was ignored); WDEGP refuses overlapping derivative locations and weights points without
  derivatives correctly (#53; with two or more submodels they had test RMSE ~100 vs 0.002); the
  GDDEGP family refuses derivatives listed where their ray is not placed (#55; silently wrong
  before). Records: `/root/Research/jetgp_directional_noise/`, `jetgp_wdegp_overlap/`,
  `jetgp_gddegp_ray_locations/`.
- Docs: none of 12-07/08 is on the published site yet (last published 12-06).

## Decisions (recent; older ones in git history of this file and the design records)

- (12-08) Noise hyperparameter = noise of a value and of a unit-direction derivative in the model's
  inputs; a derivative along rays r_t of orders a_t gets sigma_n^2 prod |r_t|^(2 a_t).
- (12-08) AL noise: one convention for every adapter (each partial's noise, combined like the
  observation): exact for GDDEGP at first order and along axes; off-axis order >= 2 up to 2x
  GDDEGP's own (0.2% on IMSE at noise std 0.1); documented, `noise=` for exact.
- (12-08) WDEGP: a point's derivatives in at most one submodel; points without derivatives allowed,
  their kriging weight shared equally by the submodels. `sigma_data` mirrors `y_train`.
- (12-08) AL PR 3: bundles return derivatives only (values added explicitly); `jet` directions per
  point (n, m, d); `main_terms(X, order, inputs)`; `Action(name, template, cost, candidates |
  bounds)`, `best_action(..., objective=gain/cost)` returns the best and the full table; box search
  = 256 Sobol + L-BFGS-B from the top 3 (Powell rejected: jumps basins).
- (12-08) Several directional derivatives at one point are fine (the next direction moves to where
  information remains; past d independent ones the gain is 0 without noise). Directions whose
  posterior variance is below 1e-10 of the prior score 0 (fixed a LinAlgError at known-gradient
  points).
- (12-08) Stacked PRs are off in this repo (no auto-retarget; pairs merge within seconds).
- (12-08) AL PR 4: `post.condition(obs)` returns a new conditioned Posterior (chains; original
  unchanged); `select_greedy` stops at `fraction` (0.99, settable) of the bundle's reduction, or `k`,
  or `min_gain`; closure off by default.

## Open (in this order)

1. **AL PR 4c: `add`** (next, in a fresh session; Sammie wants the suite finished): 4c-i the DEGP
   family (rebuild + converted hyperparameters, per kernel), then 4c-ii GDDEGP (several directions
   at one point: a point's k-th direction as ray type k). Plan, API agreed in principle and six
   open decisions: "PR 4c plan" in the design record. Measure the derivative-noise caveat of the
   conversion first.
2. **AL fast adapters**, one model per PR, tested against the reference adapters (refining a
   best-direction action costs ~45 ms per evaluation now). Then refresh the older AL example pages.
3. **DEGP prediction without the n x n differences** (study `/root/Research/jetgp_sdegp_predict_scaling/`).
4. **Noise floor** (training drives the noise to its lower bound, 1e-10 - 1e-16).
5. **A better optimizer** (JADE start dependence; L-BFGS stuck when K fails Cholesky).
6. **Front-facing docs**: republish the site (12-07/08 work), SDEGP API page, README items (pinned).
7. **Observation Noise page** (all models), `sigma_data` units-invariance test (#16).

## Waiting on someone

- **Kanran (via Sammie's team)**: poor hyperparameter updates in their BAL loop (questions in git
  history of this file: model, kernel, `normalize`, optimizer, warm starts, N and d). New suspects
  12-08: if they use GDDEGP / DDEGP / WDEGP with `normalize=True` and non-negligible noise (#49,
  #50), WDEGP `sigma_data` (#52), or WDEGP with points without derivatives (#53).

## Pinned

- README (`docs/readme-sdegp`, local): merging WDEGP and SDEGP under one "For Large Training Sets"
  heading; the SDEGP page's Example 1 wording. Open until Sammie comes back to them.

## Smaller items

Lower-order OTI modules for value-only predictions; GDDEGP prior diagonal with differing per-point
rays (0.17 s path); WDEGP prediction slow; SDEGP prediction ~2x DEGP's; WDEGP `n_order=0` with
several submodels returns a standard deviation; DDEGP cannot predict with `n_order=0`; DEGP
`n_order=0` with `derivative_locations=None` crashes in training; DDEGP `normalize=False` training can
end on the 1e6 failure penalty (seen 12-08); `wdegp_utils.determine_weights` solves K without a
nugget (large weights of both signs); auto-compile should use the env's `cmake` and clean up after a
failure; Matern `smoothness_parameter` must be an integer; `rays_list` vs `rays_array` naming;
reorganize `tests/` and the top-level `active_learning/` scripts; untrack `docs/source/coverage/` and
stale `jupyter_execute/` files; three sparse getting-started pages in no toctree; ~300 docs warnings
(the getting-started pages' broken references show when they are rebuilt); the old-checkout backup
bundle (400 MB, `/root/Research/old_jetgp_checkout_backup/`) can go once its WDEGP stash is checked.

## Parked

- **Ray placement decoupled from derivative entries** (GDDEGP API: e.g. second derivatives without
  first derivatives at the same points; #55 refuses such input for now).
- **Forsythe's conjecture resolved** (relevant if prediction moves to an iterative solver).
- **Backward elimination** for `select_greedy`; **active subspace** (DDEGP + W-perp, input rotation);
  **Faa di Bruno through singleton/pair partitions**; **accuracy follows the observation count**;
  **higher-order structured gradients**; **pyoti's virtual-memory reservation**; **streaming
  SDEGP**; **GPU support**.
- **Reading the l^2 invariant-subspace paper** (free time, not project work): notes in the corner's
  `open_threads.md`.
