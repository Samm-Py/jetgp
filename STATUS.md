# JetGP status

Last updated 2026-12-09 (end of the 12-08 night session: active-learning suite finished, speed pass,
package sent to Kanran). History lives in git, the PR descriptions and earlier versions of this file;
this file is where things stand now.

## Where we are

- **Active learning, `jetgp.active_learning`, complete** (machinery, not a loop): observations of any
  order with recorded directions (`Observations.factors`), MSE / IMSE, best directions (closed form at
  first order), bundles, actions over pools and boxes, `condition`, `select_greedy`, and `add` for every
  model `Posterior` supports (DEGP, GDDEGP, SDEGP `'degp'` / `'gddegp'`; #63, #64, #67). Loop example
  page (#65). Design record: `/root/Research/jetgp_active_learning/README.md`.
- **Speed pass (12-08 night)**: fast adapters for GDDEGP and DEGP / SDEGP (#68, #70: a round 9-22x
  faster), batched finite differences in the box refinement (#69: 2.7x more at d = 10), GDDEGP OTI space
  sized by ray types (#71: training with second-order data 18x faster). A d = 5, n = 50 GDDEGP round of
  three actions: 32 s -> 1.6 s. A full 12-round loop with retraining (d = 5): ~2 s per round, scoring
  dominant; warm L-BFGS retrains matched PSO at ~30x less time. Records:
  `/root/Research/jetgp_active_learning/speed/`.
- **Kanran**: script and note sent on Teams 12-08 (`/root/Research/jetgp_active_learning/kanran/`).
- Docs: none of 12-07/08 is on the published site yet (last published 12-06).

## Decisions (recent; older ones in git history of this file and the design records)

- (12-08) `post2 = post.add(obs, values)` returns a new Posterior; the rebuilt model keeps the old
  normalization (`normalization=` option and `model.normalization` on DEGP, SDEGP, GDDEGP), so
  hyperparameters carry over and `add` = `condition`. Converting hyperparameters was dropped (8.5%
  error with second-order data).
- (12-08) Known noise (`noise=`) adds to the model's noise, as `sigma_data` does. Default noise follows
  the observation's directions: sigma_n^2 sigma_y^2 prod |v_t / sigma_x|^(2 a_t) (each model's own).
- (12-08) GDDEGP `add`: a point's k-th direction takes ray type k (new types as needed); parallel
  directions join their type; higher orders need the first-order derivative along each direction there.
- (12-08) GDDEGP training sized by ray types; `predict` grows the OTI space on demand.
- (12-08) Fast adapters are the defaults; the predict-based adapters stay as references in the tests.
- (12-08) Stacked PRs are off in this repo (no auto-retarget; pairs merge within seconds).

## Open (in this order)

1. **Kanran follow-up**: her answer below; then adapt the script to her real problem (model, sizes,
   costs, distribution) if useful.
2. **Publish the docs** (12-07/08 work) and refresh the older active-learning example pages (the
   top-level `active_learning/` scripts) onto the new API.
3. **DEGP prediction without the n x n differences** (study `/root/Research/jetgp_sdegp_predict_scaling/`).
4. **Noise floor**: training drives the noise to its lower bound; long loops then hit Cholesky failures.
5. **A better optimizer** (JADE start dependence; L-BFGS stuck when K fails Cholesky).
6. **Front-facing docs**: SDEGP API page, README items (pinned).
7. **Observation Noise page** (all models), `sigma_data` units-invariance test (#16).

## Waiting on someone

- **Kanran**: does she reuse or warm-start hyperparameters after rebuilding with `normalize=True`? If
  yes, that is the likely cause of her poor hyperparameter updates (`add` / `normalization=` fix it);
  if no, the other suspects remain (#49, #50 directional noise with normalization; WDEGP #52, #53).

## Pinned

- README (`docs/readme-sdegp`, local): merging WDEGP and SDEGP under one "For Large Training Sets"
  heading; the SDEGP page's Example 1 wording. Open until Sammie comes back to them.

## Smaller items

GDDEGP with `rays_list=None` and `normalize=True` crashes in the constructor, and with `n_order=0`,
`der_indices=[]` leaves `derivative_locations` None (predict fails; `n_order=1`, `[]`, `n_bases=2`
works); scoring time grows as ray types accumulate in long GDDEGP loops (unverified cause); SDEGP sizes
its own OTI space by 2 x entries (check as #71 did for GDDEGP); DEGP does not check derivative data
lengths against `derivative_locations`; isotropic RQ reads alpha with `np.exp`, anisotropic with
`10**`; `utils.py` docstring underlines one dash short; lower-order OTI modules for value-only
predictions; WDEGP prediction slow; SDEGP prediction ~2x DEGP's; WDEGP `n_order=0` with several
submodels returns a standard deviation; DDEGP cannot predict with `n_order=0`; DEGP `n_order=0` with
`derivative_locations=None` crashes in training; DDEGP `normalize=False` training can end on the 1e6
failure penalty; `wdegp_utils.determine_weights` solves K without a nugget; auto-compile should use the
env's `cmake` and clean up after a failure; Matern `smoothness_parameter` must be an integer;
`rays_list` vs `rays_array` naming; reorganize `tests/`; untrack `docs/source/coverage/` and stale
`jupyter_execute/` files; three sparse getting-started pages in no toctree; ~250 docs warnings; the
old-checkout backup bundle (400 MB, `/root/Research/old_jetgp_checkout_backup/`) can go once its
WDEGP stash is checked.

## Parked

- **Ray placement decoupled from derivative entries** (GDDEGP API; #55 refuses such input for now).
- **Forsythe's conjecture resolved** (relevant if prediction moves to an iterative solver).
- **Backward elimination** for `select_greedy`; **active subspace** (DDEGP + W-perp, input rotation);
  **Faa di Bruno through singleton/pair partitions**; **accuracy follows the observation count**;
  **higher-order structured gradients**; **pyoti's virtual-memory reservation**; **streaming
  SDEGP**; **GPU support**; **DDEGP and WDEGP `Posterior` adapters**.
- **Reading the l^2 invariant-subspace paper** (free time, not project work): notes in the corner's
  `open_threads.md`.
