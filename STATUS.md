# JetGP status

Last updated 2026-12-08 (night session: `add` for the DEGP family). History lives in git, the PR
descriptions and earlier versions of this file; this file is where things stand now.

## Where we are

- **Active learning, `jetgp.active_learning`** (machinery, not a loop): observations of any order,
  MSE / IMSE, best directions, bundles, actions over pools and boxes, `condition`, `select_greedy`
  (#46-#61). Tonight: known noise adds to the model's noise, as `sigma_data` does (#63);
  `Posterior.add(obs, values)` rebuilds DEGP and SDEGP `'degp'` with new observations, keeping the
  old normalization through the new `normalization=` option (#64); the loop example page (#65, open).
  Only GDDEGP's `add` (4c-ii) is missing for a complete suite. Design record:
  `/root/Research/jetgp_active_learning/README.md` (4c decisions and measurements, `pr4c/`).
- **Noise and weighting fixes (12-08)**: directional-derivative noise in GDDEGP, DDEGP, SDEGP, WDEGP
  (#49, #50), WDEGP `sigma_data` (#52), WDEGP overlapping locations (#53), GDDEGP ray locations (#55).
- Docs: none of 12-07/08 is on the published site yet (last published 12-06).

## Decisions (recent; older ones in git history of this file and the design records)

- (12-08) `post2 = post.add(obs, values)` returns a new Posterior (`.model`, `.params`); `values`
  aligned with `obs`; refused on a conditioned posterior. DEGP takes values at new points and single
  partials of any order (axis directionals as partials); refuses off-axis directionals, derivatives
  at new points without their value, replicates. SDEGP is rebuilt fresh with the same settings.
- (12-08) `add` keeps the old normalization (`normalization=old.normalization`, DEGP and SDEGP), so
  hyperparameters are unchanged and `add` = `condition` for every kernel. Converting hyperparameters
  instead was dropped: a derivative's noise follows sigma_x^(-2|alpha|), and with second-order data and
  near-singular K the covariances moved up to 8.5% (first-order checks had shown 1e-5).
- (12-08) Known noise (`noise=`) is added to the model's noise, as `sigma_data` is.
- (12-08) Noise hyperparameter = noise of a value and of a unit-direction derivative in the model's
  inputs; a derivative along rays r_t of orders a_t gets sigma_n^2 prod |r_t|^(2 a_t).
- (12-08) Stacked PRs are off in this repo (no auto-retarget; pairs merge within seconds).

## Open (in this order)

1. **AL PR 4c-ii: GDDEGP `add`** (and SDEGP `'gddegp'`), in a fresh session. Open: decision 6 (a
   point's k-th direction as ray type k; OTI cost grows with ray types); `normalization=` for GDDEGP;
   the engine's noise for off-axis order >= 2 directionals is up to 2x GDDEGP's own: measure in
   near-singular cases (it may matter, as the DEGP conversion did) and make `add` = `condition`.
2. **AL fast adapters**, one model per PR, tested against the reference adapters. Then refresh the
   older AL example pages.
3. **DEGP prediction without the n x n differences** (study `/root/Research/jetgp_sdegp_predict_scaling/`).
4. **Noise floor**: training drives the noise to its lower bound (1e-10 - 1e-16); a longer run of the
   loop example then hit Cholesky failures and an IMSE that stopped falling.
5. **A better optimizer** (JADE start dependence; L-BFGS stuck when K fails Cholesky).
6. **Front-facing docs**: republish the site (12-07/08 work), SDEGP API page, README items (pinned).
7. **Observation Noise page** (all models), `sigma_data` units-invariance test (#16).

## Waiting on someone

- **Kanran (via Sammie's team)**: poor hyperparameter updates in their BAL loop. Suspects: GDDEGP /
  DDEGP / WDEGP with `normalize=True` and noise (#49, #50), WDEGP `sigma_data` (#52), WDEGP points
  without derivatives (#53), and warm starts after rebuilding with recomputed normalization (now
  avoidable with `normalization=` or `Posterior.add`).

## Pinned

- README (`docs/readme-sdegp`, local): merging WDEGP and SDEGP under one "For Large Training Sets"
  heading; the SDEGP page's Example 1 wording. Open until Sammie comes back to them.

## Smaller items

DEGP does not check each derivative's data length against its `derivative_locations`; isotropic RQ
reads alpha with `np.exp`, anisotropic with `10**`; `utils.py` docstrings' "Parameters:" underlines
are one dash short (docs warnings); lower-order OTI modules for value-only predictions; GDDEGP prior
diagonal with differing per-point rays (0.17 s path); WDEGP prediction slow; SDEGP prediction ~2x
DEGP's; WDEGP `n_order=0` with several submodels returns a standard deviation; DDEGP cannot predict
with `n_order=0`; DEGP `n_order=0` with `derivative_locations=None` crashes in training; DDEGP
`normalize=False` training can end on the 1e6 failure penalty; `wdegp_utils.determine_weights` solves
K without a nugget; auto-compile should use the env's `cmake` and clean up after a failure; Matern
`smoothness_parameter` must be an integer; `rays_list` vs `rays_array` naming; reorganize `tests/` and
the top-level `active_learning/` scripts; untrack `docs/source/coverage/` and stale `jupyter_execute/`
files; three sparse getting-started pages in no toctree; ~250 docs warnings; the old-checkout backup
bundle (400 MB, `/root/Research/old_jetgp_checkout_backup/`) can go once its WDEGP stash is checked.

## Parked

- **Ray placement decoupled from derivative entries** (GDDEGP API; #55 refuses such input for now).
- **Forsythe's conjecture resolved** (relevant if prediction moves to an iterative solver).
- **Backward elimination** for `select_greedy`; **active subspace** (DDEGP + W-perp, input rotation);
  **Faa di Bruno through singleton/pair partitions**; **accuracy follows the observation count**;
  **higher-order structured gradients**; **pyoti's virtual-memory reservation**; **streaming
  SDEGP**; **GPU support**.
- **Reading the l^2 invariant-subspace paper** (free time, not project work): notes in the corner's
  `open_threads.md`.
