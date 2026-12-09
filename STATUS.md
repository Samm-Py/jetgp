# JetGP status

Last updated 2026-12-09 (evening: old active-learning framework removed, two engine fixes, cost-regime
page, docs published, noise-floor study started). History lives in git, the PR descriptions and
earlier versions of this file; this file is where things stand now.

## Where we are

- **Active learning, `jetgp.active_learning`, complete and fast** (12-07/08: #63-#71). Design record:
  `/root/Research/jetgp_active_learning/README.md`.
- **12-09**: the top-level `active_learning/` folder (old weighted-MPV framework), its three example
  pages and the old theory page removed (#73; code kept under the tag `active-learning-report-code`).
  Known observations gain nothing (#74: every inverse drops directions below 1e-10 of their prior
  variance). New executed page "Do the Choices Follow the Costs?" (#75). **Docs published 12-09**
  (everything through #75). `best_action` returns `best = None` when nothing has a positive gain
  (#76, open).
- **Noise floor study started**: `/root/Research/jetgp_noise_floor/README.md`. Long DEGP loops all
  failed before 40 rounds (7 zero-gain replicates, 2 scoring crashes); with #76 all 9 stop cleanly,
  but the conditioning is still the root: training drives sigma_n^2 / sigma_f^2 to ~1e-30, cond(K) up
  to 1e19, and #74's rule cannot help once cond(K) passes ~1e10.

## Decisions (recent; older ones in git history of this file and the design records)

- (12-09) Old framework removed rather than ported one for one; rebuilt as checks on the new API
  (cost-regime page; HYPAD spread vs density later, as a study with a fair budget).
- (12-09) Known observations: (posterior variance + noise) / prior variance < 1e-10 gains nothing,
  in scores, conditioning, greedy selection and directions (#74).
- (12-09) Cost-regime page: 5 starting designs, counts printed by the page, not copied into prose;
  cost-aware wins 4 of 5 with cheap gradients, 5 of 5 with cheap values (#75).
- (12-09) `best_action` with no positive gain: `best` is None, loops stop on it (option (a), #76).

## Open (in this order)

1. **Noise floor, the conditioning fix** (plan in the study README, "Next 2"): compare (A) the
   noise bound, (B) a nugget relative to sigma_f^2 (or eps diag K), (C) adaptive jitter, and a
   tighter sigma_f upper bound, by rerunning `where_it_bites.py` per variant; then held-out cases
   (other functions, d = 5, GDDEGP, SDEGP). Start fresh, from the README.
2. **Kanran follow-up**: her answer (below); tell her about #74 / #76 (`if best is None: break`);
   then adapt the script to her real problem if useful.
3. **Publish the docs again** after #76 (the loop page's stop).
4. **DEGP prediction without the n x n differences** (`/root/Research/jetgp_sdegp_predict_scaling/`).
5. **A better optimizer** (JADE start dependence; L-BFGS stuck when K fails Cholesky).
6. **Front-facing docs**: SDEGP API page, README items (pinned).
7. **Observation Noise page** (all models), `sigma_data` units-invariance test (#16).

## Waiting on someone

- **Kanran**: does she reuse or warm-start hyperparameters after rebuilding with `normalize=True`? If
  yes, that is the likely cause of her poor hyperparameter updates (`add` / `normalization=` fix it);
  if no, the other suspects remain (#49, #50 directional noise with normalization; WDEGP #52, #53).
- **Sammie**: merge #76.

## Pinned

- README (`docs/readme-sdegp`, local): merging WDEGP and SDEGP under one "For Large Training Sets"
  heading; the SDEGP page's Example 1 wording. Open until Sammie comes back to them.

## Smaller items

`sigma_f` bound (-1, 5) lets the prior variance reach 1e10 x the normalized data's (Branin: 10^2.3
after a few dozen points); SDEGP 'gddegp' with `normalize=False` fails its own Cholesky at noise
1e-16; the fast adapters' `_train_factor` has no fallback when K does not factorize; GDDEGP with
`rays_list=None` and `normalize=True` crashes in the constructor, and with `n_order=0`,
`der_indices=[]` leaves `derivative_locations` None; scoring time grows as ray types accumulate in long
GDDEGP loops (unverified cause); SDEGP sizes its own OTI space by 2 x entries; DEGP does not check
derivative data lengths against `derivative_locations`; isotropic RQ reads alpha with `np.exp`,
anisotropic with `10**`; `utils.py` docstring underlines one dash short; lower-order OTI modules for
value-only predictions; WDEGP prediction slow; SDEGP prediction ~2x DEGP's; WDEGP `n_order=0` with
several submodels returns a standard deviation; DDEGP cannot predict with `n_order=0`; DEGP
`n_order=0` with `derivative_locations=None` crashes in training; DDEGP `normalize=False` training can
end on the 1e6 failure penalty; `wdegp_utils.determine_weights` solves K without a nugget; auto-compile
should use the env's `cmake` and clean up after a failure; Matern `smoothness_parameter` must be an
integer; `rays_list` vs `rays_array` naming; reorganize `tests/`; untrack `docs/source/coverage/` and
stale `jupyter_execute/` files; three sparse getting-started pages in no toctree; ~250 docs warnings;
about ten merged local branches to delete; the old-checkout backup bundle (400 MB,
`/root/Research/old_jetgp_checkout_backup/`) can go once its WDEGP stash is checked.

## Parked

- **HYPAD spread vs density** (the removed page's question, with a fair budget), as a study.
- **Ray placement decoupled from derivative entries** (GDDEGP API; #55 refuses such input for now).
- **Forsythe's conjecture resolved** (relevant if prediction moves to an iterative solver).
- **Backward elimination** for `select_greedy`; **active subspace** (DDEGP + W-perp, input rotation);
  **Faa di Bruno through singleton/pair partitions**; **accuracy follows the observation count**;
  **higher-order structured gradients**; **pyoti's virtual-memory reservation**; **streaming
  SDEGP**; **GPU support**; **DDEGP and WDEGP `Posterior` adapters**; **cost-ratio sweep** for the
  cost-regime page.
- **Reading the l^2 invariant-subspace paper** (free time, not project work): notes in the corner's
  `open_threads.md`.
