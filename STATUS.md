# JetGP status

Last updated 2026-12-11, late evening (docs republished; noise floor: relative nugget chosen on the
dev cases, prototyped for DEGP, GDDEGP and SDEGP; held-out run launched). History lives in git, the PR descriptions and earlier versions of this file;
this file is where things stand now.

## Where we are

- **Active learning, `jetgp.active_learning`, complete and fast** (#63-#71, #74, #76). Design
  record: `/root/Research/jetgp_active_learning/README.md`. Docs published 12-11 (through #76).
- **Noise floor** (`/root/Research/jetgp_noise_floor/README.md`): long loops push sigma_n^2 /
  sigma_f^2 to ~1e-30 and cond(K) to 1e19. Chosen on the dev cases (12-11): a relative nugget,
  K + 1e-12 diag(K), with cond(H + eps I) <= 1 + n/eps for the diagonally scaled K. Nugget loops:
  0 failures in 54 (baseline 1 of 18); cost: RMSE ~2-4x on Branin mixed, within the run-to-run
  spread elsewhere. Prototype: branch `fix/relative-nugget` (local, 3 commits), worktree
  `/root/jetgp-nugget`: DEGP, GDDEGP and SDEGP, each passing the four checks (EPS = 0 bitwise main,
  gradient vs FD, cond bound, add == condition); tests/ 586 passed.
- **Held-out run launched 12-11 23:52** (66 loops, ~1 h, design agreed and fixed before running):
  `heldout_*.jsonl` in the study folder; read with `python summarize_heldout.py` there.

## Decisions (recent; older ones in git history of this file and the design records)

- (12-11) Nugget form eps * diag(K), eps = 1e-12 (final on the dev cases; frozen for held-out).
- (12-11) Dropped: a sigma_f upper bound (costs ~10x RMSE on Branin: the inflated sigma_f carries
  the trend a zero-mean GP lacks; does not fix sin-cos) and a raised noise floor (no bound on
  cond(K)). Adaptive jitter deferred to the held-out check, and never in training.
- (12-11) Keep fitting sigma_n by default; fixing it changed nothing on noise-free cases, so an
  opt-in noise-free option is a candidate once a misfit case agrees.
- (12-11) The to-do list lives here and in the study READMEs, not in GitHub issues.
- (12-11) A new observation's nugget is EPS x its prior variance (one rule for every model that stores
  an observation as one row of K); best_direction adds EPS K_0: exact for every kernel.
- (12-11) Held-out design: 7 cases (DEGP 2-d x4 incl. Matern and a misfit case, DEGP 5-d, GDDEGP
  with Kanran's loop, SDEGP 5-d), 3 variants x 3 seeds; accuracy against the pooled PSO-seed spread
  plus a per-case one-sided flag. Details in the study README.

## Open (in this order)

1. **Noise floor: read the held-out results** (fresh session; study README, "Held-out check:
   design" says how): failures, the bound, stops, accuracy, misfit; decide jitter from them; then
   ship for every model (DDEGP and WDEGP too: 'ddegp' SDEGP predicts with a DDEGP, which has no
   nugget yet) in small PRs, with an Observation Noise / conditioning docs section.
2. **DEGP prediction without the n x n differences** (`/root/Research/jetgp_sdegp_predict_scaling/`).
3. **A better optimizer** (JADE start dependence; L-BFGS stuck when K fails Cholesky).
4. **Front-facing docs**: SDEGP API page, README items (pinned).
5. **Observation Noise page** (all models), `sigma_data` units-invariance test (#16).

## Waiting on someone

- **Kanran**: does she reuse or warm-start hyperparameters after rebuilding with `normalize=True`? If
  yes, that is the likely cause of her poor hyperparameter updates (`add` / `normalization=` fix it);
  if no, the other suspects remain (#49, #50 directional noise with normalization; WDEGP #52, #53).
  The note and script went 12-08; nothing new is owed. In our reply: her loop needs
  `if best is None: break` since #76 (her example script never reaches it: checked 12-11).

## Pinned

- README (`docs/readme-sdegp`, local): merging WDEGP and SDEGP under one "For Large Training Sets"
  heading; the SDEGP page's Example 1 wording. Open until Sammie comes back to them.

## Smaller items

- **Conditioning** (the nugget may settle these): `sigma_f` bound (-1, 5) lets the prior variance
  reach 1e10 x the data's (does modelling work: capping it costs accuracy); SDEGP 'gddegp' with
  `normalize=False` fails its own Cholesky at noise 1e-16; the fast adapters' `_train_factor` has no
  fallback when K does not factorize; DDEGP `normalize=False` training can end on the 1e6 failure
  penalty; `wdegp_utils.determine_weights` solves K without a nugget; SDEGP's optimizer counts
  |NLL_i| > 1e8 as a failure, which a real NLL could pass at tiny noise (unverified).
- **Crashes and bugs**: GDDEGP with `rays_list=None` and `normalize=True` crashes in the constructor;
  GDDEGP with `n_order=0`, `der_indices=[]` leaves `derivative_locations` None; DDEGP cannot predict
  with `n_order=0`; DEGP `n_order=0` with `derivative_locations=None` crashes in training; DEGP does
  not check derivative data lengths against `derivative_locations`; WDEGP `n_order=0` with several
  submodels returns a standard deviation; Matern `smoothness_parameter` must be an integer;
  isotropic RQ reads alpha with `np.exp`, anisotropic with `10**`.
- **Speed**: WDEGP prediction slow; SDEGP prediction ~2x DEGP's; lower-order OTI modules for
  value-only predictions; SDEGP sizes its own OTI space by 2 x entries; scoring time grows as ray
  types accumulate in long GDDEGP loops (unverified cause).
- **API**: `rays_list` vs `rays_array` naming; `utils.pso` asserts upper > lower bound, so a
  hyperparameter cannot be fixed through its bounds.
- **Housekeeping**: auto-compile should use the env's `cmake` and clean up after a failure;
  `utils.py` docstring underlines one dash short; reorganize `tests/`; untrack
  `docs/source/coverage/` and stale `jupyter_execute/` files (the build also leaves new untracked
  coverage files); three sparse getting-started pages in no toctree; 146 docs warnings (12-11);
  about ten merged local branches to delete; the old-checkout backup bundle (400 MB,
  `/root/Research/old_jetgp_checkout_backup/`) can go once its WDEGP stash is checked.

## Parked

- **Universal kriging** (Sammie's long-standing wish, 12-11): a mean h(x)^T beta. Every row of K is a
  linear functional L_i f, so H's rows are L_i h (OTI gives the derivative rows for free). Either
  GLS/REML (new likelihood, gradient and predict per model) or a prior beta ~ N(0, B), which is the
  kernel term h(x)^T B h(x') and reaches every model and the active-learning code at once. Open:
  shared vs per-submodel beta (WDEGP, SDEGP), interplay with `normalize=True`. Cheap first check:
  does a quadratic basis remove Branin's sigma_f inflation?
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
