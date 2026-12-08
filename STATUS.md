# JetGP status

Last updated 2026-12-07 (end of the evening session). History lives in git, the PR descriptions and
earlier versions of this file; this file is where things stand now.

## Where we are

- **Active-learning package `jetgp.active_learning`** (started 12-07, for the group's IMSE work and
  Kanran's cost-aware loop): machinery, not a loop. #46 (merged): `Observations` (values, partials
  of any order, gradients, Hessians, directional derivatives, bundles), `Posterior` (cov, mse),
  `Reference` (imse, imse_reduction(s)), reference adapter for DEGP and SDEGP `'degp'`.
  #47 (merged): `best_direction(s)` (IMSE closed form at first order, numerical at higher
  orders, `allowed`, `given`) and MSE without units (scaled inputs; changes #46's `mse`). Design
  decisions, checks and scripts: `/root/Research/jetgp_active_learning/README.md`.
- **Predictive variance** (#44, merged): prior variances at one test point, 3-9x faster variances
  (all models; GDDEGP with differing per-point rays keeps the sub-blocks). #45 removed the stale
  `acquisition_funcs.py` (4 models).
- Docs: AL theory page, two executed AL examples and an API page are in `main`; the site was
  last published 12-06 (none of 12-07's work is on it yet).

## Decisions (recent; older ones in git history of this file)

- (12-07) AL engine: model-agnostic engine + per-model adapters; no loop or option set
  hard-coded; MSE and IMSE; continuous or pool candidates (pool points list what is stored and
  its cost); bundles are the unit of action (closed by construction, as AD computes them), the
  training subset need not be closed (optional admissibility rule later); any derivative order;
  IMSE is the default for comparing observation types (MSE's cross-type ranking is a convention).
- (12-07) MSE: group's rho at first order, in the model's scaled inputs, Bombieri-Weyl norm at
  order >= 2 (Sammie: unitless). Per-direction relative variance rejected (chases inactive inputs).
- (12-07) `add` (PR 4) must convert hyperparameters to the new normalization: same log10 values
  after adding points change the model 20% (5 + 1 points) to 224% (5 + 5); conversion exact.
- (12-07) Docs in every AL PR; sparse variants (`*_sparse`) are experimental: out of scope.
- (12-07) AL work goes before DEGP prediction memory (nobody waiting on the latter).

## Open (in this order)

1. **AL PR 2b: GDDEGP adapter.** Per-point rays give every partial from one prediction slot:
   repeat x with a different ray at each copy (polarization). Then SDEGP `'gddegp'`.
2. **AL PR 3: actions and costs**: bundle constructors (`main_terms`, `jet`, `gradient`),
   `Action(template, cost)` (number, callable cost(x), per-pool-point costs), `best_action` over
   bounds or pools (vectorized in blocks; pool as reference set).
3. **AL PR 4**: `condition` (rank-k updates: batches, lookahead), `select_greedy` (components to
   train on; greedy IMSE reached 99% of f+grad+Hessian with 20 of 90 observations in 2D; optional
   closure rule, `allowed` hook), `add` (rebuild + converted hyperparameters, per kernel).
4. **AL fast adapters**, one model per PR, tested against the reference adapter (DEGP, GDDEGP,
   SDEGP, DDEGP; WDEGP weighted mode is not one GP: decide then). Then refresh
   `theory/active_learning.rst` and the three older AL example pages.
5. **DEGP prediction without the n x n differences** (was first): row-block K build, SDEGP's exact
   prediction to N ~ 1500 in 20D (study: `/root/Research/jetgp_sdegp_predict_scaling/`).
6. **Noise floor** (own PR): training drives the noise to 1e-10 - 1e-16 (also in both AL examples).
7. **A better optimizer** (JADE start dependence; L-BFGS stuck when K fails Cholesky).
8. **Front-facing docs**: SDEGP API page, 12-06/07 features, README items (pinned), republish.
9. **Observation Noise page** (all models), `sigma_data` units-invariance test (#16).

## Waiting on someone

- **Kanran (via Sammie's team)**: poor hyperparameter updates in their BAL loop. Questions: model and
  kernel, `normalize`, optimizer and budget, re-optimized from scratch or warm-started, N and d,
  "Cholesky decomposition failed" warnings. New suspect (12-07): with `normalize=True`, warm-starting
  from the previous round's hyperparameters after rebuilding starts from a model whose real scales
  moved (20% to 2x in early rounds). Items 6 and 7 are also suspects. Sammie to reply (Claude can draft).

## Pinned

- README (`docs/readme-sdegp`, local): merging WDEGP and SDEGP under one "For Large Training Sets"
  heading; the SDEGP page's Example 1 wording. Open until Sammie comes back to them.

## Smaller items

Lower-order OTI modules for value-only predictions (order n, not 2n: 231 -> 21 coefficients at
d = 20); GDDEGP prior diagonal with differing per-point rays (0.17 s path); WDEGP prediction slow;
SDEGP prediction ~2x DEGP's; WDEGP `n_order=0` with several submodels returns a standard deviation;
DDEGP cannot predict with `n_order=0`; DEGP `n_order=0` with `derivative_locations=None` crashes in
training; auto-compile should use the env's `cmake` and clean up after a failure; Matern
`smoothness_parameter` must be an integer; `rays_list` vs `rays_array` naming; reorganize `tests/`
and the top-level `active_learning/` scripts; untrack `docs/source/coverage/` and stale
`jupyter_execute/` files; three sparse getting-started pages in no toctree; ~300 docs warnings.

## Parked

- **Forsythe's conjecture resolved** (ticker, 12-06; Colbrook-Stepaniants-Townsend): restarted
  Krylov behaviour, relevant if prediction moves to an iterative solver (item 5's fallback).
- **Backward elimination** for `select_greedy` (drop components already in the training set).
- **Active subspace** (12-06): DDEGP + all of W-perp, Sammie's GDDEGP version, input rotation.
- **Sequential active-learning directions** (12-07): one-shot max-variance directions cluster; the
  IMSE direction (#47) may fix it (untested).
- **Faa di Bruno through singleton/pair partitions** (own study); **accuracy follows the observation
  count**; **higher-order structured gradients**; **input rotation by the gradient covariance**;
  **pyoti's virtual-memory reservation**; **streaming SDEGP**; **GPU support**.
