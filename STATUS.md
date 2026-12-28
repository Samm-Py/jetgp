# JetGP status

Rewritten 2026-12-22 (evening: the two-stage search is an option since #141; the default is unchanged). Condensed on
12-19 from 1184 lines (the long form is `git show 78596be:STATUS.md`); every session summary and decision is in the design records named
below. Rewrite this file in place: session history goes to the design records, not here. The
to-do list lives here and in the study READMEs, not in GitHub issues (12-11).

## Where we are

- **On main**: active learning, `jetgp.active_learning` (#63-#76; record
  `/root/Research/jetgp_active_learning/README.md`); the relative nugget, K + 1e-12 diag(K) in
  the likelihood, gradient and predict of all five models (`jetgp/nugget.py`, `EPS = 1e-12`
  since #101, 12-16; `EPS = 0` restores the old numbers); the failure flag `optimizer._failed`
  on every optimizer (#107, 12-17). Record: `/root/Research/jetgp_noise_floor/README.md`.
  **L-BFGS is the only optimizer**: 10 Latin hypercube starts, seed 42, the noise started at -3.5
  (`hyperparameter_optimizers.START_NOISE`), the ends compared by their own value (#132, #133, #135, 12-21). PSO, JADE,
  Adam, Rprop, Powell and COBYLA are gone (#137, tag `archive/optimizers`), and so are the sparse models (#136, tag
  `archive/sparse-models`); a callable is still accepted.
- **Docs**: published 12-21 through #138 (gh-pages `fa193a7`): every example trains with the default, and the optimizer
  reference page is new (what the default does, how often it misses, noisy data, how to check a fit).
- **The optimizer study has reached its finish line** (record `/root/Research/jetgp_optimizer/README.md`). Held out (12-21),
  the default missed the best NLL (0.05) in 8 of 1,630 searches, 3 starts in 56, the old PSO default in 517 (SineExp and
  five unresolved designs apart). Where the likelihood is flat in the noise, the fitted noise stays near -3.5, harmless to
  predictions. Its price on a big model: Morris 20-D, 100 points with gradients, trains in 194 s (DEGP; SDEGP 22 to 49 s).
- GDDEGP takes `rays_list=None` as `[]` (#140, 12-21), which also repairs `Posterior.add` of values to a values-only GDDEGP.

## Next

In this order: what fits before Sammie's break (from about 12-22, evening), the rest in January.
1. **The two-stage search is an option since #141 (merged 12-22)**: `rough_iterations=20` (Sammie's idea: rough
   runs on a sparse twin, stop once 6 agree, one full descent per valley). **Not the default**: on big models (600 to 720 rows, 10 starts)
   it took 0.41 of the training time with the same test errors and no miss at 0.05, but it failed the marks written before the run (18 of 54 lost at 0.01;
   with 3 starts, 4 of 54 at 0.05). Record: the optimizer README, from "How many starts must agree" to "The test on big models: results". **To do: publish the docs** (the optimizer page describes the option; the site does not yet).
   **January**: why its finish stops 0.01 to 0.03 high; whether fewer than 6 starts should use it at all; then new problems, new marks, and the default for big
   models. Small models keep today's search (0.5 s a training; the rule without a twin failed held out). A paused held-out run (SDEGP twin, small models, 2,634
   of 3,480 searches, unread) can be resumed with `more_juice/rule/run_rule2.sh`.
2. **The Benchmarks page redone with the final optimizer** (Sammie, 12-21; after 1). Its JetGP runs used JADE at 10 x 10.
   GPyTorch and GEKPLS ran on this laptop (12-06) and need no rerun if December's CPU timings still hold.

## Open (in this order)

1. **Nugget follow-ups** (record: the noise-floor README, "The failure flag, part (a)" and
   "Dropping SDEGP's 1e8 threshold").
   - **One failure rule for all five optimizers, in one shared module** (agreed 12-17): a call
     fails when a factorization is rejected or its NLL is not finite; it sets `_failed` and
     returns the penalty with a zero gradient; a sum over submodels fails when any term does.
     Three small PRs, each based on main: (1) SDEGP drops its `|NLL_i| > 1e8` threshold:
     held because PSO leaned on it, **free to go now that PSO is gone** (held-out check 12-17: NLL higher without it in
     17 of 21 designs), after a rerun with the new default of
     `failure_flag/run_heldout_guard.sh` (six minutes). (2) WDEGP: a rejected submodel fails
     the whole call, the same in both methods. (3) The shared module, checked bitwise, with
     the narrowed exceptions (`LinAlgError`) and the finite check on every path. (2) and (3)
     do not depend on (1). Then the penalty's value, with its own evidence (1e6 is below real
     values in 5,794 of 98,968 calls in 60 SDEGP trainings).
   - A small tests PR: Matern in every kernel row of the nugget tests (now one kind per model).
   - Afterwards: remove the prototype branch `fix/relative-nugget` and its worktree
     `/root/jetgp-nugget`.
2. **Kanran follow-up**: #74, #76 (`if best is None: break`), the nugget, and her script, which names PSO: on a new JetGP it
   stops with an error that says what to call instead. Send it moved to the default.
3. (Docs: published 12-21. The number stays free so that other records' references hold.)
4. **DEGP prediction without the n x n differences** (`/root/Research/jetgp_sdegp_predict_scaling/`).
5. **A better optimizer, the deeper look** (record: the study README; none of it scheduled). C's hand-off and top 5, the
   second finish, the adaptive refinement start, A's informed starts with noise -3.5 (they help on RQ), why A failed on
   values-only fits at small and trails on SineExp. Then, in Sammie's order after the "more juice" chat, the
   active-learning optimizers: the loop's hyperparameters. (The search for the next point is settled for 3 and 4 inputs, 12-22: at least 99% of the
   best score in 166 of 168 searches on saved loops, `/root/Research/jetgp_active_learning/point_search/`; more inputs untested.)
6. **Front-facing docs**: SDEGP API page, README items (pinned).
7. **Observation Noise page** (all models), `sigma_data` units-invariance test (#16); the
   conditioning section of PR 6 belongs with it. The page should say that training fits a noise of at most 1e-3 and what
   `sigma_data` does beyond it (12-21: at 1% noise a DEGP's error was 3 to 4% without it, 0.5% with it). **Should training
   warn when a value ends on a bound?** (Sammie, 12-21.) 58% of the held-out trainings end on some bound, so not for all;
   two candidates, the noise at its top (12%) and the shortest length scale (2%). First test: on the 30 datasets that
   ended at the noise's top, does raising it improve the fit?
8. **Kernel bounds study** (Sammie, 12-15: needed for a while; evidence: noise-floor README,
   "The bounds", and the item's long form in its last section). The longest length scale is the bound hit most (41% of the held-out trainings). SineExp's periods reach 1e5 where the normalized data spans about 3.5: tie
   the bound to the data's range and test on a periodic function; SineExp's best optimum
   needs a search of its own (12-20: in the dev race no arm reliably finds its reference basin,
   which catches 0 to 2 of 64 random starts, and one reference was beaten by 64 nats; good fits
   at full: the swarms 30 of 30, the start-rule arm 28, PSO 26, A 19; SineExp is read apart). RQ after its alpha bound. With `normalize=False` the bounds
   ignore the data's scale or mix log bases (read in the code, not tested). Parked here from
   the optimizer study (12-18): maps of the profiled NLL for RQ's alpha and SineExp's periods,
   periods estimated from the data, and a penalty in place of a box (Sammie liked it; it needs
   held-out test error, and near an optimum the test error moves by tens of percent both ways).

## Waiting on someone

- **Kanran**: does she reuse or warm-start hyperparameters after rebuilding with
  `normalize=True`? If yes, that is the likely cause of her poor hyperparameter updates (`add` /
  `normalization=` fix it); if no, the other suspects remain (#49, #50, #52, #53). The note and
  script went 12-08; nothing new is owed. In our reply: her loop needs `if best is None: break`
  since #76. Not examined: the held-out loop with her actions on Hartmann 3-d ends at relative
  RMSE 0.10-0.37 after 40 rounds, with or without the nugget.

## Pinned

- README (`docs/readme-sdegp`, local): merging WDEGP and SDEGP under one "For Large Training Sets"
  heading; the SDEGP page's Example 1 wording. Open until Sammie comes back to them.

## Smaller items

Noticed in passing; the numbers behind each are in `git show 78596be:STATUS.md`.

- **Conditioning**: the `sigma_f` bound (-1, 5) lets the prior variance reach 1e10 x the data's
  (capping it costs accuracy); SDEGP 'gddegp' with `normalize=False` fails its own Cholesky at
  noise 1e-16; the fast adapters' `_train_factor` has no fallback when K does not factorize (not
  produced with the nugget up to 4020 rows); DDEGP `normalize=False` training can end on the
  failure penalty; the scope probe did not cover SDEGP's submodel matrices or DDEGP (WDEGP has
  its row). SDEGP's 1e8 threshold: Open item 1.
- **Crashes and bugs**: GDDEGP with `n_order=0`, `der_indices=[]` leaves `derivative_locations` None;
  DDEGP cannot predict with `n_order=0`; DEGP `n_order=0` with `derivative_locations=None`
  crashes in training; DEGP does not check derivative data lengths against
  `derivative_locations`; WDEGP `n_order=0` with several submodels returns a standard deviation;
  WDEGP `mode='full'` ignores `sigma_data`; isotropic RQ reads alpha with `np.exp`, anisotropic
  with `10**`.
- **Speed**: WDEGP prediction slow; SDEGP prediction ~2x DEGP's; lower-order OTI modules for
  value-only predictions; SDEGP sizes its own OTI space by 2 x entries; scoring time grows as
  ray types accumulate in long GDDEGP loops (cause unverified); the gradient's numba loop
  (`chol_utils._fill_sym_minus_outer`) starts 16 threads whatever the BLAS limit says.
- **API**: `rays_list` vs `rays_array` naming; the starting points need upper > lower bound, so a
  hyperparameter cannot be fixed through its bounds (a 0.01-wide bound works); `utils.nrmse`
  does not flatten its arguments, so (n, 1) against (n,) silently gives every pair's
  difference.
- **Housekeeping**: auto-compile should use the env's `cmake` and clean up after a failure;
  `utils.py` docstring underlines one dash short; reorganize `tests/`; untrack
  `docs/source/coverage/` and stale `jupyter_execute/` files; 102 docs warnings in a full build (broken cross-references on the two
  getting-started pages, bare `np.ix_` in `*_utils.py` docstrings, five equation labels shared by
  `gemogp.rst` and `derivative_enhanced_gaussian_processes.rst`); the bib file: the Krige entry
  (which work to cite is Sammie's call) and two uncited entries that cannot be rendered; 74
  merged local branches to delete, and two whose PRs merged (#17, #63) with one stray commit
  each (look before deleting); the old-checkout backup bundle
  (`/root/Research/old_jetgp_checkout_backup/`, 400 MB) can go once its WDEGP stash is checked;
  `cmod_writer` still writes `build_K_inv_proj`, which only the sparse models used; `determine_weights` is three identical copies (one shared function); the `SI` kernel has code
  paths but no test and no docs page (test and document it, or remove it); the example page
  `4d_WDEGP_sparse_ders` is not reproducible run to run; the "144x" of SineExp's seed spread:
  trace it or drop it (on DEGP, `compare_bounds.log`: up to 20x on main, 36x with the switch).

## Parked

- **Universal kriging** (Sammie's long-standing wish, 12-11): a mean h(x)^T beta, whose rows
  are L_i h (OTI gives the derivative rows for free). Either GLS/REML (a new likelihood,
  gradient and predict per model) or a prior beta ~ N(0, B), a kernel term that reaches every
  model and the active-learning code at once. Open: shared vs per-submodel beta, `normalize=True`.
  Cheap first checks: does a quadratic basis remove Branin's sigma_f inflation (camel_mixed a
  second case), and Branin's two basins at order 2 (optimizer README, "Why Branin splits at
  order 2")?
- **What is a derivative worth?** (Sammie, 12-22: prove it, verify the proof in Lean, add a docs page; parked so that it does
  not spiral.) His bet: a point with its gradient is worth d + 1 plain points, so gradients pay when they cost less than finite
  differences. Sketch, test script (not run), prior work and plan: `/root/Research/jetgp_derivative_worth/README.md`.
- **HYPAD spread vs density** (the removed page's question, with a fair budget), as a study.
- **Ray placement decoupled from derivative entries** (GDDEGP API; #55 refuses such input for now).
- **Forsythe's conjecture resolved** (relevant if prediction moves to an iterative solver).
- **Backward elimination** for `select_greedy`; **active subspace** (DDEGP + W-perp, input
  rotation); **Faa di Bruno through singleton/pair partitions**; **accuracy follows the
  observation count**; **higher-order structured gradients**; **pyoti's virtual-memory
  reservation**; **streaming SDEGP**; **GPU support**; **DDEGP and WDEGP `Posterior`
  adapters**; **cost-ratio sweep** for the cost-regime page.
- **Does WDEGP's noise make sense?** (Sammie, 12-15; not now.) Every submodel holds all n values
  with its own sigma_n^2, so the summed NLL counts each value once per submodel; the weights use
  a noise-free K (plus the nugget); mode='full' reuses that sigma_n.
- **Training likelihoods for WDEGP and SDEGP** (Sammie, 12-16: a future research direction;
  record: `/root/Research/jetgp_composite_likelihood/README.md`).
- **How much accuracy does double precision leave behind?** (Sammie's question, 12-16; record:
  noise-floor README, the section of that name.) First check: the toy's comparison on a docs
  example (Branin, 20 points with gradients, 60 rows).
- **Structure in the derivative-enhanced covariance matrix** (Sammie, 12-17: "there is no way
  this is the best that can be done"). After the JetGP work, in a new folder under
  `/root/Research`; read the papers first (four for Sammie to grab; TERA and LITE in hand).
  The thread so far, its papers and checks:
  `/root/Research/jetgp_optimizer/papers/structure_thread_2026-12-17/README.md`.
- **A fitted noise per row type** (Sammie's idea; out of the optimizer study since 12-17;
  record: optimizer README, "A fitted noise per row type"). Belongs with Open item 7.
- **Several likelihood optima instead of one** (Wren, 12-17; optimizer README, "Ideas kept for
  later"): weight their predictions, and use their disagreement to choose where to sample.
- **Reading the l^2 invariant-subspace paper** (free time, not project work): notes in the
  corner's `open_threads.md`.
