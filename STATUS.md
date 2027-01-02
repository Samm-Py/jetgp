# JetGP status

Rewritten 2027-01-01 (three changes to the new core are built and wait for their sealed tests). Condensed on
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
- **Docs**: published 12-30 from `e37d7c2` (gh-pages `925dd9b`), with **the new front page**, a short README, and three new pages: Installation, Noisy Data, The Paper's
  Examples (#156). Every example trains with the default. Record, with every agreed text: `/root/Research/jetgp_landing_page/README.md`.
- **The optimizer study has reached its finish line** (record `/root/Research/jetgp_optimizer/README.md`). Held out (12-21),
  the default missed the best NLL (0.05) in 8 of 1,630 searches, 3 starts in 56, the old PSO default in 517 (SineExp and
  five unresolved designs apart). Where the likelihood is flat in the noise, the fitted noise stays near -3.5, harmless to
  predictions. Its price on a big model: Morris 20-D, 100 points with gradients, trains in 194 s (DEGP; SDEGP 22 to 49 s).
- **The two-stage search is an option for good, not the default** (`rough_iterations=20`, #141; Sammie and Wren, 12-28): on big models
  (600 to 720 rows, 10 starts) 0.41 of the training time with the same test errors and no miss at 0.05, but less exact (18 of 54 lost at
  0.01; with 3 starts, 4 of 54 at 0.05). Small models, WDEGP and SDEGP should keep the default search. Record: the optimizer README,
  from "How many starts must agree" to "Next session".
- **The bug pass of 12-28** (#144, #146; scripts in `/root/Research/jetgp_bug_pass/`): five quiet wrong numbers and the values-only crashes.
  WDEGP now returns variances where it returned standard deviations, uses `sigma_data` in `mode='full'`, and refuses one value with two
  noises; every model checks derivative data against `derivative_locations`. Isotropic RQ's natural-log alpha stays: documented, and
  saved hyperparameters depend on it.
- **The logo** (#145, #147) is a DEGP posterior mean through five points with slopes; `docs/draw_logo.py` draws every version.
- GDDEGP predicts one derivative when several ray arrays are given (#155, 12-30), and takes `rays_list=None` as `[]` (#140, 12-21), which also repairs `Posterior.add` of values to a values-only GDDEGP.

## Next

1. **The new core, `jetgp.core`** (Sammie's idea; on Sparrow instead of otilib). **The plan, the 36 decisions, what was measured and where to continue: `/root/Research/jetgp_sparrow_backend/PLAN.md`.**
   `from jetgp.core import GP, Data, gradient, hessian, main_terms`: one GP on values and derivatives along any directions (SE, Matern, orders up to 6), CPU and GPU from one source, everything in the units of the data;
   `fit`, `predict`, `add`; active learning accepts it (`Posterior(model)`). Against today's models: the same trainings 1.4 to 9 times faster, predictions with variances 20 to 50 times, memory 7 to 20 times smaller. On this laptop's GPU a training step is slower than on the CPU.
   Since 12-31 on main: it finds noise nobody told it about, and `noise=0` says that data are exact (#180); scoring many candidates 4 to 30 times faster (#178); thread numbers that fit clusters (#177, #183); training in groups no longer fills the card (#179).
   Since the evening of 12-31: active learning on a `GP` without otilib (#184); no warning with SciPy 1.18 (#185); the thread limit never raises a user's number (#186); `predict(covariance=True)` (#187); a MemoryError that says how much was asked for (#188);
   `jetgp.core` leaves a quarter of the CPUs, at most 4, to other programs (#189); `tests/` starts 11 s sooner (#190). Not tried on a real cluster or on macOS.
   Since 01-01: a trained model in one file, `model.save` and `GP.load` (#197). Open: #200, training no longer fails with 50 inputs or more.
   **On local branches, in this order:** (a) exact zeros, `feat/exact-zeros`: an input along which every slope is exactly 0 is left out, unless the values ask for it; its sealed test is running. (b) `kernel="spectral mixture"`, `feat/spectral-mixture`, for functions that repeat (Sammie's idea): built and reviewed;
   after the merges, marks and a sealed test. (c) The limit on the length scale, item 2. (d) Directions that matter, found from the gradients (Sammie's question; `active_directions/README.md` beside PLAN.md).
   **Built, and failed on held-out functions; a second look on another day (agreed 12-31):** one fitted noise per order of derivative (`feat/core-noise-per-kind`, 2 of 7 marks missed) and a search for the noise that starts at 10% of the spread (`perf/noise-start`, 4 missed), both on local branches.
   Until then: `noise=0` for exact data, `noise=` for known noise.
   **The docs are being rewritten around `GP`** (docs_wren, with Sammie): Installation, Your Data, Predictions, the page for users of the old models, One Slope per Run, Good to Know and the API page are on main; the front page and "Where Should I Run Next?" are in review. None is online yet. Benchmarks are rerun once (a) to (c) are settled.
   **The way from here (Decisions 20 to 23): no wrappers; the five old models are deleted later in one go**, tagged **v1.0.0** (the paper names v0.0.1; the new core is version 2), which the front page points to. The periodic kernel goes with them; the spectral mixture takes its place. SDEGP lives on in `fit` (`rough_iterations=20` first, `points_per_group` for problems too big for all the data); RQ goes.
   What is left before that day: `docs/OLD_MODELS_CHECKLIST.md` beside PLAN.md (the decisions are made). After it: the shopping list (items 2 and 3), then streaming data and a team of experts (one GP per part of the domain) as one topic.
   **Before working on an item below that concerns the old code (Open 1 and 4, most of Speed, WDEGP, SDEGP), ask whether it is worth it: that code is going away.**
2. **The cap on the length scale, a small study of its own**, (Sammie; it opens Open item 8). **Its sealed test on 01-01 missed one mark of seven** (with idle inputs clearly better 2.5 times as often as clearly worse, 3 was asked; the shopping-list loop got 0.37 of the error): `length_scale_limit/MARKS.md` beside PLAN.md. Again on top of the exact zeros, with new functions. `kernel_funcs.py`, bounds (-2, 1) for every model and kernel (normalized data, anisotropic), keeps a GP from switching off an input that does nothing.
   With the bound at -4 and the same data, the error with 6 idle inputs fell to 0.57 (values only) and 0.61 (gradients, 4 points per input) of today's; with none it did not change. Exploratory: SE, DEGP, no noise, functions made for the question. First the marks, with Sammie; what to cover:
   `/root/Research/jetgp_derivative_worth/climbing_loop/NOTES.md`, last section.
3. **The shopping-list loop in JetGP** (Sammie's idea, 12-29): which points to run and which derivatives to buy in each batch, at known prices. **Its held-out test passed on 12-30** (see "What is a derivative worth?"). After the Sparrow core and the cap study (Sammie, 12-30): `select_greedy` plus prices and a budget.
4. **The Benchmarks page redone** with the final optimizer, once JetGP runs on Sparrow (Sammie, 12-30: one redo, not two). Its JetGP runs used JADE at 10 x 10. Recheck the front page's
   "lowest error in all nine cases" then (closest: OTL, 30 points, 1.15 times).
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
3. (Docs: done. The number stays free so that other records' references hold.)
4. **DEGP prediction without the n x n differences** (`/root/Research/jetgp_sdegp_predict_scaling/`).
5. **A better optimizer, the deeper look** (record: the study README; none of it scheduled). Why the two-stage search's finish
   stops 0.01 to 0.03 above the best; C's hand-off and top 5, the
   second finish, the adaptive refinement start, A's informed starts with noise -3.5 (they help on RQ), why A failed on
   values-only fits at small and trails on SineExp. Then, in Sammie's order after the "more juice" chat, the
   active-learning optimizers: the loop's hyperparameters. (The search for the next point is settled for 3 and 4 inputs, 12-22: at least 99% of the
   best score in 166 of 168 searches on saved loops, `/root/Research/jetgp_active_learning/point_search/`; more inputs untested.)
6. **Front-facing docs**: an API page for SDEGP; the Module Overview leaves SDEGP out and links to a page that does not exist (`initialization`).
7. **Observation Noise page** (all models), `sigma_data` units-invariance test (#16); the
   conditioning section of PR 6 belongs with it. The page should say that training fits a noise of at most 1e-3 and what
   `sigma_data` does beyond it (12-21: at 1% noise a DEGP's error was 3 to 4% without it, 0.5% with it). **Should training
   warn when a value ends on a bound?** (Sammie, 12-21.) 58% of the held-out trainings end on some bound, so not for all;
   two candidates, the noise at its top (12%) and the shortest length scale (2%). First test: on the 30 datasets that
   ended at the noise's top, does raising it improve the fit?
8. **Kernel bounds study** (Sammie, 12-15: needed for a while; evidence: noise-floor README,
   "The bounds", and the item's long form in its last section). The longest length scale is the bound hit most (41% of the held-out trainings): first, as Next item 2. SineExp's periods reach 1e5 where the normalized data spans about 3.5: tie
   the bound to the data's range and test on a periodic function; SineExp's best optimum
   needs a search of its own (12-20: in the dev race no arm reliably finds its reference basin,
   which catches 0 to 2 of 64 random starts, and one reference was beaten by 64 nats; good fits
   at full: the swarms 30 of 30, the start-rule arm 28, PSO 26, A 19; SineExp is read apart). RQ after its alpha bound. With `normalize=False` the bounds
   ignore the data's scale or mix log bases (read in the code, not tested). Parked here from
   the optimizer study (12-18): maps of the profiled NLL for RQ's alpha and SineExp's periods,
   periods estimated from the data, and a penalty in place of a box (Sammie liked it; it needs
   held-out test error, and near an optimum the test error moves by tens of percent both ways).

## What is a derivative worth? (Sammie's question, 12-22; answered 12-29)

- **The rule** (tested on functions that played no part in choosing it): a slope is worth about 0.8 of a run, a gradient about 0.6 runs for each input that matters, on top of the value.
- **The proofs**, in Lean: never more than one run each, counted together; almost one each for designs planned in advance; a loop that skips what it practically knows wastes nothing when a layer is complete (the last two in the limit of long length scales, squared-exponential kernel).
  On main in `proofs/derivative_worth/`: a first version (#150), replaced on 12-29 by a shorter, more general one (#152). `Posterior.derivative_worth` was added and removed again (#149, #151).
- **The docs page**, "Is a Derivative Worth Its Cost?" (#153), is online.
- **The shopping-list loop** (12-30; `climbing_loop/PLAN.md` and `NOTES.md`): marks agreed first, 12 new functions, 2 to 5 inputs, orders 1 and 2, equal total cost. Its error is 0.95, 0.76, 0.89 and 1.05 times that of the better simple habit
  (only values, or every derivative, picked with hindsight) when a derivative costs 1/85, 0.1, 0.5 and 1 run, and 0.84 times that of the 0.6 rule. The advantage grows with more idle inputs (Sammie's bet: 0.94 with 2, 0.82 with 6). Not tested: noise, other kernels.
  When the idle directions are not coordinates it needs directional slopes; the gradients find those directions (quick check, 12-30).
- Record: `/root/Research/jetgp_derivative_worth/README.md`. Its open ideas: leave the slopes of inputs that do not matter out of the training (6 idle inputs cost a gradient about one run of its worth; Sammie: improve the learning there); does "function values are enough" (Krieg and Ullrich) still hold with gradients at random points; does the ceiling hold for any algorithm, MCMC for example.

## Waiting on someone

- **We owe Harry an answer** (his email of 12-30; Sammie wrote that he would think it through): how accurate are finite element sensitivities compared with the solution, and is the residual method
  the same? First look and a toy test: `/root/Research/sensitivity_convergence/README.md`. Sammie wants to understand the question first: start from a picture.
- **Kanran**: does she reuse or warm-start hyperparameters after rebuilding with
  `normalize=True`? If yes, that is the likely cause of her poor hyperparameter updates (`add` /
  `normalization=` fix it); if no, the other suspects remain (#49, #50, #52, #53). The note and
  script went 12-08; nothing new is owed. In our reply: her loop needs `if best is None: break`
  since #76. Not examined: the held-out loop with her actions on Hartmann 3-d ends at relative
  RMSE 0.10-0.37 after 40 rounds, with or without the nugget.

## Pinned

- The SDEGP page's Example 1 wording (`docs/readme-sdegp`, local). Open until Sammie comes back to it. (That branch's other item, one heading for WDEGP and SDEGP, is settled on the front page.)

## Smaller items

Noticed in passing; the numbers behind each are in `git show 78596be:STATUS.md`.

- **Conditioning**: the `sigma_f` bound (-1, 5) lets the prior variance reach 1e10 x the data's
  (capping it costs accuracy); SDEGP 'gddegp' with `normalize=False` fails its own Cholesky at
  noise 1e-16; the fast adapters' `_train_factor` has no fallback when K does not factorize (not
  produced with the nugget up to 4020 rows); DDEGP `normalize=False` training can end on the
  failure penalty; the scope probe did not cover SDEGP's submodel matrices or DDEGP (WDEGP has
  its row). SDEGP's 1e8 threshold: Open item 1.
- **Checks**: two WDEGP submodels that give one point different function *values* are refused only by `mode='full'`, not when the
  model is built (their noises are, since #144).
- **WDEGP's role** (12-30; record: the landing page README): predicting with the full model beat its blended default in 35 of 38 designs, and SDEGP beat that in 29 of 38. Making full
  the default, or finding WDEGP a job of its own (Sammie: use the best submodel at each point, smoothed), is for a rainy day. First look into the full prediction's error bars, too narrow on some functions.
- **Speed**: WDEGP prediction slow; SDEGP prediction ~2x DEGP's; lower-order OTI modules for
  value-only predictions; SDEGP sizes its own OTI space by 2 x entries; scoring time grows as
  ray types accumulate in long GDDEGP loops (cause unverified); the gradient's numba loop
  (`chol_utils._fill_sym_minus_outer`) starts 16 threads whatever the BLAS limit says.
- **API**: `rays_list` vs `rays_array` naming; the starting points need upper > lower bound, so a
  hyperparameter cannot be fixed through its bounds (a 0.01-wide bound works).
- **Housekeeping**: auto-compile should use the env's `cmake` and clean up after a failure;
  `utils.py` docstring underlines one dash short; reorganize `tests/`; untrack
  `docs/source/coverage/` and stale `jupyter_execute/` files; 102 docs warnings in a full build (broken cross-references on the two
  getting-started pages, bare `np.ix_` in `*_utils.py` docstrings, five equation labels shared by
  `gemogp.rst` and `derivative_enhanced_gaussian_processes.rst`); the bib file: the Krige entry
  (which work to cite is Sammie's call) and two uncited entries that cannot be rendered; 116
  merged local branches to delete, and two whose PRs merged (#17, #63) with one stray commit
  each (look before deleting); the old-checkout backup bundle
  (`/root/Research/old_jetgp_checkout_backup/`, 400 MB) can go once its WDEGP stash is checked;
  `cmod_writer` still writes `build_K_inv_proj`, which only the sparse models used; `determine_weights` is three identical copies (one shared function); the `SI` kernel has code
  paths but no test and no docs page (test and document it, or remove it); the example page
  `4d_WDEGP_sparse_ders` is not reproducible run to run; the "144x" of SineExp's seed spread:
  trace it or drop it (on DEGP, `compare_bounds.log`: up to 20x on main, 36x with the switch).

## Parked

- **JetGP on pip** (Sammie wants it eventually): waits for otilib to go. A question to settle meanwhile: otilib is GPL 3, JetGP is MIT, and `otilib_mods/` holds patched otilib files. Mauricio
  Aristizabal, a co-author of the paper, may be the person to ask.
- **Universal kriging** (Sammie's long-standing wish, 12-11): a mean h(x)^T beta, whose rows
  are L_i h (OTI gives the derivative rows for free). Either GLS/REML (a new likelihood,
  gradient and predict per model) or a prior beta ~ N(0, B), a kernel term that reaches every
  model and the active-learning code at once. Open: shared vs per-submodel beta, `normalize=True`.
  Cheap first checks: does a quadratic basis remove Branin's sigma_f inflation (camel_mixed a
  second case), and Branin's two basins at order 2 (optimizer README, "Why Branin splits at
  order 2")?
- **Starting points from past fits** (Sammie, 12-28): a distribution of the best hyperparameters saved in the optimizer study, quantized as
  Honeycomb places its anchors, shipped as a small table. The aim: 3 starts that do the work of 10. Its bigger relative, a network that
  proposes the starts, must beat that table. Also his: do k-means starts beat a Latin hypercube? Record: the optimizer README, "Next session".
- **HYPAD spread vs density** (the removed page's question, with a fair budget), as a study.
- **Ray placement decoupled from derivative entries** (GDDEGP API; #55 refuses such input for now).
- **Forsythe's conjecture resolved** (relevant if prediction moves to an iterative solver).
- **Backward elimination** for `select_greedy`; **active subspace** (DDEGP + W-perp, input
  rotation); **accuracy follows the
  observation count**; **higher-order structured gradients**; **streaming SDEGP**; **DDEGP and WDEGP `Posterior`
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
  record: optimizer README, "A fitted noise per row type"). Built for `GP` on 12-31 as one noise per order of derivative: Next item 1.
- **Several likelihood optima instead of one** (Wren, 12-17; optimizer README, "Ideas kept for
  later"): weight their predictions, and use their disagreement to choose where to sample.
- **Reading the l^2 invariant-subspace paper** (free time, not project work): notes in the
  corner's `open_threads.md`.
