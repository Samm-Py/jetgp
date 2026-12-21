# JetGP status

Rewritten 2026-12-20. Condensed on 12-19 from 1184 lines (the long form is
`git show 78596be:STATUS.md`); every session summary and decision is in the design records named
below. Rewrite this file in place: session history goes to the design records, not here. The
to-do list lives here and in the study READMEs, not in GitHub issues (12-11).

## Where we are

- **On main**: active learning, `jetgp.active_learning` (#63-#76; record
  `/root/Research/jetgp_active_learning/README.md`); the relative nugget, K + 1e-12 diag(K) in
  the likelihood, gradient and predict of all five models (`jetgp/nugget.py`, `EPS = 1e-12`
  since #101, 12-16; `EPS = 0` restores the old numbers); the failure flag `optimizer._failed`
  on every optimizer (#107, 12-17). Record: `/root/Research/jetgp_noise_floor/README.md`.
- **Docs**: published 12-17 through #105 (gh-pages `9a1cb99`); nothing pending.
- **Active work**: the optimizer study (Open item 5). Through 12-19: the race's test design
  complete, both reference sets frozen, the harness built and checked, the gradient prices
  measured, the baselines (today's L-BFGS and PSO) run uncapped on the dev designs, candidates A
  and B built and checked (A: 0 of 66 checks failed; B: 0 of 44, and with its repairs off it
  equals today's PSO bit for bit), and C made a **bake-off of ideas** (Sammie's call). 12-20:
  C's motion rule settled and C built. Wren's Polyak swarm left layer 1 (measured: Polyak's step
  length overshoots on the NLL, and a plain step of the cap's length matches or beats it in every
  cell), so layer 1 is Salajegheh and Salajegheh's velocity-scaled gradient alone, its five open
  points decided (the CEC settings with fill-ins, raw coordinates, B's clip, early stop and
  refinement, B's 75% share with the inertia tied to the budget spent, failed calls as B). From
  Sammie's question, **seeded twins of B and C** (their first particles at A's informed starts)
  join: eight arms. Built and checked the same day: the toy stage (0 of 6 settings fail), C and
  the twins (0 of 79 checks fail; B unchanged, 25 of 25 records), the race runner and the harness
  smoke (all nine arm forms, 26 of 26 cases), and C's layer-1 pass with recording (1,560
  searches, `race/record_c/`). 12-20 evening, **C's room**: every leader position labelled by a
  descent (15,522 labels; about 4% unstable to a 5e-8 move, on record); one basin = descents
  ending within 0.05 nats; the gate's hits clause now counts only the misses an add-on could fix;
  a fifth add-on joined (a second finish from a remembered basin). Rooms against the gate: built
  are the same-basin merge, gradients for the top k, the basin-stability hand-off and the second
  finish; not built the swarm Hessian (0.1%), a leader hold (2.2%: Sammie's question answered,
  C keeps its momentum) and dropping the refinement (9.1%, just under 10%). Found: at full every
  C miss is in the wrong basin, and in 37 of 330 hard-part searches the swarm held the reference
  basin and left it; C's leader is in its end basin at generation 0 in 414 of 450 seen searches
  (record: the study README, "C's misses by kind" and "C's rooms against the gate").
- **Found 12-19 (for the library)**: today's PSO, the default optimizer of all five models,
  ends within 0.05 of the best NLL in 62% (seen) and 56% (hard) of the dev searches at its own
  settings (20 x 100), against 97% and 96% for 10-start L-BFGS. Main cause: it keeps a
  refinement only if L-BFGS-B reports success, and 2,714 of its 2,922 rejected refinements end
  in the line search's abnormal stop. The race decides what replaces it; record: the study
  README, "Today's PSO uncapped on the dev designs".

## Next

The optimizer study, "Next session" in `/root/Research/jetgp_optimizer/README.md`: the design
points of C's four surviving add-ons, one at a time (the same-basin merge, gradients for the top k
with its k, the basin-stability hand-off with a runtime rule that needs no descents, the second
finish: which past leader, what "well away" means, the budget split), then their builds and
checks; each is kept by the race's rule within C. Then the race's smoke and the dev race.

## Open (in this order)

1. **Nugget follow-ups** (record: the noise-floor README, "The failure flag, part (a)" and
   "Dropping SDEGP's 1e8 threshold").
   - **One failure rule for all five optimizers, in one shared module** (agreed 12-17): a call
     fails when a factorization is rejected or its NLL is not finite; it sets `_failed` and
     returns the penalty with a zero gradient; a sum over submodels fails when any term does.
     Three small PRs, each based on main: (1) SDEGP drops its `|NLL_i| > 1e8` threshold:
     **held**, because PSO leans on it (held-out check 12-17: NLL higher without it in 17 of
     21 designs); it goes when the optimizer no longer does, after a rerun of
     `failure_flag/run_heldout_guard.sh` (six minutes). (2) WDEGP: a rejected submodel fails
     the whole call, the same in both methods. (3) The shared module, checked bitwise, with
     the narrowed exceptions (`LinAlgError`) and the finite check on every path. (2) and (3)
     do not depend on (1). Then the penalty's value, with its own evidence (1e6 is below real
     values in 5,794 of 98,968 calls in 60 SDEGP trainings).
   - A small tests PR: Matern in every kernel row of the nugget tests (now one kind per model).
   - Afterwards: remove the prototype branch `fix/relative-nugget` and its worktree
     `/root/jetgp-nugget`.
2. **Kanran follow-up**, after the switch: #74, #76 (`if best is None: break`) and the nugget.
3. **Docs**: publish again after the next docs change.
4. **DEGP prediction without the n x n differences** (`/root/Research/jetgp_sdegp_predict_scaling/`).
5. **A better optimizer** (record: `/root/Research/jetgp_optimizer/README.md`; its "Decided"
   and dated sections hold the history). Stage 1 and the engine axis are closed. The race: its
   test design complete, the harness built and checked (`race/`), prices measured
   (`race/prices.json`, p_grad 2.17 to 5.28); the baselines race uncapped as shipped with their
   cost reported (today's L-BFGS is over the caps in 41% to 56% of searches), the candidates under
   the caps. Eight arms: today's L-BFGS (seeded from the race seed, the shipped seed-42 bar beside
   it), a start-rule arm, today's PSO, candidate A (informed starts, a two-stage search with its
   stopping rule, the inner solve at the lowest stop, an Rprop finish tried on the hard part), B
   (today's PSO repaired: a 75% share for the swarm, a refinement's lowest point kept, the study's
   descent as the final search), C (a bake-off of ideas: layer 1 Salajegheh's form, built; layer
   2: the merge, gradients for the top k, the basin-stability hand-off and a second finish from a
   remembered basin cleared the room, the swarm Hessian, a leader hold and dropping the refinement
   did not; test bed the 78 dev designs with 10 seeds; the race's rule within C), and the seeded twins of B and C. A, B, C and the twins are
   built and checked; the runner (`race/run_arms.py`) has passed its smoke. Ideas 3 to 5 and the
   second finish go to B and A in the deeper look at the winner (follow-up). Next: the add-ons'
   design points (above).
   Still open in A's settings: the carried first start at a retrain (on a real loop that
   follows Sammie's description of the active-learning loop), the cloud of starts on the
   many-input cases, the inner solve's price in the library. The noise floor -9 waits for the
   study's end. The last step (Sammie's idea, decided 12-18): the optimizer is released in a
   repository of its own, after the hard part, a held-out test that includes ordinary GP
   likelihoods, and a proper search for prior work.
6. **Front-facing docs**: SDEGP API page, README items (pinned).
7. **Observation Noise page** (all models), `sigma_data` units-invariance test (#16); the
   conditioning section of PR 6 belongs with it.
8. **Kernel bounds study** (Sammie, 12-15: needed for a while; evidence: noise-floor README,
   "The bounds", and the item's long form in its last section). SineExp's periods reach 1e5 where the normalized data spans about 3.5: tie
   the bound to the data's range and test on a periodic function; SineExp's best optimum
   needs a search of its own. RQ after its alpha bound. With `normalize=False` the bounds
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
- **Crashes and bugs**: GDDEGP with `rays_list=None` and `normalize=True` crashes in the
  constructor; GDDEGP with `n_order=0`, `der_indices=[]` leaves `derivative_locations` None;
  DDEGP cannot predict with `n_order=0`; DEGP `n_order=0` with `derivative_locations=None`
  crashes in training; DEGP does not check derivative data lengths against
  `derivative_locations`; WDEGP `n_order=0` with several submodels returns a standard deviation;
  WDEGP `mode='full'` ignores `sigma_data`; isotropic RQ reads alpha with `np.exp`, anisotropic
  with `10**`.
- **Speed**: WDEGP prediction slow; SDEGP prediction ~2x DEGP's; lower-order OTI modules for
  value-only predictions; SDEGP sizes its own OTI space by 2 x entries; scoring time grows as
  ray types accumulate in long GDDEGP loops (cause unverified); the gradient's numba loop
  (`chol_utils._fill_sym_minus_outer`) starts 16 threads whatever the BLAS limit says.
- **API**: `rays_list` vs `rays_array` naming; `utils.pso` asserts upper > lower bound, so a
  hyperparameter cannot be fixed through its bounds (a 0.01-wide bound works); `utils.nrmse`
  does not flatten its arguments, so (n, 1) against (n,) silently gives every pair's
  difference; the docstring of `hyperparameter_optimizers.lbfgs` promises strategies that do not
  exist (only 'lhs' and 'sobol'; any other name gives unseeded uniform starts); `rprop` and
  `adam` never get the analytic gradient (forward differences, unseeded starts, a step too small
  to move far); `lbfgs.py` and PSO's refinement compare restarts by scipy's `res.fun`, which
  after an abnormal line-search end is not the NLL at `res.x` (a fix evaluates at `res.x`).
- **Housekeeping**: auto-compile should use the env's `cmake` and clean up after a failure;
  `utils.py` docstring underlines one dash short; reorganize `tests/`; untrack
  `docs/source/coverage/` and stale `jupyter_execute/` files; three sparse getting-started pages
  in no toctree; 128 docs warnings in a full build (broken cross-references on the two
  getting-started pages, bare `np.ix_` in `*_utils.py` docstrings, five equation labels shared by
  `gemogp.rst` and `derivative_enhanced_gaussian_processes.rst`); the bib file: the Krige entry
  (which work to cite is Sammie's call) and two uncited entries that cannot be rendered; 74
  merged local branches to delete, and two whose PRs merged (#17, #63) with one stray commit
  each (look before deleting); the old-checkout backup bundle
  (`/root/Research/old_jetgp_checkout_backup/`, 400 MB) can go once its WDEGP stash is checked;
  `determine_weights` is three identical copies (one shared function); the `SI` kernel has code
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
