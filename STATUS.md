# JetGP status

Last updated 2026-12-18, thirteenth session (**the race's test design is complete and the hard
part is built and pre-checked**, Open item 5; design record `/root/Research/jetgp_optimizer/README.md`,
"Decided" and "The hard part's pre-check: results"). Decided with Sammie, one at a time: the
held-out set (new functions, a typical and a hard part, the hard part taken as built, functions
assigned by a seeded draw from a list written first; Sammie: "love the coin flip idea"); the
reference search (stage 1's recipe in the working box, frozen before the race, doubling as the
pre-check; hits at 0.01 and 0.05); budgets of 2000 and 500 value-call equivalents (about today's
cost of either shipped optimizer, and a small budget), every call counted, screens included
(Sammie's question about the 2048 screen points caught that A's screen was missing); 10 seeds;
the readings (test error costs above 1.10); the rule (the bar is today's L-BFGS; harm at one in
twenty; the most hard-part hits, then the fewest calls, then the simplest); the held-out claim
(written before the run; a hard-case claim needs 8 hard held-out designs from 3 functions); a
sixth hard kind (a polynomial in one input at order 2). **The pre-check** (11 dev cases, 33
designs, 5 minutes): only 2 of 30 designs meet the entry rule (SineExp apart), so a 10-start
search almost never misses at these sizes (at most about 4% on the worst design) and the dev
hard part is read as built, with the entry rule's cut beside it. **Next, in a fresh session**:
the harness, the arms decision, candidates A, B and C, a smoke, then the dev race; the plan is
in the study README, "Next session", step 0.
Twelfth session, 12-18 (**the informed starts are settled for the race**,
Open item 5; all re-scores and synthetic checks, no descents. The data's estimate of the
lengths is a local quadratic fit to every observation, one form for every model kind (equal to
the earlier gradient-difference form where both apply, 0.29 against 0.30 decades from the
optimum on the 45 seen designs; as close with 2 rays in 4 inputs as with the full gradient).
**Sammie's idea**: candidate A gets two informed starts, estimate 2 and the shared scale,
screened by the search; the second gives way to a Sobol start when the two lie within t
decades (t read in the race). RQ's informed starts carry log10 alpha = 1; SineExp has none
until the kernel bounds study. On GP draws with known lengths the starts hold up to 10 inputs
on active inputs (0.15 to 0.31 decades against 0.75 for a uniform draw) but lose nearly
inactive ones to leakage in the curvature fit; **candidate E**, inputs whose measured slope is
far below the fit's go to the box's long end, passed the rule agreed before its test (200 new
functions, 63 real designs) where axis slopes are measured, with 0.8% of active inputs
flagged wrongly; rays keep the limit. Sammie's description of the active-learning loop is on
record for the race's loop case. **Next, in a fresh session**: the rest of the test design;
the plan is in the study README, `/root/Research/jetgp_optimizer/README.md`, "Next session".
Eleventh session, 12-18: **stage 2 of candidate A is the inner solve, and
an Rprop finish from a stop beats L-BFGS-B's own continuation**, Open item 5: a re-score
first showed that a finish after stage 2 has nothing to gain on the 45 seen designs (searches
of 10 starts miss in 0.28% of the cases, all on one plateau design), so the two finishes
were tested in stage 2's place, from each of the 720 saved stops, by a rule agreed before the
run. The inner solve, run through the shipped likelihood for all nine model kinds, enters:
no search of 10 or 16 starts goes wrong and a search of 10 costs 0.865 of the decided
search's calls (0.358 of the baseline's), at an estimated library price of 4 gradient calls
per solve. Rprop shows no gain per search (0.913), but per descent it reaches the reference
from 698 of the 720 stops against 660 for the rest of the L-BFGS-B descent, at about half
the calls; it goes to the hard part as the finisher to test. All dev readings. **Next, in a
fresh session**: the informed first start, then the rest of the test design; the plan is in
the study README, `/root/Research/jetgp_optimizer/README.md`, "Next session".
Tenth session, 12-18: **"What Wren would cook" is walked and candidate A's
stopping rule is decided**, Open item 5: item 3, no statistical NLL tolerance, the test error
is a reading of its own (within 0.05 of an optimum it is the same to half a percent on 13 of
14 atlas designs; within 2 units it moves by 0.88 to 1.44 times; within 30 the NLL gap ranks
it poorly); item 4, at a retrain the previous optimum with its noise reset to -3.5 is
candidate A's first start and the cold starts stay (195 retrain steps: 184 hits against an
expected 182.4 for one cold descent, 15 calls to arrive against 38); item 6 stays parked
with the kernel bounds study; the stopping rule: a two-stage search, every descent stopped
when the NLL fell by less than 0.01 over three iterations and only the lowest stop finished,
at 0.41 of the baseline's calls for 10 starts on the 45 seen designs, confirmed by a control
run. All dev readings.
Ninth session, 12-18: **three of the six directions of "What Wren would cook" are
decided**: the exact inner solve of sigma_f and sigma_n at a fixed kernel shape
is a tool and a finish, not a search of its own (its eigenvalue form is off by up to 16 NLL
units on SE at order 2; by repeated Cholesky it costs 3 to 8 gradient calls; run once at the
end of each saved descent it turns 486 hits of 576 into 520 at 0.01 and 532 into 542 at 0.05,
on DEGP's nine seen designs); an atlas of eleven 2-D maps of the profiled NLL (DEGP, SE and
Matern, with the ends of 16 descents each) shows one basin for SE at order 1 and for Matern,
and two for Branin with SE at order 2, which are gone when the 20 identical rows of Branin's
second derivative in input 2 are left out; the data's own estimate of the lengths lands about
half a decade from the best shape and becomes one informed first start for candidate A; a
cloud of starts around it (Sammie's idea) gave no gain in two dimensions and waits for the 8-
and 10-input cases. All dev readings.
12-17, eighth session: **the optimizer study's local engine was probed and
stays L-BFGS-B, and the candidates' test design is half done**, Open item 5: three engines were
run from the saved starts against the saved L-BFGS-B descents, each read by a rule agreed
beforehand, and none enters. Rprop, on the 45 seen designs: as many hits (677 against 679 of
720 at 0.05) at 1.74 and 1.92 times the steps. A Newton step with the average-information
matrix of AI-REML (Wren's idea), on DEGP's nine designs: 100 of 144 hits at 0.05 against 133,
at 0.46 of the cost; it arrives in 10 calls against 36 where the matrix matches the Hessian
(Matern) and stalls where it is too stiff (RQ, SE at order 2). That step with a secant
correction: 117 of 144; two controls show that the trust-region loop itself is weaker than
L-BFGS-B. The traces: L-BFGS-B is within 0.05 of the reference after a median of 39 calls and
stops after 150. Decided for the test design: the choosing set is the 45 seen designs, for
cost and harm, and a hard part of five kinds with an entry rule.
Seventh session: **the third reshape is dropped and stage 1 of the
optimizer study is closed**: sigma_f in closed form, with the noise as a ratio to
sigma_f, was probed on the 45 seen designs and reads harm on hits by the rule agreed beforehand
(noisy designs: 147 against 172 of 208 descents; the others: 421 against 488 of 512; at a
tolerance of 0.05, 165 against 176 and 460 against 503), although it takes fewer steps (median
0.71 and 0.85 of the baseline's). Most of the loss is an optimum with a large sigma_f and a
large absolute noise, which a box on the ratio admits and today's box does not. The candidates
search today's coordinates, with the start rule and the working box (-9, -3). Also found: the
0.01 hit tolerance sits inside the NLL's rounding noise on 8 of 45 designs (the saved reference
is the lowest of thousands of evaluations); hits are counted at 0.05 as well from now on, and
the earlier readings hold at both.
Sixth session: **form (c) left the optimizer study and the second reshape closed** with the
start rule and the working box (-9, -3); a fitted noise per row type is a parked item of its
own. Also that session, for
the structure thread (Parked): TERA's paper read (method, proofs, limits), and two
plain-numpy checks: the gradient components orthogonal to every difference between points
split off exactly, and the same symmetry splits K into three blocks with second
derivatives. Fifth session: **the optimizer study's start rule is decided, Open
item 5**: every start begins with log10 sigma_n at -3.5, for every candidate and the
reference search; a re-score of the held-out run's saved descents: a search of 10 starts
misses 0.24 of the 13 noisy designs on average, was 1.64, and none of the 32 others either
way. **The second reshape now compares units for the noise**, and the ratio to sigma_f moves
to the third reshape: at 45 saved optima the level at which the noise starts to count
spreads over 1.70 decades (standard deviation) in absolute terms, 1.93 relative to sigma_f
and 0.84 in units of each row's own prior variance. A dev probe of one noise in those units
(form (b)): the same model where the noise does not matter (32 of 32 designs), a worse fit
on 11 of the 13 where it does and a better one on 2, and starts that need no rule (181 of
208 as drawn, against 41, and 172 with the start rule, for the absolute noise). Left open
then, decided in the sixth session: whether the noise per row type (form (c), Sammie's
idea) stays in this study. Also that
session: a first check of a gradient at the screen points (Sammie's idea; not a candidate
on this evidence, and the start value predicts nothing either), a literature search on
multistart with gradients, and two papers for the structure thread (Parked). Fourth
session: **the noise floor has its held-out test**: on 60 new designs, five models and four kernels, a floor of -9 for log10 sigma_n loses
nothing within 0.01 NLL units (its margin on the most accurate case is half a decade); that
it helps the searchers that ship is not established (L-BFGS misses only 4 of 26 runs on the
noisy designs at -16, too few for the reading agreed beforehand; PSO 6 to 16 of 65, unclear
again); -7 is refuted (3.4 to 8.0 NLL units on a nearly linear order-2 case); and starting
the noise high does more than the floor (705 of 832 starts reach a noisy optimum, 352 in
the box from -9, 171 as drawn). **-9 does not ship yet**: it is the study's working box.
Third session: the optimizer study designed (the yardstick, the candidates
and the order agreed; the search space comes before the searchers: the noise box has a dead
range). Second session: **the failure flag's
first part is merged, #107**: `_failed` on all five optimizers, no returned value changed;
**one failure rule for all five optimizers is agreed** (Open item 1); its first step,
dropping SDEGP's 1e8 threshold, is **held**: a held-out check showed that PSO's final
refinement leans on the threshold, and the refinement itself discards improvements in a
third of the runs. Earlier that day, a docs day. **The docs are republished**: gh-pages `9a1cb99` holds main through #105, the
switch's pages and the follow-up, #103, included (#107 changes no docstring). **The reference
lists, #105, are merged**: one list per page with footnote citations, 15 cited bib entries
corrected; a full build gives 128 warnings, was 276. New in Parked: structure in the
derivative-enhanced covariance matrix (Sammie's idea; four papers to read first). 12-16: the
switch, #101, `EPS = 1e-12` on main, its description reviewed section by section, every number
against its log; the docs sweep found an accuracy floor on very accurate models, stated as a
limit, EPS stays 1e-12; the docs follow-up, #103; the RQ alpha bound, #97; the unit-test
check, #98; two parked research directions (the training likelihoods of WDEGP and SDEGP; the
accuracy double precision leaves behind). 12-15: the WDEGP row; the switch covers every
kernel; the SineExp bounds become a study after it; held-out check passed; plumbing merged for
all five models, #79-#86; kernel tests #88; Matern builder cache #90; too-rough or non-integer
Matern smoothness refused, #92 and #94).
History lives in git, the PR descriptions and earlier versions of this file; this file is where
things stand now.

## Where we are

- **Active learning, `jetgp.active_learning`, complete and fast** (#63-#71, #74, #76). Design
  record: `/root/Research/jetgp_active_learning/README.md`. Docs published 12-11 (through #76).
- **Noise floor** (`/root/Research/jetgp_noise_floor/README.md`): training drives sigma_n^2 /
  sigma_f^2 to ~1e-30 and cond(K) to 1e19. The fix: a relative nugget, K + 1e-12 diag(K), with
  cond(H + eps I) <= 1 + n/eps for the diagonally scaled K. It sits in the likelihood, gradient
  and predict, so it applies to all training, not only loops; sigma_n is fitted as before.
- **Held-out check read 12-15** (66 loops, 7 cases not used to choose eps): 0 failures in the 24
  nugget loops (the baselines also had 0 in 42, so it shows no failure added, not one removed);
  no round above the bound (camel_mixed 1e18 -> 1.7e13, SDEGP at 330 rows 5e15 -> 5.3e13);
  accuracy equal to the baseline on four cases at every round and within the PSO-seed spread on
  two; on camel_mixed the last-common-round measure is uninformative (RMSE drops ~100x at one
  retrain whose round depends on the PSO seed) and the nugget sits at its floor (RMSE 0.66-1.6 x
  its noise std; a cost below ~3x cannot be ruled out at three seeds).
- **Scope probe 12-15**: with eps 1e-12, JetGP's own K at forced singular hyperparameters
  factorizes in 48 of 48 cases up to 4020 rows (DEGP orders 1-2, Matern, GDDEGP; 15 of 48
  without), and the bound's worst case up to 8000 rows in plain numpy.
- **Shipping**: `jetgp/nugget.py` with `EPS = 1e-12` since #101 (merged 12-16);
  `jetgp.nugget.EPS = 0` restores the old numbers. The plumbing is merged
  for all five models: DEGP and the shared active-learning rules (#79), GDDEGP (#80), SDEGP's
  training (#82), DDEGP (#84), WDEGP (#86: every submodel's K in training and weighted predict,
  and the K of the interpolation weights). Every PR: bitwise main at `EPS = 0`; tests that
  switch the nugget on; each nugget line's removal fails a test (from #84 on, also each line
  placed on the wrong side of the noise: a gradient case with noise as large as the nugget
  sees it).
- **Kernel tests** (#88, merged; tests only): the nugget with SE, RQ and SineExp, anisotropic and
  isotropic, in every model, submodel type and order of the nugget tests (gradients against
  finite differences, the bound at `EPS = 1e-12`, the active-learning rules), and Matern 5/2
  in one kind per model. No defect; 45 of 45 mutations fail a new test; 895 tests pass.
  Evidence and scripts: the study README, `kernel_tests/`.
- **The WDEGP row, 12-15 evening** (study README, "The WDEGP row and the kernel check": 43
  cases new to the weights decision, four kernels, all three submodel types). With the switch
  0 of 988 matrices fail at the optimum (main: the mode='full' K in 7 of 43 cases per seed);
  the nugget on the weights does no harm in 102 comparisons; end to end no harm in the 35
  cases that are not SineExp; the order-2 case's full K factorizes at 0.21 of the bound.
- **What it turned up** (same section). RQ's K carries a relative error of alpha x 1.1e-16,
  so with the switch some training factorizations are still rejected (0.5% on WDEGP, all in
  RQ cases; 3.9% of RQ's on DEGP; none at an optimum). SineExp: the switch changes where the
  PSO ends, both ways (9 of 42 runs worse than every main run of the case, 7 better; main's
  seeds differ by up to 144x): the kernel with the optimizer, not WDEGP (a plain DEGP shows
  it; SE does not show the harm). With the periods capped at 10 the switch and main agree in
  18 of 18 runs, but Friedman collapses: the bound is the lever, a fixed cap is not the fix.
- **The switch, #101, merged 12-16** (`7a94b4c` code and tests, `81e5039` the docs section,
  `0b73669` the docs sweep).
  `nugget.EPS = 1e-12`. Training data are no longer reproduced exactly: a residual's standard
  deviation is at most its row's noise standard deviation, fitted noise plus nugget (1e-6
  sigma_f sigma_y for a value at the noise floor). Four tests in tests/ assumed EPS = 0, and
  three unit-test classes compared training residuals with a fixed tolerance (Branin GDDEGP:
  residual 1.35e-2 where sigma_f is 650 sigma_y). On `0b73669` (12-16, third session): tests/
  1011 passed, 5 skipped; unit_tests 340 passed, and 340 with EPS = 0; with EPS = 0 the DDEGP
  and WDEGP baseline checks give #97's counts (107 of 111 and 198 of 204 entries bitwise, the
  rest RQ training).
  Docs: the section "Conditioning: the relative nugget" on the Observation Noise theory page
  (eight paragraphs, each agreed), labelled `relative_nugget`.
- **The docs pages with the nugget on, 12-16** (study README, "The docs pages with the nugget
  on, and the accuracy floor"). Three full builds kept in the study folder's `docs_builds/`
  (main at EPS = 0; the switch; the switch with the sweep): 269 warnings each, 340 unit tests.
  - **Eleven statements on five pages** said training data are interpolated exactly, to
    machine precision or by guarantee (seven were listed; one more prose line and three
    printed lines turned up). All reworded: "to within the relative nugget", one sentence per
    page giving the size (a millionth of the prior standard deviation), linked to the section.
    "< 1e-6" was false on the DDEGP and GDDEGP pages before the nugget (1.8e-5, 6.2e-6).
  - **An accuracy floor.** Seven docs examples, three PSO seeds per setting, every optimum
    evaluated with and without the nugget: at the same hyperparameters the error changes by
    15% or less in four; in three it rises, by up to 1.9x (GDDEGP, Branin), 6.7x (DDEGP,
    Branin) and 10.5x (DDEGP, a quadratic; 113x for an untrained directional derivative).
    Those three are below 1e-4 of the function's range without the nugget and below 2e-4
    with it; a DEGP example as accurate does not change. At 9 of the 20 nugget-on optima K
    does not factorize without the nugget. One paragraph on the Observation Noise page.
  - **WDEGP's weights at the training points** (12 cases, SE, d = 2): within 6e-4 of one and
    zero at 20 points; 0.4 to 0.8 off at 40 and 80 points (cond(K) 1e14-1e19), where the
    weighted model still reproduces values and gradients to within 1e-4 of their standard
    deviation; rounding error without the nugget (entries up to 47 at 80 points). One
    paragraph on the theory page; the getting-started page's "guarantee" is now "in exact
    arithmetic".
  - **The DDEGP and WDEGP comparisons** against main's baselines: at fixed hyperparameters
    within 3.4e-12 (DDEGP, 9 cases) and 1.0e-11 (WDEGP, 10 of 12) relative, more only where
    cond(K) is larger (normalize=False: 9.3e-9 and 3.2e-8; WDEGP order 2: 4.4e-10); in
    training (one seed) no run ends on the failure penalty, and the optimum moves for RQ,
    SineExp and two order-2 cases.
- **The evidence on the code that ships, 12-16 third session** (study README, "The PR
  description, and the evidence on the code that ships"; the description itself is
  `switch_pr_description.md` there).
  - The held-out loops and the scope probe had run on the prototype worktree (`b829c48`).
    On `0b73669`: the 24 nugget loops repeat the prototype's records bit for bit (913 of 913
    records, every field but the run time); the probe's 48 cases give the same outcomes and
    condition numbers. The WDEGP row and the DEGP kernel check ran on main `9ceab9c` with
    EPS set in-process: no re-run needed (since then `jetgp/` changed only in #97).
  - Corrections found while checking each sentence against its log (all in the description
    and the study README): held-out "reproduces main" is "within 0.03%" (three cases) and
    "within 0.5%" (two Franke loops); camel's fall at one retrain is 11x-259x, not "~100x";
    the weights' largest RMSE increase in 102 comparisons is 0.03%, and every comparison
    above cond 1e14 is SineExp; RQ's moved optimum in the DDEGP and WDEGP comparisons is
    #97's box (it differs at EPS = 0 too); one of the eight trainings behind "below 1e-4
    without the nugget" is 1.88e-4.
  - The citation for "the scaled matrix decides whether Cholesky succeeds": Demmel, LAPACK
    Working Note 14 (1989), read in its restatement (arXiv:2006.02753, Theorem 3.7): success
    is guaranteed when lambda_min of the scaled matrix exceeds about n^2 x roundoff, which
    eps = 1e-12 gives only up to 67-94 rows; beyond that the evidence is the probes. The
    working note itself was read in full 12-16 (fourth session): its Theorem 3.2 has the
    constant n^2 + n, which gives 66-94 rows. Higham's Thm 10.7 is still unread.
- **The unit-test check ran 150 of 340 tests** until #98 (merged 12-16; `pytest.ini`): pytest's default file names skip
  ten files (`DEGP_unit_test_2.py` and the like); only the docs build ran them. Found because
  the nugget-on docs build reported 4 failures the check could not show.
- **The docs follow-up, #103, merged 12-16** (`f8a509b`, four files under `docs/source`; study
  README, "The docs follow-up").
  - **The broadcasting bug sat on five lines, not two, and on no other page.** A checker ran
    all 388 cells of the 20 pages with executed cells and recorded the operand shapes of
    every subtraction and every `utils.nrmse` call: the five GDDEGP lines, (n,) - (n, 1),
    are the only ones. Fixed: 2.20e+02 -> 1.01e-02, 9.27e+01 -> 3.66e-04, 1.93e+02 ->
    1.37e-05, 8.57e+01 -> 1.48e-06 (Ray 2 unchanged at 1.00e-06: its exact value is zero).
    The perpendicular ray's lines print the absolute error only (relative errors of 1e6 to
    4e8 against an exact zero).
  - **WDEGP example 3**: the maximum second-derivative error ran over ten points, six of
    which carry one: 4.65e+02 -> 1.16e-09 over those six. At the other four the predicted
    second derivative is off by about its own size (114-465 on values of 112-485): a
    prediction, not a defect; the explanation says so.
  - **Demmel's working note is cited** on the Observation Noise page (read in full), and the
    accuracy sentence reads "at most 2 x 10^-4 of the function's range, most of them below
    10^-4".
  - **Build** of the commit's tree: 340 unit tests, 276 warnings (269 + 7, the new citation
    repeated in the other theory pages' lists); no new warnings on the changed pages.
- **The reference lists, #105, merged 12-17** (`22ca552` the lists, `f271eea` the bib entries;
  study README, "The reference lists"; scripts in the study's `reference_lists/`).
  - **One list per page.** Every theory page used to end with the same 21 entries, every work
    cited anywhere. Now `:footcite:` roles and one `.. footbibliography::` under a "References"
    heading: 23 entries on eight pages (6, 5, 3, 1, 2, 3, 1 on the theory pages, 2 on the
    module overview, which had no list); `gemogp.rst` cites nothing and has none. Citations
    are small raised numbers, neighbours not merged; five that are the noun of their sentence
    name the authors (`:footcite:t:`). Chosen among four schemes built as trials (a prefix per
    page, author-year labels, footnotes, one global page), all without bibliography warnings.
  - **The bib file**: all 32 entries rendered with the docs' style; 19 renderings change, 15
    of them cited (an entry type that hid the authors, a reversed name, publisher links
    printed as arXiv, DOI fields holding whole links, "Virigina", proper names in lower case,
    Rakitsch 2013 replaced by the proceedings' own BibTeX, a congress named twice). On the
    site three DOI links and three "arXiv" links had been malformed.
  - **Builds**: main before, 276 warnings; with the lists 128; with the bib entries 128, the
    same lines (340 unit tests each). The 148 that are gone: 147 duplicate citations and a
    directive that failed in every build.
- **Docs published 12-17, twice**: gh-pages `8cecb9e` (main `aac7405`: the switch's pages and
  the follow-up) and `9a1cb99` (main `62289ef`, through #105; built from the identical tree of
  `f271eea`). Live pages checked both times (the nugget section, the corrected maxima, the
  lists, no malformed DOI or arXiv link).

## Decisions (recent; older ones in git history of this file and the design records)

- (12-11) Nugget form eps * diag(K), eps = 1e-12, frozen for the held-out check. Dropped: a
  sigma_f upper bound (costs ~10x RMSE on Branin; does not fix sin-cos) and a raised noise floor
  (no bound on cond(K)). A new observation's nugget is EPS x its prior variance; best_direction
  adds EPS K_0. The to-do list lives here and in the study READMEs, not in GitHub issues.
- (12-15) Held-out accuracy is recorded as it came out, the kanran_hartmann flag included, with
  two explanations: the flag reflects the PSO seed (eps equals base42 there), and camel_mixed is
  uninformative on the agreed measure but shows the nugget at its floor.
- (12-15) **No adaptive jitter**: the nugget ships alone. Stated scope: loops to 330 rows,
  factorization of JetGP's K to 4020 rows.
- (12-15) **No noise-free option**: pinning sigma_n matched fitting it in 12 loops, in accuracy
  and time; the Observation Noise page gets one sentence and the line that does it by hand.
- (12-15) **Ship plan**: plumbing switched off, one model per PR (DEGP, GDDEGP, SDEGP, DDEGP,
  WDEGP), each based on main; a sixth PR sets `EPS = 1e-12` with the evidence and the docs. `EPS`
  stays a module constant (`jetgp.nugget.EPS = 0` restores the old numbers). DDEGP and WDEGP ship
  on the checks alone (no adapters, so no loops).
- (12-15) **WDEGP's interpolation weights get the nugget too** (#86). Their K (training values,
  no noise) is numerically singular at trained length scales from ~40 points in 2-D (SE, cond
  2e14-2e19); the weights are then rounding error (entries up to 310). With the nugget the
  weighted RMSE is lower in 10 of 10 trained cases with n >= 40 (2.6x-1240x) and equal to
  three digits in 16 cases with n <= 20. Not a held-out test, SE only (study README).
- (12-15) **Matern needs nu > the derivative order, everywhere** (#92, merged). One check in
  `KernelFactory.create_kernel` raises for `smoothness_parameter` < order: in every model's
  constructor (28 of 28 too-rough cases; on main they built, never factorized and returned the
  1e6 penalty), in `predict` asked for a derivative above the kernel's order (all nine model
  kinds), in the active-learning scores and in `add`. Above a valid model's order the numbers
  had been silently wrong: prior variance of f_xx -3193 on a Matern 3/2 model, `mse` 2.05 and
  3.60 (a relative variance), and predict's mean jumps at training points with gradients.
  The same place refuses a smoothness that is not a non-negative integer (#94, merged; 2.0
  and numpy integers pass): such a model used to build and fail inside sympy at its first
  likelihood evaluation.
- (12-15) **The rule reads `n_order`, not the derivatives present**: `n_order=2` with gradients
  only and Matern 3/2 is refused, although it ran on main (same NLL as the order-1 model).
- (12-15) **No check of a loop's plan at construction**: the refusal at the first `best_action`
  comes before anything is bought (0 expensive calls); only the first training is spent. The
  loop page says to choose the smoothness for the highest order a loop may add.
- (12-15) **Docs rule: `smoothness_parameter >= n_order`.** The `>= 2 * n_order` in three
  passages was an error (p = n_order trains and predicts in 28 of 28 cases).
- (12-15) **The switch covers every kernel, SineExp included; no kernel exception.** PR 6
  states the SineExp spread as a limit, with the numbers, and points to the optimizer item and
  the bounds.
- (12-15) **The SineExp bounds are their own study after the switch, not a blocker** (main
  suffers from the same box).
- (12-15) **Anisotropic RQ's alpha gets the upper bound 1e3 (log10 3, was 5), as its own small
  PR before the switch.** DEGP, 18 switch runs: rejected training factorizations 3.9% -> 0.1%,
  no measurable accuracy cost. Not a held-out test; DEGP only.
- (12-16) **Unit tests that compare training residuals allow three noise standard deviations
  of the row, fitted noise plus nugget, and never less than before** (r = N (K + N)^-1 y has
  a covariance of at most N). Three classes: GDDEGP Branin, DEGP order 2 with RQ, WDEGP with
  GDDEGP submodels (there the fitted noise alone is 2.3e-6 on rows tested to 1e-6, and the
  residual sits at 0.78 of one standard deviation: why three and not one).
- (12-16) **Tests in tests/ that assumed EPS = 0**: `test_add_scales_the_diagonal_only`
  asserts the shipped 1e-12 and still checks that 0 leaves K untouched; the two tests of the
  default noise's sigma_n rule and `test_a_failing_block_fails_the_likelihood` run with
  EPS = 0 (the nugget's share of the default noise is tested elsewhere: removing its line
  fails 59 of 275 nugget tests).
- (12-16) **#97 records its one flagged case as it came out**, with the fresh-seed result
  beside it (Friedman n = 80: 1.75x on three seeds; 0.91, p = 0.83 on ten).
- (12-16) **A `pytest.ini` widens the test-file pattern** (#98), rather than a longer command.
- (12-16) **Docs wording**: training data are reproduced to within the row's noise; the
  noise-free finding says that its 12 loops were all DEGP; in the Heteroscedastic Noise
  formula the block noises are sigma_{n,f}^2 and sigma_{n,g}^2 (sigma_f^2 is the signal
  variance everywhere else).
- (12-16) **EPS stays 1e-12; the accuracy floor is stated as a limit**, in the Observation
  Noise section and the PR description (Sammie, on the DDEGP numbers: "this is fine keeping
  eps"). No sentence on lowering EPS: one example's re-score only.
- (12-16) **One wording for the claims**: "to within the relative nugget" for "exactly" and
  "to machine precision"; once per page the sentence with the size; the printed line "Errors
  should be small but not zero: ...". WDEGP: the submodels "to within the nugget rather than
  exactly", the weights get their own paragraph with the measurements, the getting-started
  page says "in exact arithmetic" and what holds in JetGP. Lines 110 and 126 of the theory
  page still say the weights "ensure" interpolation (left as the method's design).
- (12-16) **The switch's description**: reviewed section by section in chat. The `SI` kernel
  and the sparse variants are experimental and are not mentioned in it (Sammie); a new limit
  says that the bound on the condition number is not a proof that Cholesky succeeds, with
  Demmel's theorem; a line "Decided against" names the jitter and the noise-free option.
- (12-16) **The branch stays at `0b73669`**: the citation and the reworded sentence (Open
  item 1, the docs PR) go into the follow-up docs PR, before the docs are republished. The
  commit message of `0b73669` keeps the sentence; the PR description has the exact statement.
- (12-16, fourth session) **The follow-up's wording**: the accuracy sentence as above; under
  WDEGP example 3, "reproduces every derivative it was trained on ... At the other four
  points the second derivative is a prediction, and a poor one here (off by about its own
  size)"; the perpendicular ray prints no relative error.
- (12-16, fourth session) **The reference lists stay as they are in #103; their cleanup is
  its own PR** (Sammie: "an old todo that I never got around to"). It needs a label scheme.
- (12-16, fourth session) **Training likelihoods of WDEGP and SDEGP: a future research
  direction** (Sammie's question; Parked).
- (12-17) **Reference lists: the footnote scheme** (`:footcite:`, `.. footbibliography::`),
  chosen over a prefix per page, author-year labels and one global page: no options, and
  nothing special when a work is cited on two pages. Its cost was stated first: raised
  numbers, neighbours not merged. `CLAUDE.md` states the convention.
- (12-17) **For the lists**: `gemogp.rst` has none (it cites nothing); every list sits under
  a "References" heading; the directive at the top of `gaussian_processes.rst` that failed in
  every build is gone; five citations that are the noun of their sentence name the authors.
- (12-17) **The bib entries were fixed in the same PR** (Sammie), every kind of flaw in every
  entry that has it. Not changed: "kriging" stays lower case; which publication the Krige
  entry points to (open, Sammie's call).
- (12-17) **Structure in the derivative-enhanced covariance matrix: after the JetGP work, in
  a new folder under `/root/Research`** (Sammie; Parked).
- (12-17, second session) **The failure flag starts with part (a), and SDEGP's own flag
  belongs to it** (Sammie; the plan had it in (b)): without it the flag is wrong for SDEGP in
  every configuration the tests build, and it changes no returned value. Part (b) is the
  `|NLL_i| > 1e8` guard alone.
- (12-17, second session) **One failure rule for all five optimizers, in one shared module**
  (Open item 1), in three small PRs in the order given there; not chosen: the module first
  and all five switched at once. Sammie is not attached to the guard.
- (12-17, second session) **Dropping the 1e8 threshold is held** after its held-out check
  (design and readings agreed before the runs): no spurious optimum, but a real accuracy
  cost with PSO, traced to the final refinement. Wren's recommendation of that morning,
  formed on 60 dev trainings, did not survive it.
- (12-17, second session) **PSO's acceptance rule is the first candidate of the optimizer
  study, not a patch of its own** (it moves training results for every model; one round of
  changed baselines instead of two).
- (12-17, third session) **The optimizer study's yardstick**: per training problem, the NLL
  gap to a brute-force reference; cost in value-call equivalents, a gradient call at its
  measured cost for the model kind; test RMSE beside it.
- (12-17, third session) **Its candidates**, whole families first: main's PSO and L-BFGS as
  baselines; A, screening then multi-start L-BFGS; B, today's PSO repaired; C, a swarm with a
  gradient step in the velocity update (Sammie's idea; Noel and Jannett 2004). Toal et
  al.'s additions only if a swarm is in the race; the other five optimizers get one
  reference pass against the frozen winner. Whatever comes out best gets a deeper look
  afterwards (Sammie).
- (12-17, third session) **The search space is stage 1, before the candidates compete**
  (after the noise-floor check): three reshapes, one at a time: the noise floor, on the
  other four models; noise as a ratio to sigma_f; sigma_f in closed form. Sammie: the
  problem is not "solved"; approach it creatively, something genuinely new is possible.
- (12-17, third session) **The noise floor's test design** (study README, "Stage 1, first
  reshape"): the claim frozen at -7 for every model and kernel; new cases, half of them
  built to have a noisy optimum; a brute-force reference at each floor; the readings
  written before the run. **Amended the same day** (a side agent's note, checked by a sweep
  of sigma_n at the 21 optima): the frozen claim is -9, with -7 run alongside and reported;
  a noisy optimum is defined by the NLL (the noise there is worth more than 0.01 units);
  the cases include order 2, a function nearly linear in one input, and both; the sweep
  joins the runs.
- (12-17, fourth session) **The held-out test as built** (study README, "Decided"): reading
  (b) has margins (net gains of at least half of L-BFGS's misses at -16, and at least 8 such
  misses for a reading at all); the reference is a screen of 2048 points and descents from
  96 starts per box, sized on the dev designs; SineExp is read for (a) and the sweep only
  (Sammie: no affordable search reproduces its best optimum); 20 cases frozen after a
  pre-check on a spare design; a "high" arm, the same starts with the noise started at -3.5
  (Wren's idea from the dev calibration).
- (12-17, fourth session) **The held-out run's reading** (study README, "Stage 1, first
  reshape: the held-out run"): -9 is safe within 0.01 NLL units (for SE, RQ and Matern on
  references that reproduce; for SineExp at the best points found); that it lets the
  shipped searchers reach more is not established; -7 is refuted; where the noise starts
  matters more than where the box ends.
- (12-17, fourth session) **-9 waits for the end of the study**; until then it is the
  study's working box and main keeps (-16, -3): the benefit for what ships is small, the
  margin is half a decade, and the second reshape may replace an absolute floor (tests,
  baselines and docs examples would move twice).
- (12-17, fourth session) **The second reshape tries a fitted noise per row type** beside
  the ratio to sigma_f (Sammie's idea: a nugget of its own for values, gradients and
  Hessians). A first look on one function: as a conditioning device separate nuggets gain
  nothing (the smallest eigenvalue follows the smallest of them), but the one fitted noise
  already acts as a nugget for one row type. `EPS` stays one number.
- (12-17, fifth session) **The start rule: every start begins with log10 sigma_n at -3.5**,
  for every candidate (a swarm's first positions too) and the reference search; every start,
  not a share (half and half is no better on any group of designs). Main's PSO and L-BFGS
  stay as baselines, with one arm added: main's L-BFGS with the noise of its 10 starts set
  high. The level is not tuned (anywhere in the top two decades does about as well) and is
  restated when the noise coordinate changes. A dev reading; its held-out test comes with
  the candidates' own (study README, "The start rule").
- (12-17, fifth session) **The second reshape compares units for the noise; the ratio to
  sigma_f moves to the third reshape** (study README, "Stage 1, second reshape: first
  evidence on the noise's unit"). Three forms: (a) the absolute noise, as on main; (b) one
  noise in units of each row's own prior variance, the shipped nugget with a fitted size
  (Wren's addition); (c) one noise per row type in the same units (Sammie's idea), which
  contains (b) and, for DEGP and DDEGP, (a). The ratio to sigma_f does not align the level
  at which the noise starts to count; it is what a closed-form sigma_f needs, and only form
  (a) would need it. First a dev probe of (b): done the same session (Open item 5).
- (12-17, sixth session) **Form (c) leaves the optimizer study; the second reshape closes
  with the start rule and the working box (-9, -3)** (Sammie and Wren; study README,
  "Decided" and "A fitted noise per row type"). It is a new model, not a new coordinate: it
  contains (a) and (b), so the NLL gap cannot judge it; the dead range is handled by the
  start rule; where (a) and (b) differ, the test error moves by x0.91 to x1.19 on the ten
  noisy designs that are not WDEGP, six higher and four lower; and containing (a) with a
  length per input takes one noise per derivative component (6 in 2-D at order 2, 15 in
  4-D). Parked as its own item; the upper noise bound stays an open point.
- (12-17, seventh session) **The third reshape closes like the start rule: a dev probe on the
  45 seen designs, its held-out test with the candidates' own** (Sammie and Wren; study README,
  "Decided"): the profiled likelihood has today's local optima away from the box edges, and
  sigma_f is on a bound at none of the 45 saved optima. Agreed before the run: designs and
  descents within 0.01 of the reference against the saved descents of the same 16 starts (the
  noise started at -3.5), harm beyond one descent in twenty; steps, a gain at 10% or more; the
  ratio in (-12, -2.5), every start at -3.0; an arm with sigma_f searched in the same box,
  reported without a reading (Wren's addition).
- (12-17, seventh session) **Hits are counted at 0.05 beside 0.01, and a call on them holds
  only when both tolerances agree** (agreed while the probe ran, before its hits were seen): the
  NLL carries rounding noise at some optima, and every arm's end is evaluated at the point its
  search saw.
- (12-17, seventh session) **The third reshape is dropped as a coordinate change; stage 1
  closes with today's coordinates, the start rule and the working box (-9, -3)** (Sammie and
  Wren): harm on hits by the rule; its largest cause cannot be removed by a box in the profiled
  coordinates; per hit the gain in steps is between nothing and 15%; a fix probed again would be
  tuned on the dev designs. Kept, unscheduled (Sammie likes both): the closed form under a cap on
  the absolute noise, and the closed form used only to set each start's sigma_f (Wren's,
  untested).
- (12-17, eighth session) **The choosing set of the candidates' test has two parts** (Sammie
  and Wren; study README, "The candidates' test design"): the 45 seen designs, for cost and
  for harm, and a hard part to be built. The 45 cannot rank candidates on robustness: with
  the noise started at -3.5 every one of 64 saved L-BFGS-B descents hits at 0.05 on 25 of
  them, 80% or more on 18, and fewer on 2.
- (12-17, eighth session) **The hard part: five kinds and an entry rule.** Many
  hyperparameters with few points (8 and 10 inputs); two likelihood modes (camel with mixed
  derivative sets); the noisy SDEGP kind; RQ's alpha kind; SineExp on a periodic function,
  scored against the best point any candidate finds and reported apart. A design is hard
  when fewer than half of 64 such descents reach its reference at 0.05 and the two halves
  of the reference's starts agree, read from a pre-check. Stated with it: choosing dev cases
  where L-BFGS-B misses tilts the dev race against candidate A; the guard is a held-out set
  taken as built (open).
- (12-17, eighth session) **The local engine was probed as a second axis and the axis is
  closed: L-BFGS-B stays** (Sammie's question on Rprop and Adam; then Wren's idea, which
  Sammie asked for and took up: "I'd rather do this right than fast"). Three probes, the
  design and the rule agreed before each run (the third reshape's rule): Rprop, the
  average-information step, and that step with a secant correction and two controls. None
  enters. Adam was left out (exact gradients, 4 to 15 hyperparameters). No compiled
  optimizer: one Rprop update in numpy takes 11 microseconds, the smallest likelihood call
  on record 0.7 ms. Carried into candidate A's settings, to be tested: a stopping rule
  re-scored from traces and an Rprop finish. Kept, unscheduled: the average-information
  step as a component.
- (12-18) **"What Wren would cook", item 1: the exact inner solve joins in a smaller form**
  (Sammie and Wren; study README, "The exact inner solve: a first check" and "The inner
  solve as a finish"): sigma_f and sigma_n solved at a fixed kernel shape by repeated
  Cholesky factorizations, as the tool of the atlas and as a finish for candidate A, run
  once at each descent's end and tested beside the Rprop finish on the same saved ends
  (hits gained per call added). Dropped: its eigenvalue form (not accurate enough in double
  precision) and the full-descent probe agreed that morning (a step would cost 4 to 9
  gradient calls; it does not merge basins; the start rule already puts the noise where
  the solve would at a start).
- (12-18) **Item 5: an atlas of maps of the profiled NLL, with the ends of 16 descents on
  each; round 1 is drawn** (eleven maps, and three more without Branin's constant rows).
  **Round 2 (RQ's alpha, SineExp's periods) is parked with the kernel bounds study.**
  Sammie: in practice SE or Matern will be used; RQ and SineExp stay in the back of our
  minds, and the code stays robust there.
- (12-18) **Item 2: one informed first start for candidate A**: the lengths from the
  gradient-difference estimate, sigma_f from the inner solve (at that start only: as a rule
  for every start it costs hits), the noise read in two arms (from the solve, and at
  -3.5); then Sobol starts. No fitted variogram. Tested in the candidates' race.
- (12-18) **A cloud of starts around the informed start (Sammie's idea) is kept as an arm
  for the 8- and 10-input cases of the hard part**; in two dimensions it gave no gain, and
  candidate A's starts stay uniform after the first.
- (12-18, tenth session) **Item 3: no statistical NLL tolerance; the test error is a
  reading of its own in the candidates' race** (Sammie and Wren; study README, "What an NLL
  gap costs in test error"). Hits stay counted at 0.01 and 0.05; each search's end is also
  read by its test error against the reference optimum's, the level to be set with the
  test design's other readings.
- (12-18, tenth session) **Item 4 joins in a small form: at a retrain, the previous optimum
  with its noise set to -3.5 is candidate A's first start, and the cold starts stay**
  ("Carrying the search between retrains"). Not adopted: one or two descents in place of
  ten. Tested in the race on a real loop. Open: whether the carried start replaces the
  informed first start at a retrain or stands beside it.
- (12-18, tenth session) **Item 6, a penalty in place of a box, stays parked with the
  kernel bounds study** (Open item 8); nothing was run for it. With this the list is walked.
- (12-18, tenth session) **Candidate A's stopping rule: a descent stops when the NLL fell
  by less than 0.01 over its last three iterations, and the search finishes only its lowest
  stop** ("Candidate A's stopping rule: design" and "results"). The readings were agreed
  before the run (reading B, per search, chooses; reading A, per descent, is reported).
  The choice written before the run picked the one-iteration rule (0.33 of the calls
  against 0.41); Sammie and Wren took the three-iteration rule after seeing that the
  other stops on plateaus (one design: 24% of its 10-start searches end 6.14 above). A
  choice made on dev results, stated as one; its held-out test comes with the candidates'.
- (12-18, eleventh session) **The two finishes are tested in stage 2's place, not after
  it** (Sammie and Wren; study README, "The two finishes: what a finish could gain" and
  "The two finishes in stage 2's place: design"). After stage 2 a finish has nothing to
  gain on the seen designs; that placement waits for the hard part. The inner solve runs
  through the shipped likelihood (one code for all nine model kinds) and is priced as a
  library would pay it, an estimate; Rprop gets two first-step arms and a cap of 300
  calls; the reading is the stopping rule's reading B against the decided search, a gain
  at 0.90 of its calls at 10 starts.
- (12-18, eleventh session) **Stage 2 of candidate A is the inner solve at the lowest
  stop** ("The two finishes in stage 2's place: results"), by the rule agreed before the
  run. A dev reading at an estimated price, which holds up to 7 times the estimate; the
  library implementation and its measured price come with it. On record: per descent the
  solve is weaker than the L-BFGS-B finish (it moves sigma_f and the noise only), which
  ten starts hide on these designs.
- (12-18, eleventh session) **The Rprop finish goes to the hard part as the finisher to
  test** (first step 0.1 decade on the noise, 0.001 on the others), in stage 2's place and
  after it. Not in candidate A today: its first step was set on these designs and per
  search it shows no gain here.
- (12-18, eleventh session) **The optimizer gets a repository of its own as the study's
  last step; the release is held until the hybrid has passed the hard part and a held-out
  test** (Sammie's idea; Sammie and Wren; study README, "Decided"). The order: the hard
  part, a held-out test that includes ordinary GP likelihoods, a proper search for prior
  work, then the repository with a short note. What could stand alone is the multi-start
  L-BFGS-B with the stopping rule and the Rprop finish; the inner solve stays with JetGP.

## Open (in this order)

1. **Nugget, the remaining PRs** (plan and evidence in the study README):
   - **The RQ alpha bound: #97, merged 12-16.** Anisotropic RQ's log10 alpha box is (-1, 3),
     was (-1, 5); every model; nothing at fixed hyperparameters
     changes. With the nugget on, rejected training factorizations 1.90% -> 0.02% (8 WDEGP
     RQ cases, three seeds). A build that ran every unit test on its commit: 340 passed.
   - **The unit-test check: #98, merged 12-16.**
   - **The switch: #101, merged 12-16.** Its description carries the evidence (held-out
     loops, scope probe, the WDEGP row, the RQ and SineExp limits, the accuracy floor, the
     DDEGP and WDEGP comparisons, the suites and the docs builds: all in the study README).
   - **The docs follow-up: #103, merged 12-16** (above): the Demmel citation, the reworded
     accuracy sentence, the GDDEGP page's maxima (five lines) and its perpendicular ray, the
     WDEGP maximum.
   - **The reference lists: #105, merged 12-17** (above), the bib entries with them.
   - The Matern builder cache: #90, merged (`lru_cache` on `matern_kernel_builder` and
     `matern_kernel_grad_builder`, ~0.7 s of sympy per call before). 78 Matern models:
     construction 78.9 s -> 6.5 s, first gradient 73.2 s -> 9.1 s, 0 of 400 entries differ from
     main; quiet machine: `tests/` 226.7 s -> 76.3 s, `unit_tests` 99.1 s -> 38.4 s (CLAUDE.md's
     times corrected there). Then, a small tests PR: Matern in every kernel row of the nugget
     tests (now one kind per model, none in the active-learning rows).
   - **The failure flag** (study README, "The failure flag, part (a)"; scripts and logs in
     the study's `failure_flag/`), in three small PRs.
     **(a) One flag on every optimizer: #107, merged 12-17.** `optimizer._failed` is True
     after an `nll_wrapper`, `nll_grad` or `nll_and_grad` call in which a factorization was
     rejected, and every call clears it first. New on DEGP, DDEGP and WDEGP; GDDEGP had it;
     SDEGP's own is now set when a submodel fails (on main it stayed False, in 20 of 20
     rejected cases, so the assertion on it in `test_nugget_sdegp.py` could not fail). No
     returned value changes: 1082 of 1082 entries bitwise main `be9b14e` (88 cases, three
     methods, four settings, 13 training runs), and the flag agrees with the rejections
     `cho_factor` raised in 88 of 88 cases. `tests/test_failure_flag.py`, 57 tests: a
     rejected matrix at the shipped EPS for every model kind and method, and one rejected
     submodel of several for WDEGP and SDEGP (before, a singular block was tested only at
     EPS = 0, and the sum's failure branch with a stubbed 'degp' submodel, `nll_wrapper`
     only). Removing any of 37 of the 39 flag lines fails a test; the other two are the
     guard's. tests/ 1068 passed, 5 skipped; unit_tests 340. Nothing reads the new flags
     yet except SDEGP (its submodels') and the tests.
     **One rule for all five optimizers, in one shared module (agreed 12-17)**, in place of
     the parts (b) and (c) planned before. A call fails when a factorization is rejected or
     its NLL is not finite: it sets `_failed` and returns the penalty with a zero gradient; a
     sum over submodels fails when any term does; everything else is returned as computed,
     however large. Three small PRs, each based on main (order agreed 12-17):
     **(1) SDEGP: drop the `|NLL_i| > 1e8` threshold, keep the non-finite check: held**
     (below). **(2) WDEGP: a rejected submodel fails the whole call, the same in both
     methods** (today `nll_wrapper` adds 1e6 per rejected submodel to the others' NLL and
     goes on, `nll_and_grad` returns at the first: where every submodel is rejected they
     return 3e6 and 1e6, 26 of 26 WDEGP cases). **(3) The shared module**, when all five
     behave alike, checked bitwise; the narrowed exceptions and the finite check on every
     path go there. (2) and (3) do not depend on (1). Then the penalty's value, with its own
     evidence: 1e6 is below real values (5,794 of 98,968 calls in 60 SDEGP trainings).
     For (3): `cho_factor` raises `LinAlgError` for a matrix that is not positive definite
     and `ValueError` for NaN or inf; WDEGP's likelihood catches `LinAlgError` only and lets
     a non-finite K raise (its `nll_grad` catches any exception); the others turn any
     exception, a programming error included, into the penalty (read in the code). In a
     copy of main all 11 `except Exception:` of the five optimizers became
     `except np.linalg.LinAlgError:`: both suites pass as on main (the docs pages not run).
     No search method reads the flag or looks for the penalty: PSO compares values, L-BFGS
     sees 1e6 with a zero gradient (Open item 5).
     **The guard, and why (1) is held** (study README, "The failure flag, part (a)" and
     "Dropping SDEGP's 1e8 threshold": design and results). It dates from SDEGP's second day
     (`9f13f88`, 2026-04-12: signed weights could drive the NLL to -inf when correction
     blocks became near-singular); no other optimizer checks the value. It trips on real
     NLLs (12-15: SE, long lengths, sigma_f 10^2, noise floor: K factorizes with the nugget,
     yet the optimizer returns 1e6, below the real 3.5e6 and 2.0e8 nearby) and decides 8.7%
     of the likelihood calls in 60 trainings (0.4% to 29% per case; 0 factorizations
     rejected). It acts for 'degp' and 'ddegp' submodels, which run SDEGP's own optimizer on
     a view, and not for 'gddegp' blocks, which run GDDEGP's (probe 12-17, sigma_f 1e-6 and
     noise 1e-8: the first two return 1e6 with the flag set, 'gddegp' its real 1.2e13;
     12-16: its duplicated point returns the real 1.15e9 with the nugget on). The DDEGP
     optimizer is never inside SDEGP (the full DDEGP model is built for prediction only).
     The guard sets `_failed` without a rejected factorization, and no test covers it.
     Held-out check 12-17 (design agreed beforehand; seven cases, three designs each, PSO
     and L-BFGS, both sides from frozen copies of main): what the guard was written for no
     longer occurs (0 of 210 unguarded runs end where it would have acted; no total is
     negative; nothing rejected), and every optimum has bitwise the same NLL under the
     other copy. But with PSO the NLL is higher on average without the threshold in 17 of
     21 designs (nine seeds; p = 0.01), RMSE x1.076 on average, x1.3 to x1.9 on SineExp:
     PSO's final refinement stops within 2 iterations in 10 of the 55 refinements whose
     line search tries a point beyond the threshold (0 with the guard, which returns 1e6
     and a zero gradient there). With L-BFGS the NLL is lower without it in 9 of 21 runs,
     at 2.9x the likelihood calls. So the threshold goes when the optimizer no longer
     leans on it; then `failure_flag/run_heldout_guard.sh` is run again (six minutes).
   - Afterwards: remove the prototype branch `fix/relative-nugget` and its worktree
     `/root/jetgp-nugget`.
2. **Kanran follow-up**, after the switch: #74, #76 (`if best is None: break`) and the nugget.
3. **Docs**: published 12-17 through #105, nothing pending; publish again after the next docs
   change.
4. **DEGP prediction without the n x n differences** (`/root/Research/jetgp_sdegp_predict_scaling/`).
5. **A better optimizer: its own study, designed 12-17** (design record:
   `/root/Research/jetgp_optimizer/README.md`). **Next, in a fresh session** (section "Next
   session" there, step 0): the race's harness (calls charged at each case's gradient price,
   measured on a quiet machine; the caps; arrival traces), the arms decision (A with or
   without its value screen), candidate A from its pieces, B and C, a smoke, then the dev
   race (the 45 seen designs and the 30 hard designs, 5 arms, 2 levels, 10 seeds). Still
   open in candidate A's settings: the carried first start at a retrain, on a real loop that
   follows Sammie's description of the active-learning loop (its design agreed when built);
   the cloud of starts on the many-input cases; the inner solve in the library, with its
   price measured. The number of starts is set by the budgets (10 and 3). The test design is
   complete (thirteenth session: held-out set, reference, budgets, spread, readings, rule,
   held-out claim, the sixth kind, the function list and its draw) and the hard part is
   built and pre-checked (`hard_part/`; 2 of 30 designs meet the entry rule, so the dev
   hard part is read as built). Stage 1 is closed and so is the engine axis.
   The floor -9 waits for the study's end (decisions, 12-17). On the hard part the Rprop
   finish is tested in stage 2's place and after it, with a first step and a cap that are
   not chosen on the hard designs. **The study's last step (decided 12-18, Sammie's idea)**:
   the optimizer is released in a repository of its own, after the hard part, a held-out
   test that includes ordinary GP likelihoods and a proper search for prior work.
   Eleventh session, 12-18 (same README: "The two finishes: what a finish could gain",
   "The two finishes in stage 2's place: design" and "results"; folder `two_finishes/`;
   the paper in `papers/rprop_2026-12-18/`). All dev readings, the 45 seen designs.
   **The room** (re-scores of the traced baseline and the control): after stage 2,
   searches miss at 0.01 on 1.36%, 0.28% and none of the subsets of 4, 10 and 16 starts
   (the baseline's full searches: 1.25%, 0.28%, none); stage 2 is 24%, 11% and 7% of such
   a search's calls (medians over the designs); without it 7.58%, 3.69% and 2.22% miss at
   0.01 and 2.16%, 0.28% and none at 0.05. **What is left at a stop is mostly the noise**:
   at the 654 stops within one NLL unit of their descent's end the noise is a median of
   0.42 decades from that end (90th percentile 3.29), sigma_f 0.0001 (0.0014), the
   farthest other coordinate 0.0001 (0.0017). **The run** (from each of the 720 stops:
   the inner solve through the shipped likelihood, by the scale identity of the third
   reshape; iRprop+ with a first step of 0.1 decade everywhere, and of 0.1 on the noise
   and 0.001 elsewhere, cap 300; three minutes on six processes; every check passed, the
   solve within 0.0081 of the captured-matrix solve at 144 of 144 DEGP stops). **Per
   search** (wrong: the decided search hits and the arm's does not; calls over the decided
   search's at 4, 10 and 16 starts): no stage 2, harm (7.3% of the non-noisy designs'
   searches wrong at 4 starts), 0.702, 0.859, 0.918; the solve, none wrong at 10 and 16
   and 0.5% of the noisy designs' at 4, 0.709, 0.865, 0.920 (priced as run: 0.921 at 10);
   Rprop, none wrong at any size, 0.959, 0.986, 0.981 and 0.818, 0.913, 0.944. Test error
   does not separate the arms (within 0.4% of the reference's). **Per descent, reported
   without a rule** (hits of the 720 stops at 0.01 / 0.05, calls added): the stops 543 /
   612; the rest of the L-BFGS-B descent 660 / 679, 69,171; the solve 628 / 648, 3,224 at
   the library price; Rprop 696 / 699, 68,273 and 698 / 699, 36,432. Rprop's second arm
   ends lower than L-BFGS-B's continuation by more than 0.01 at 35 stops and higher at 3
   (stops 41 to 721 units up, where it reaches the cap); of L-BFGS-B's 27 misses at 0.05
   off the plateau design it hits 22. At those 35 descents L-BFGS-B's last point is not
   stationary (projected gradient: a median of 1.2 NLL units per decade, 0.016 where the
   two agree) and the coordinate that differs most between the two ends is the noise at
   29 (thrown into the dead range on noisy designs, left partway down on the others);
   why L-BFGS-B ends there is not examined, and the shipped `lbfgs` has the same engine.
   **Prior work**: Blum and Riedmiller (ESANN 2013; read in full) compare Rprop alone with
   L-BFGS-B alone on ordinary GPs and never combine them; three web searches found no
   quasi-Newton descent finished by Rprop (not a literature review). Not covered: SineExp;
   any held-out design; a measured library price; the solve followed by Rprop.
   Tenth session, 12-18 (same README: "What an NLL gap costs in test error", "Carrying the
   search between retrains", "Candidate A's stopping rule: design" and "results"; folders
   `nll_gap_vs_test_error/`, `carry_search/`, `stopping_rule/`). All dev readings.
   **Item 3** (the 14 atlas designs, DEGP, 2-D; 476 saved ends and 2322 map pixels; the
   test NRMSE over the lowest end's): within 0.05 of the best NLL 0.997 to 1.005 on 13
   designs (0.96 to 1.03 on one); 0.05 to 0.5 units up, 0.95 to 1.09 (38 pixels); 0.5 to
   2, 0.88 to 1.44; 2 to 30, 0.27 to 4.32, with a rank correlation between gap and error
   below 0.3 on 6 of 14 designs; ends 30 to 500 up, 1.15 to 37; above 500, 36 to 970,000.
   On every design a shape within 30 units predicts better than the optimum (0.27 to 0.99
   of its error; not examined). **Item 4** (the eleven atlas designs grown one Sobol point
   at a time from 5 points: 195 retrain steps, 4076 descents): one descent from the
   previous optimum with its noise reset hits on 184 steps (one cold descent: 182.4
   expected; the best of ten: 194.8) and arrives in a median of 15 calls against 38;
   carried as it is, 175, and 12 descents end where they start (0 of 390 with the reset);
   the lengths move by a median of 0.03 decades per added point; its 11 misses sit where
   cold starts miss too (their hit rate there: 0.55). Not a real loop (Sobol order, the
   normalization rebuilt at every size). **The stopping rule** (the baseline's 720 descents
   traced on the 45 seen designs, all model kinds; four rule families re-scored offline;
   two control runs): the two-stage search with "less than 0.01 over three iterations"
   costs 0.41 of the baseline's calls at 10 starts and 0.40 at 16 (control: 45 of 45
   designs hit, the finished end within 0.01 of the full descent's on 45 of 45); with
   "over one iteration" 0.33 and 0.30, but on one SDEGP design 24% of the 10-start
   searches end 6.14 above (a plateau stop). Used alone, the cheapest rule without harm
   is the projected gradient below 0.1, at 0.55 of the calls; the predicted decrease of
   the quasi-Newton model (the list's rule) reads harm at every threshold. On a descent's
   path the test error is 0.99 to 1.02 of the reference's once within 0.05 (5th to 95th
   percentile; worst 1.11), 0.95 to 1.12 within 0.5 and 0.91 to 1.27 within 2. The
   baseline's first L-BFGS-B run ends with an abnormal line search on 263 of 720 descents;
   after such an end scipy's `res.fun` is not the NLL at `res.x` (Smaller items, API).
   Ninth session, 12-18 (same README: "The exact inner solve: a first check", "The atlas,
   round 1" with its subsections; folder `exact_inner_solve/`). All on seen or new dev
   designs, DEGP only: dev readings. **The inner solve**: for a fixed kernel shape
   K = sigma_f^2 K1 + sigma_n^2 I (to 3e-16 per entry, 9 of 9 designs). The NLL from one
   eigendecomposition of K1 is within 6e-8 of the shipped one on Matern and 0.0071 on RQ,
   and up to 16 units off on SE at order 2, where it picks a wrong inner optimum on one
   design; a Jacobi SVD of the Cholesky factor repairs that at 14 to 20 gradient calls.
   By repeated Cholesky (a scan of the ratio sigma_n / sigma_f and a Brent search; sigma_f
   in closed form) the solve is within 0.013 of the reference on 9 of 9 designs and takes
   31 to 59 factorizations, 3 to 8 gradient calls (the guess had been 20). At the shapes of
   144 random starts it puts the noise at the top of the box at 92 and at the floor at 2:
   the start rule seen from the inside. **As a finish** (576 saved ends, DEGP's nine seen
   designs): hits 486 to 520 at 0.01 and 532 to 542 at 0.05; nothing to gain on Matern.
   **The atlas** (new designs, 20 or 30 points, 121 x 121 shapes, about a minute and a half
   each; 16 L-BFGS-B descents under the start rule, and 16 with the noise as drawn): SE at
   order 1 (Branin, two-scale, camel): one basin, 16 of 16 hits; Matern (camel at order 1,
   Branin and two-scale at order 2): one basin, 15 to 16 hits, the noise worth less than
   0.01 at 90% to 100% of the shapes; SE at order 2: two-scale one basin (16), cone a best
   optimum with the noise on its upper bound (13; 4 as drawn), Branin two basins 2.2 to 5.6
   units apart on 3 of 3 designs (9, 8 and 12 hits), which the inner solve does not merge.
   **Why Branin splits**: it is a quadratic in input 2, so its second derivative there is
   2.0 at all 20 points; without those 20 rows the second basin is gone (16, 16 and 16
   hits). The two basins predict equally well (test NRMSE 1e-5 to 2e-6, the clean one 7%
   to 12% better). Why identical rows make two basins is not established. **The start
   rule, paired**: over the seven order-2 designs 32 starts hit only under the rule and 10
   only as drawn (of 112); on the held-out run's saved descents 601 and 33 (of 2880).
   **Starts from the data**: the gradient-difference estimate of the lengths is a median
   of 0.49 decades from the best shape (observed second derivatives: 0.36), in the better
   tenth of the box; one descent from it hits on 11 of 11 designs with sigma_f and the
   noise solved at the start, in 113 calls against 143. **A cloud of starts around it**
   (Sammie's idea; 176 descents per arm): 145 hits against 153 for uniform starts at a
   spread of half a decade, 148 at one decade; equal where there is one basin (126 against
   124 of 128), fewer where there are two (19 against 29 of 48). sigma_f from the inner
   solve at every start costs hits (142 against 153; cone 6 against 13). **A caveat on the
   day's timings**: the machine's load was checked once and another session was working
   on it; the ratios are within one process, the milliseconds are to be measured again.
   Not covered: the other model kinds (the solve's matrix capture is DEGP's), more than
   two inputs, RQ and SineExp maps, any held-out design.
   Eighth session, 12-17 (same README: "Rprop as the local descent: a dev probe", "The
   average-information step: a dev probe", "The candidates' test design"; folders
   `rprop_probe/`, `ai_probe/`, `candidates_design/`). All on seen designs: dev readings.
   **Rprop** (iRprop+ with the analytic gradient, textbook settings, a largest step of one
   decade; the 45 designs that are not SineExp, 16 saved starts each with the noise at
   -3.5, against the saved L-BFGS-B descents): hits of 720, 677 against 660 at 0.01 and 677
   against 679 at 0.05; steps per design 1.74 times the baseline's on the 13 noisy designs
   and 1.92 on the others (harm by the rule). By kernel: SE 0.85 of the steps, RQ 3.11,
   Matern 3.38. It has no end between 0.01 and 0.05 of a reference (L-BFGS-B: 19), hits 48
   of 48 on `degp_rq_branin_n6` (L-BFGS-B 34), and hits 26 of L-BFGS-B's 41 misses while
   missing 28 of its 679 hits. **The average-information step** (Wren's idea: with
   alpha = K^-1 y and w_j = K_j alpha, A_ij = 1/2 w_i' K^-1 w_j is the average of the NLL's
   Hessian and its expectation, less a term with zero expectation; AI-REML's matrix, from
   memory and unread; DEGP's three seen cases, nine designs, 144 descents). Against a
   finite-difference Hessian at the reference optima A is within 0.78 to 1.61 on Matern,
   0.14 to 1.50 on SE at order 2 and 0.006 to 4.07 on RQ (too stiff along one valley by 40
   to 160 times); the Fisher information is worse at every optimum. A trust-region Newton
   descent with it: hits 81 and 100 of 144 at 0.01 and 0.05 against 122 and 133 (harm), at
   0.46 of the cost; on Matern 48 of 48, within 0.01 after a median of 11 calls against 40.
   **With a secant correction** (a sized rank-one update on top of A): 92 and 117 (harm
   again), cost 0.48; RQ 22 of 48 at 0.05, was 8, the baseline 40. Controls in the same
   loop without A (rank-one and BFGS updates): 101 and 108 of 144 at 0.05, so the loop
   itself loses hits (70 descents of its five arms end more than 20 units above the
   reference, 50 of them with the trust radius below 1e-5; L-BFGS-B and Rprop: none). What
   A contributes in that loop: 26 calls until within 0.05 against 49, about what A is
   estimated to cost (1.6 to 2.5 gradient calls per step, if each K_j is assembled at the
   price of K: the shipped gradient assembles K_j only on its slow path). **The traces**
   (the lowest NLL after every call): L-BFGS-B is within 0.05 after a median of 39 calls
   and spends 110 more before it stops (the reference search's settings); Rprop needs 125.
   **Placed starts** (Wren's second idea, a re-score): a start's sigma_f or lengths do not
   predict a hit (hit rates by tercile 0.81, 0.79, 0.78 and 0.79, 0.82, 0.81). **Starts from
   the data's derivative spreads** (Sammie's question; a first check on the 15 seen designs
   with full gradients, no likelihood runs): the inverse lengths from
   rms(d_jj f) / (sqrt(3) rms(d_j f)) are within a median of 0.31 decades of the optimum's
   at order 2 (12 of 21 within half a decade); from rms(d_j f) / std(f) they are no better
   than a uniform draw in the box (0.94 against 0.87), too short on 39 of 45. Not covered:
   every model kind but DEGP for the average-information step; SineExp; one setting each.
   Seventh session, 12-17 (same README, "Stage 1, third reshape: sigma_f in closed form";
   `third_reshape_probe/`): **the third reshape, probed and dropped.** With the noise as a
   ratio to sigma_f the NLL has one minimum in sigma_f (the concentrated likelihood of the
   kriging literature); the probe gets it from the shipped gradient, no library change. On the
   45 seen designs that are not SineExp (15 cases: all nine model kinds; SE, RQ and Matern; ten
   cases at order 1, five at order 2), 16 descents per arm from the saved starts, against the
   saved descents with the noise started at -3.5. sigma_f is a pure scale in all 15 case types
   (the identity holds to 6e-8); no non-positive quadratic form in 94,812 steps, SDEGP
   included; the closed-form sigma_f at the 720 ends is 10^-0.18 to 10^2.58. The best of 16 is
   within 0.01 of the reference on 45 of 45 designs (test error 0.993 to 1.003 of the
   reference's). Hits, profiled against baseline: 147 against 172 of 208 on the 13 noisy
   designs and 421 against 488 of 512 on the others at 0.01; 165 against 176 and 460 against
   503 at 0.05 (margins 10 and 25: harm). Steps, median over the designs: 0.71 and 0.85 of the
   baseline's; per hit at 0.05, 152 against 178 and 152 against 154. The loss by case at 0.05:
   40 on the two-scale function (ends on the ratio's upper bound with sigma_f 10^2.1 to 10^2.4
   and sigma_n 10^-0.4 to 10^-0.1, 97 to 136 NLL units worse, outside today's box; the arm with
   sigma_f searched in the same box loses there too: the box, not the closed form), 16 on
   degp_rq_branin_n6 (ends up to 4.4 units worse, RQ's alpha at 1.05 to 3.0), 4 on
   gddegp_rq_cone (a second optimum at sigma_n 10^-2.71). Slower on nine well-conditioned
   first-order designs (1.02 to 1.55), faster on the ill-conditioned ones (0.62 to 0.77 on the
   order-2 cases). **The hit tolerance**: at 8 of the 45 reference optima the median NLL of 40
   points within 1e-11 is more than 0.005 above the reference (standard deviation up to 0.003):
   the reference is the lowest of thousands of evaluations, and 69 of the 228 misses of the
   start rule's descents end within 0.05 of it. Counted again at 0.05 the earlier readings
   stand: the start rule 714 against 357 of 832 and 2007 against 1978 of 2048; shipped L-BFGS
   the same counts; PSO unclear as before; the floor's half-decade margin (its sweep rises
   smoothly). Not covered: SineExp, isotropic kernels, `normalize=False`, models with
   `sigma_data` (known noise is absolute: no closed form). Seen designs: a dev reading.
   Sixth session, 12-17: form (c) leaves the study and the second reshape closes with the
   start rule and the working box (-9, -3) (decisions; Parked, "A fitted noise per row
   type").
   Fifth session, 12-17 (same README: "The start rule", "A gradient at the screen points",
   "Multistart with gradients: what a search found", "Stage 1, second reshape: first
   evidence on the noise's unit"; folders `high_start_decision/`, `gradient_screen/`,
   `second_reshape_probe/`). All of it on the 20 held-out cases of the fourth session, which
   are seen: dev readings, 45 designs that are not SineExp. **The start rule** (decided):
   from the saved descents, a search of k starts misses on average 5.34 (k = 4) and 1.64
   (k = 10) of the 13 noisy designs as drawn, 0.58 and 0.24 with every start high, 0.73 and
   0.33 half and half; at most 0.03 of the 32 others in any arm; the hit rate against the
   start's own noise level rises from 0.20 (-7 to -6) through 0.45 to 0.81 and 0.85 in the
   top two decades; the descents cost x0.60 and x0.85 the gradient calls. Not fixed by it:
   near misses where the optimum's noise is very low (a search from above stops at about
   -8, 0.011 to 0.1 NLL units short), one SDEGP design where 54 of 64 high starts end
   together 6.14 units above the reference, and 15 high starts that jump past the live
   range. **A gradient at the screen points** (Sammie's idea, after reading about
   multi-level single linkage): one gradient at each of the 160 saved start points per
   design, rules scored against where the descents ended. The gradient's noise component
   predicts which starts succeed (zero: 5 of 335 hit; above 10 NLL units per decade: 93 of
   177); a cubic along the segment between two samples does not tell basins apart (it lies
   on about the curve of MLSL's distance rule, and with the noise started high four
   descents from the lowest start values find all 45 designs, which neither rule matches at
   that cost); and the start value itself predicts nothing (a hit has the higher start NLL
   with probability 0.55; the screened starts hit no more often than uniform ones), so the
   value screen of candidate A has no support on these designs (an open question in the
   README). Few rival optima on these designs; SineExp not in it. A side agent's literature
   search (unread by us; PDFs in the study's `papers/multistart_search_2026-12-17/`):
   gradient criteria for basin membership are published since 1982 (Boender et al.; Tsoulos
   and Lagaris's MinFinder is the closest), the cubic was not found, TikTak uses no
   gradients and concentrates on the best basin, and neither MLSL nor TikTak was found
   applied to GP likelihoods. **The noise's unit**: the onset figures above; in units of the
   row's prior variance all 15 order-2 designs have their onset at the first step above the
   shipped nugget. **The dev probe of form (b)** (re-optimized with `jetgp.nugget.EPS` as
   the fitted size, the noise hyperparameter at -16; 35 descents per design, six minutes):
   NLL within 0.01 of the absolute form on the 32 designs without a noisy optimum; on the
   13 with one, higher on 11 (median +4.97, up to +88.9 on WDEGP at order 2) and lower on 2;
   test error x0.91 to x1.19 on ten of them (the WDEGP case cannot be read: the switch also
   changes the nugget of the interpolation weights' K); starts that reach the form's best,
   noisy designs, of 208: 181 as drawn and 175 started high, against 41 and 172 for the
   absolute form. Wren's reading, not decided: (b) by itself is not a candidate; that each
   form wins somewhere is the case for (c); the search gain of the relative unit is what
   the start rule already gives.
   Fourth session, 12-17 (same README, "Stage 1, first reshape: the held-out run";
   `noise_floor_heldout/`): the held-out test of the noise floor, 20 cases (every model
   family with every kernel, all nine model kinds, five at order 2), three designs each,
   floors -16 / -9 / -7, 66 minutes. References reproduced by each half of the starts on 45
   of 45 designs that are not SineExp, on 0 of 15 SineExp ones. The box from -9 loses more
   than 0.01 NLL units in 0 of 60 designs (0 of 180 sweeps); on the most accurate case
   (DEGP, SE, order 2, nearly linear, NRMSE 1e-6 to 2e-7) -9 costs 0.0008 and -8.5 already
   0.01.
   Only 13 of 45 designs have a noisy optimum (six cases, all SE or RQ). L-BFGS within 0.01
   of the reference: 22 / 26 / 23 of 26 runs on those, 64 / 64 / 60 of 64 on the others;
   PSO 6 / 16 / 12 of 65 and 94 / 100 / 89 of 160. -7 costs 3.4 to 8.0 units on all three
   designs of the nearly linear order-2 case. L-BFGS's gradient calls per training: 1023 /
   640 / 626; no test-error gain (x1.006, x1.000). The 64 reference starts with the noise
   started at -3.5: 705 of 832 reach the noisy optima (352 in the box from -9, 171 as
   drawn), 1947 of 2048 on the other designs (1935 as drawn). A start with its noise in the
   dead range never moves it; from above the search walks down. Three of L-BFGS's four
   misses are on the one noisy SDEGP case (the likelihood fails at up to 597 of 2048 screen
   points there, 1674 on SDEGP with SineExp): not examined. Not SineExp beyond the sweep;
   anisotropic kernels, `normalize=True`. A first look at a nugget per derivative order
   (Sammie's question; `/root/Research/jetgp_noise_floor/per_order_nugget/`, one function):
   no conditioning gain, and the fitted noise already acts as a nugget for the row type
   with the smallest prior variance.
   Third session, 12-17 (same README, "What others do" and "The shape of the search space"):
   three papers read in full (Basak et al. 2021, Butler et al. 2013, Toal et al. 2011): with
   a gradient, nearly everyone uses a quasi-Newton method from several starts or after a
   cheap global stage; none has derivative data, none compares a swarm with multi-start
   quasi-Newton at equal cost. `nll_and_grad` costs 2.2 to 3.8 `nll_wrapper` calls on DEGP
   (60 to 360 rows), whatever the number of hyperparameters. From the morning's saved optima:
   the noise coordinate has a dead range (runs with equal NLL differ in sigma_n by up to
   8.3 decades; L-BFGS never moves it from its start; at the 21 best optima the NLL is the
   same to the last digit from -16 to -9); the noise starts to count, by 0.01 NLL units,
   between -7 and -3.5, which is 3.9 to 8.1 decades below sigma_f: no single offset
   describes it, and it is lowest for order 2 and for Friedman's long lengths; in 9 of 21
   designs the noise at the best optimum is worth more than 0.01 units (8 by the rule first
   used, sigma_n - sigma_f > -6, which compares with a value row's nugget only), and PSO
   reached that optimum in 0 of 24 runs on the 8 (L-BFGS 15 of 24); on the Matern 5/2 case PSO's end points lie on a ridge whose slope, -2.2 to
   -2.5, is the one theory gives (sigma_f^2 theta^(2 nu) fixed: -2.5); in 8 of 21 designs
   the best optimum has a coordinate on its bound. The checks, runs within 0.01 of the best
   NLL known, floors -16 / -9 / -7: L-BFGS 30 / 36 / 38 of 42 (at -7 its four misses are all
   SineExp), PSO 11 / 15 / 16 of 42 ("unclear" at -7 by the reading written beforehand; it
   still misses the Franke optima at the upper noise bound, and its NLL is worse in 5 of 6
   Friedman runs); no RMSE gain at -7 (PSO x0.995). A floor of -7 costs at most 0.002 NLL
   units at the 21 optima, with no margin at order 2 (-6.5 would cost 0.02 on one order-2 design); -9
   costs nothing there. SDEGP only, and the idea came from these designs: not a held-out
   result. The test design was amended accordingly (decisions, 12-17).
   Found in the second session
   on SDEGP models, 21 held-out training designs (noise-floor README, the held-out results):
   PSO throws its final L-BFGS refinement away when the line search ends abnormally,
   although it lowered the NLL (33 of 105 runs, up to 71 NLL units; one condition in
   `utils.should_accept_local_result`, whose gradient path never sets the "recovered" flag);
   an extreme trial point stalls the refinement (above); one multi-start L-BFGS run reaches
   a lower NLL than the median of ten PSO seeds in 12 of 21 designs and a higher one in 1,
   at a quarter of the likelihood calls, yet on SineExp each of the two fails where the
   other succeeds. Decided 12-17: the acceptance rule is the first candidate inside the
   study, not a patch of its own. Sammie: not convinced that PSO's local refinement is the
   best approach; make it better in general. Earlier evidence:
   (JADE start dependence; L-BFGS stuck when K fails Cholesky). New
   evidence 12-15: on camel_mixed the likelihood has two modes (sigma_f ~10^0.5, poor fit;
   sigma_f 10^3.3-10^4.2, RMSE ~100x lower), and which retrain finds the second depends on the
   PSO seed. Also 12-15: on DDEGP (30-38 rows, PSO pop 100, 15 generations) a rounding-level
   change (BLAS limit 8 vs 1, <= 3e-13 relative) moves the optimum: RQ by 1.7 in one log10
   hyperparameter, Matern's NLL by 0.78. 12-15 evening, SineExp (study README): the PSO's
   seeds differ by up to 144x in RMSE within a case; removing the failure penalty changes
   where it ends; 60 generations instead of 15 is not better (main ends at a worse NLL than
   its own 15-generation run in 3 of 8 cases).
   12-16, docs examples (study README): without the nugget the PSO's three seeds differ by 4x
   and 8x in NRMSE on two DDEGP examples (under 4% with it), and the page's seed is the best
   of three at a worse likelihood; L-BFGS on a third ends elsewhere with 8 BLAS threads than
   with 2 (an untrained ray's RMSE 2.5e-7 against 9.5e-7).
6. **Front-facing docs**: SDEGP API page, README items (pinned).
7. **Observation Noise page** (all models), `sigma_data` units-invariance test (#16); the
   conditioning section of PR 6 belongs with it.
8. **Kernel bounds study** (after the switch; Sammie, 12-15: needed for a while). SineExp:
   periods up to 1e5 (anisotropic) where the normalized data spans about 3.5; for a long
   period the kernel is an SE with inverse length 2 pi l / p (two hyperparameters for one
   quantity, and flatter than SE's own bound allows); tie the bound to the data's range; test
   on a periodic function (none of the cases so far is). Also: RQ after its alpha bound;
   with `normalize=False` the anisotropic length bound's upper end is `np.log(max
   difference)` (a natural log in a log10 box), the isotropic length bounds are the raw
   smallest and largest differences, and the period and alpha bounds ignore the data's scale
   (read in the code, not tested); isotropic SineExp's period bound is 1e3, anisotropic 1e5.
   Evidence so far: study README, "The bounds". The noise bounds, (-16, -3), are part of
   the optimizer study's stage 1 (Open item 5): a floor of -9 is safe within 0.01 NLL units
   on 60 held-out designs and waits for that study's end; noisy optima sit on the upper
   bound -3 (three on 12-17's SDEGP designs, two of 13 on the held-out ones). With more
   noise allowed (12-17, the third reshape's probe) those two end 0.49 and 1.78 NLL units
   lower, at a test error within 1%; but the two-scale function then has an optimum with
   sigma_n 10^-0.4 to 10^-0.1, 97 to 136 units worse, which today's bound keeps out. SineExp's
   best optimum was reproduced by no search there (0 of 15 designs; on 7 the best point
   found is not the lowest of its own noise sweep): it needs a search of its own (12-17).
   Parked here from the optimizer study, 12-18: maps of the profiled NLL for RQ's alpha
   and SineExp's periods (the atlas's round 2: another figure format, those kernels have
   three and four shape hyperparameters), SineExp's periods estimated from the data, and a
   penalty in place of a box (item 6 of "What Wren would cook", which Sammie liked: weak
   priors on the shape; it changes the model, so it needs held-out test error). 12-18,
   tenth session: it stays here; a caution from item 3: within a few NLL units of an
   optimum the test error moves by tens of percent in both directions, so a penalty that
   moves an optimum can help or hurt.

## Waiting on someone

- **Kanran**: does she reuse or warm-start hyperparameters after rebuilding with `normalize=True`? If
  yes, that is the likely cause of her poor hyperparameter updates (`add` / `normalization=` fix it);
  if no, the other suspects remain (#49, #50 directional noise with normalization; WDEGP #52, #53).
  The note and script went 12-08; nothing new is owed. In our reply: her loop needs
  `if best is None: break` since #76 (her example script never reaches it: checked 12-11).
  Not examined: the held-out loop with her actions on Hartmann 3-d ends at relative RMSE
  0.10-0.37 after 40 rounds (K 48-56), with or without the nugget.

## Pinned

- README (`docs/readme-sdegp`, local): merging WDEGP and SDEGP under one "For Large Training Sets"
  heading; the SDEGP page's Example 1 wording. Open until Sammie comes back to them.

## Smaller items

- **Conditioning** (the switch may settle these): `sigma_f` bound (-1, 5) lets the prior variance
  reach 1e10 x the data's (does modelling work: capping it costs accuracy; camel_mixed reaches
  10^4.2); SDEGP 'gddegp' with `normalize=False` fails its own Cholesky at noise 1e-16; the fast
  adapters' `_train_factor` has no fallback when K does not factorize (no jitter, decided 12-15:
  not produced with the nugget up to 4020 rows); DDEGP `normalize=False` training can end on the
  1e6 failure penalty; SDEGP's optimizer counts |NLL_i| > 1e8 as a failure, which a real NLL
  passes (verified 12-15: Open item 1, the failure flag's part (b)); the scope probe did not cover
  SDEGP's submodel matrices, DDEGP or WDEGP (WDEGP now has the row: trained optima, submodels
  to 360 rows and a full K to 960, not forced-singular points).
- **Crashes and bugs**: GDDEGP with `rays_list=None` and `normalize=True` crashes in the constructor;
  GDDEGP with `n_order=0`, `der_indices=[]` leaves `derivative_locations` None; DDEGP cannot predict
  with `n_order=0`; DEGP `n_order=0` with `derivative_locations=None` crashes in training; DEGP does
  not check derivative data lengths against `derivative_locations`; WDEGP `n_order=0` with several
  submodels returns a standard deviation; WDEGP `mode='full'` ignores `sigma_data` (the full
  model is built without it: predictions with and without known noise are bitwise equal);
  isotropic RQ reads alpha with `np.exp`,
  anisotropic with `10**`.
- **Speed**: WDEGP prediction slow; SDEGP prediction ~2x DEGP's; lower-order OTI modules for
  value-only predictions; SDEGP sizes its own OTI space by 2 x entries; scoring time grows as ray
  types accumulate in long GDDEGP loops (unverified cause); the gradient's numba loop
  (`chol_utils._fill_sym_minus_outer`, `parallel=True`) starts 16 threads whatever the BLAS
  limit says: on one small SDEGP model 300 gradient calls took 1.44 s wall and 3.24 s CPU,
  against 1.31 s and 1.25 s with `NUMBA_NUM_THREADS=1`, bitwise equal (12-17, one case;
  parallel study runs set that variable).
- **API**: `rays_list` vs `rays_array` naming; `utils.pso` asserts upper > lower bound, so a
  hyperparameter cannot be fixed through its bounds (a 0.01-wide bound works: the noise-free
  recipe); `utils.nrmse` subtracts its two arguments without flattening them, so (n, 1)
  against (n,) silently gives every pair's difference (read 12-16; none of the docs pages'
  20 calls does it); the docstring of `hyperparameter_optimizers.lbfgs` promises the
  strategies 'exclusion', 'adaptive' and 'clustering' and a default 'adaptive': only 'lhs'
  (the default) and 'sobol' exist, and any other name silently gives unseeded uniform
  random starts (read 12-17; the optimizer study may replace the function); `rprop` and
  `adam` never get the analytic gradient (only `lbfgs`, `jade` and `pso` receive
  `nll_and_grad`): they take forward differences with h = 1e-7, their starts are unseeded
  uniform draws, and Adam's default step of 0.001 over 1000 iterations moves a coordinate
  by about one decade (read 12-17, not run; the optimizer study's reference pass covers
  them); after an abnormal line-search end scipy's L-BFGS-B returns a `res.fun` that is not
  the NLL at `res.x` (362 of 776 such runs in the optimizer study's traced baseline, 12-18,
  by up to 0.011; scipy 1.13.1), and `hyperparameter_optimizers/lbfgs.py` compares its
  restarts by that value (`res.fun < best_val`), as PSO's refinement takes it for the
  swarm's best value (read 12-18; no hit changed in the study's baseline; a fix would
  evaluate at `res.x` or keep the best point evaluated).
- **Housekeeping**: auto-compile should use the env's `cmake` and clean up after a failure;
  `utils.py` docstring underlines one dash short; reorganize `tests/`; untrack
  `docs/source/coverage/` and stale `jupyter_execute/` files (the build also leaves new untracked
  coverage files); three sparse getting-started pages in no toctree; 128 docs warnings in a
  full build (12-17, after #105; 276 before it, 147 of them duplicate citations; 146 on
  12-11), among them broken cross-references on the two getting-started pages (`predictions`,
  `initialization`, `normalize_argument`), bare `np.ix_` in `*_utils.py` docstrings (RST
  reads it as a link target: double backticks) and five equation labels that `gemogp.rst`
  shares with `derivative_enhanced_gaussian_processes.rst` (no `:eq:` role uses them, so no
  link is wrong); the bib file: the Krige entry points to a one-page item in "OR" (1953), not
  to the original paper (which to cite is Sammie's call), and two uncited entries cannot be
  rendered (`multi-dual` has no publisher, `OTI` no school);
  74 merged local branches to delete (counted 12-15), and two whose PRs merged (#17, #63)
  with one stray commit each that never reached main (an old STATUS rewrite; a docstring
  note whose passage is gone from main: look before deleting); the old-checkout backup
  bundle (400 MB, `/root/Research/old_jetgp_checkout_backup/`) can go once its WDEGP stash is
  checked;
  `determine_weights` is three identical copies (`wdegp_utils`, `wddegp_utils`,
  `wgddegp_utils`): one shared function; the `SI` kernel has a branch in the factory and in
  every optimizer's gradient but no test and no docs page (test and document it, or remove
  it); the example page `4d_WDEGP_sparse_ders` is not reproducible run to run (its clusters
  differed between two builds, 12-16); the "144x" of SineExp's seed spread (above and in
  Open item 5) has no source in the study README or its logs (12-16): trace it or drop it (sourced on DEGP, `compare_bounds.log`: max / min over three
  seeds up to 20x on main and 36x with the switch).

## Parked

- **Universal kriging** (Sammie's long-standing wish, 12-11): a mean h(x)^T beta. Every row of K is a
  linear functional L_i f, so H's rows are L_i h (OTI gives the derivative rows for free). Either
  GLS/REML (new likelihood, gradient and predict per model) or a prior beta ~ N(0, B), which is the
  kernel term h(x)^T B h(x') and reaches every model and the active-learning code at once. Open:
  shared vs per-submodel beta (WDEGP, SDEGP), interplay with `normalize=True`. Cheap first check:
  does a quadratic basis remove Branin's sigma_f inflation? (12-15: camel_mixed inflates further,
  to 10^3.3-10^4.2, and is the one case where the nugget's floor is reached: a second test case.)
  12-18, a third: Branin with SE at order 2 has two likelihood basins because its second
  derivative in input 2 is the same number at every point (optimizer study README, "Why
  Branin splits at order 2"); a quadratic mean would carry those rows. Does the split go?
- **HYPAD spread vs density** (the removed page's question, with a fair budget), as a study.
- **Ray placement decoupled from derivative entries** (GDDEGP API; #55 refuses such input for now).
- **Forsythe's conjecture resolved** (relevant if prediction moves to an iterative solver).
- **Backward elimination** for `select_greedy`; **active subspace** (DDEGP + W-perp, input rotation);
  **Faa di Bruno through singleton/pair partitions**; **accuracy follows the observation count**;
  **higher-order structured gradients**; **pyoti's virtual-memory reservation**; **streaming
  SDEGP**; **GPU support**; **DDEGP and WDEGP `Posterior` adapters**; **cost-ratio sweep** for the
  cost-regime page.
- **Does WDEGP's noise make sense?** (Sammie, 12-15; not now.) Every submodel holds all n values
  with its own independent sigma_n^2, so the summed NLL is a composite likelihood that counts
  each value once per submodel; the weights use a noise-free K (plus the nugget); mode='full'
  reuses that sigma_n. Related: the weights decision of 12-15.
- **Training likelihoods for WDEGP and SDEGP** (Sammie, 12-16: a future research direction;
  record: `/root/Research/jetgp_composite_likelihood/README.md`). With `mode='full'` the two
  are the same predictor and differ only in the likelihood they train on: SDEGP's signed
  tree sum is a density, WDEGP's plain sum counts the values once per submodel. The ablation:
  WDEGP `mode='full'` against SDEGP at matched block cost, with neighbouring and interleaved
  derivative groups. A 16-point toy (not JetGP): neither wins everywhere; the grouping
  matters for training (1.7x in the estimate's spread at a short length scale); making
  WDEGP's sum a density does not help; a hybrid (all values in every block, derivative groups
  joined in a chain) stays within 15% of the exact likelihood's spread, with larger blocks.
- **How much accuracy does double precision leave behind?** (12-16, from Sammie's question
  on making derivative-enhanced GPs better; his idea of 12-17 is the structure entry below.) A 1-D
  toy (SE, 12 points with a value and a derivative each, fixed length scales 0.2 / 0.4 / 0.8;
  noise-floor study README, the section of that name): solved without a nugget in 60-digit
  arithmetic the model's RMSE is 1.7e-9 / 3.1e-14 / 4.8e-14; in double with the nugget it is
  2.3e-8 / 1.1e-6 / 1.6e-3. Refining the nugget solution against K gains 1.4x-7.5x only. Not
  tested: trained hyperparameters, more dimensions, a function the kernel fits less well.
  First check: the same comparison on a docs example (Branin, 20 points with gradients, 60
  rows). If the gap is real there: a stable basis for long length scales, or extended
  precision for small budgets.
- **Structure in the derivative-enhanced covariance matrix** (Sammie, 12-17: every method,
  partitioned, sparse or variational, still optimizes a likelihood through a factorization of
  a matrix whose size is the problem, and "there is no way this is the best that can be
  done"; he cannot yet say where the gap is). After the JetGP work, in a new folder under
  `/root/Research`. Threads from the chat (Wren's, not decisions): the big matrix is a small
  one in disguise (every entry is a derivative of one scalar kernel at the same n^2 point
  pairs; for SE each block is the value matrix times a polynomial in the differences); size
  and near-singularity may be one fact (cond(K) 1e19 means fewer independent directions than
  rows); Cholesky is the chain rule of the likelihood. First cheap check: on a saved trained
  model, count the eigenvalues above the nugget. Before any experiment, read four papers
  (cited from memory 12-17, none read yet; remind Sammie to grab them): Eriksson et al. 2018
  (iterative solvers for GPs with derivatives), de Roos, Gessner and Hennig 2021 (structure of
  the gradient Gram matrix, fewer points than dimensions), Chen, Owhadi and Schäfer 2023
  (sparse Cholesky with derivative rows), Padidar et al. 2021 (variational; already in
  `GP_bib.bib`). Two more, brought by Sammie 12-17, both by Seung and Katzfuss: TERA
  (NeurIPS 2026, arXiv 2606.02909, github.com/hseung88/tera; method, proofs, limits and
  Appendices B and E.3 read by Wren, not the experiments) and LITE (arXiv
  2610.10428; main body read by Wren): inside a Vecchia approximation a gradient informs a
  prediction only through directional derivatives along differences between points, m^2 of
  them exactly (TERA) or two per gradient approximately (LITE). Built for many dimensions
  and few neighbours, so not JetGP's regime as a method; the structural fact is the useful
  part. Wren's note, checked numerically and not searched for: the Hessian's covariance
  with a value is 4 kappa''(r) (L d)(L d)^T + 2 kappa'(r) L, in scaled coordinates the
  second derivative along the line between the points and the Laplacian. Their gradient
  noise is in units of the row's prior variance, the unit the second reshape tests.
  12-17, sixth session (both PDFs, `tera_check.py`, `order2_symmetry_check.py` and logs in
  `/root/Research/jetgp_optimizer/papers/structure_thread_2026-12-17/`, to move when the
  folder exists; plain numpy, not JetGP's K). TERA's proof gives more than the paper uses:
  with all n points and n - 1 < d, the gradient components orthogonal (scaled coordinates)
  to every difference between points are uncorrelated with everything else, so K splits
  into a block of n^2 rows and a Kronecker block k x I (cross entries below 5e-16; very
  likely the decomposition of de Roos et al., whose cost TERA quotes as O(n^6): unread, so
  nothing is claimed as new). Wren's reading, not searched for: the reason is a symmetry
  (a rotation that keeps every point fixed leaves the kernel unchanged), and with second
  derivatives it splits K into three blocks: data such a rotation leaves unchanged (values,
  gradient and Hessian components along the differences, the Hessian's trace over the
  orthogonal directions), vector-like data, and traceless data, the last two Kronecker
  products with an identity (SE and RQ, d = 6 to 20, n = 3 to 5: 1155 rows = 80 + 25 x 16
  + 5 x 135, cross entries at most 3e-16); a value is predicted from the first block alone
  (924 rows to 64, equal to 5e-14). With noise it stays exact only if the noise is
  rotation-invariant in scaled coordinates: on gradient rows the relative nugget is and an
  absolute noise with a length per input is not; on Hessian rows neither is (invariance
  needs H_ii at twice the variance of H_ij, the nugget gives three times: off by up to
  2.5e-3 posterior standard deviations at eps = 1e-2). No use in JetGP's regime as it
  stands: with n > d no such rotation exists.
- **A fitted noise per row type** (Sammie's idea; form (c) of the optimizer study's second
  reshape, out of that study since 12-17; record: the study README, "A fitted noise per row
  type"). One fitted noise for values, gradients and Hessians each, in units of the row's
  prior variance. A new model feature: it contains the relative form always and the
  absolute noise only with one noise per derivative component. Evidence so far, on seen
  designs: the absolute and the one-number relative form each fit better somewhere (11 and
  2 of 13 noisy designs) with little change in test error. TERA and LITE fit such a model
  (one noise for values, one relative noise for gradients). A probe needs no library change
  on DEGP and DDEGP (`sigma_data` per row). A test needs held-out test error, cases whose
  noise differs by row type, and a guard against the added hyperparameters. Belongs with
  Open item 7 (the Observation Noise page).
- **Several likelihood optima instead of one** (Wren, 12-17; optimizer study README, "Ideas
  kept for later"): a multi-start search ends at several optima; weight their predictions
  instead of choosing the lowest NLL, and use their disagreement as a signal for where to
  sample next. A new feature: not now.
- **Reading the l^2 invariant-subspace paper** (free time, not project work): notes in the corner's
  `open_threads.md`.
