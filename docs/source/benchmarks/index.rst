.. _benchmarks:

Benchmarks
==========

This page measures how accurate JetGP's models are and how long they take to train on the benchmark
problems from the JetGP paper (`Roberts et al., SoftwareX, 2026
<https://doi.org/10.1016/j.softx.2026.102734>`_, Sections 4.2–4.5), rerun in December 2026. Each
case reports two numbers, averaged over five training designs: the normalized root-mean-square error
(NRMSE) on held-out test points, and the wall-clock time to train the model. DEGP is compared with
two other gradient-enhanced Gaussian process implementations, GPyTorch and GEKPLS, on three test
functions. The later sections compare JetGP's other models in the same way: DDEGP on an
active-subspace problem, GDDEGP and WDEGP on the Morris function, and, new here, SDEGP against DEGP
and WDEGP. Every comparison is made at the same number of training points N, because in practice
each point is usually an expensive simulation together with its derivatives. The timings differ from
the paper's, which came from another machine and an earlier version of JetGP.

Setup
-----

All timings come from one laptop (AMD Ryzen 7 5800HS, 8 cores, 12 GB under WSL 2), run one case at
a time. JetGP and GEKPLS (SMT 2.10.1) use NumPy with OpenBLAS; GPyTorch 1.13 uses PyTorch 2.2.2 with
Intel MKL. On this processor, MKL takes about 1.25× as long as OpenBLAS to multiply double-precision
matrices and factors them 2–3× faster, so part of a timing gap between libraries can come from the
BLAS rather than the method.

Each training set is a Latin hypercube design of N points, drawn with five different seeds, with the
function value and its gradient at every point; the later sections note where a model uses fewer
derivatives. The test set is a fixed Latin hypercube design of 2000 points. NRMSE is the
root-mean-square error on the test set divided by the range of the test outputs, which makes it
comparable between functions, and training time is the wall-clock time to fit the model. All JetGP
models use an anisotropic squared-exponential kernel, with hyperparameters found by JADE (population
10, 10 generations) followed by one L-BFGS-B refinement of the best candidate. GPyTorch uses its
gradient kernel (RBFKernelGrad, one length scale per input), trained with Adam at PyTorch's default
learning rate of 0.001 and reported after 100, 200, 500 and 1000 iterations. GEKPLS (SMT) uses d
partial-least-squares components and builds one extra point around each training point from its
gradient; GEKPLS-ndim builds d extra points.

DEGP against GPyTorch and GEKPLS
--------------------------------

JetGP DEGP has the lowest error in all nine cases (Fig. 1) and usually trains second-fastest, behind
plain GEKPLS, whose error on Morris barely improves with N. GEKPLS-ndim comes close in accuracy on
the two smaller functions but is the slowest method on Morris at N ≥ 100. With default Adam settings,
more GPyTorch iterations lower its error at a proportional cost in time; on Morris at N = 200, 1000
iterations end with about 3× JetGP's error after 23× its training time.

.. figure:: fig1_degp_baselines.png
   :width: 100%
   :alt: NRMSE and training time against the number of training points for JetGP DEGP, GPyTorch
         and GEKPLS on the OTL circuit, Borehole and Morris functions.

   NRMSE (top) and training time (bottom) against the number of training points N on the OTL
   circuit (6D), Borehole (8D) and Morris (20D) functions. Lines join the means over 5 seeds;
   faint marks are single seeds.

.. include:: tables/table1_degp_baselines.inc

Active subspace (10D)
---------------------

The active-subspace function varies only along two known directions, and DDEGP uses just the
derivatives along those two directions at each point, instead of all ten partial derivatives. That
makes it the fastest to train at N ≥ 50, but less accurate: its error is the highest of all methods
at N = 10 and 50, and about 1.7× DEGP's at N = 50 and 100 (Fig. 2). DEGP is about as accurate as the
best baselines, GEKPLS-ndim and GPyTorch at 1000 iterations, at a fraction of their training time.

.. figure:: fig2_active_subspace.png
   :width: 100%
   :alt: NRMSE and training time against the number of training points on the 10D active subspace
         problem.

   NRMSE (left) and training time (right) on the active subspace problem (10D): JetGP DDEGP with
   two directions, JetGP DEGP with the full gradient, and the baselines.

.. include:: tables/table2_active_subspace.inc

GDDEGP on Morris
----------------

GDDEGP uses q derivatives at each training point, along random directions that change from point to
point, instead of all 20 partial derivatives. All three variants train faster than every other method
at every N, and more directions lower the error once N ≥ 100 (Fig. 3). With three directions at
N = 200, GDDEGP has about 3.4× DEGP's error but trains about 23× faster; from N = 100 on, it is more
accurate than GEKPLS, GEKPLS-ndim and GPyTorch at 100 iterations, though not GPyTorch at 1000.

.. figure:: fig3_gddegp.png
   :width: 100%
   :alt: NRMSE and training time against the number of training points for GDDEGP with one to
         three directions per point on the Morris function.

   NRMSE (left) and training time (right) on the Morris function (20D): GDDEGP with q = 1, 2, 3
   directional derivatives per training point, JetGP DEGP, and the baselines.

.. include:: tables/table3_gddegp.inc

WDEGP on Morris
---------------

WDEGP combines submodels that each see every function value but only part of the gradient data: one
training point's gradient per submodel in the standard version, or those of a small group of nearby
points in the grouped version. It trains faster than DEGP at every N, but its error falls behind as N
grows, to about 2.6× DEGP's at N = 200; grouping saves a little more time for slightly higher error
(Fig. 4). From N = 100 on, both versions are more accurate than every baseline, including GPyTorch at
1000 iterations, in a small fraction of its training time.

.. figure:: fig4_wdegp.png
   :width: 100%
   :alt: NRMSE and training time against the number of training points for standard and grouped
         WDEGP on the Morris function.

   NRMSE (left) and training time (right) on the Morris function (20D): WDEGP with one submodel per
   training point (standard) and with grouped submodels, JetGP DEGP, and the baselines.

.. include:: tables/table4_wdegp.inc

SDEGP: when it pays off
-----------------------

SDEGP uses all of DEGP's data and predicts with the full DEGP model; it only approximates the
likelihood used to fit the hyperparameters, by combining the likelihoods of small groups of nearby
points. At the same N it is slightly less accurate than DEGP but trains much faster once N ≥ 100: at
N = 200, with about 10 points per group, it has 1.27× DEGP's error in about a ninth of the training
time, and smaller groups save more time for a little more error (Fig. 5). It beats WDEGP on accuracy
at every N and on time from N = 100 on, so on this test it pays off when fitting time, not the cost
of collecting data, is what limits N; we have tested it only on Morris.

.. figure:: fig5_sdegp.png
   :width: 100%
   :alt: NRMSE and training time against the number of training points for DEGP, SDEGP and WDEGP
         on the Morris function.

   NRMSE (left) and training time (right) on the Morris function (20D): JetGP DEGP, SDEGP with
   about 10 and about 5 points per group, and WDEGP (standard and grouped).

.. include:: tables/table5_sdegp.inc

Reproducing these results
-------------------------

The benchmark scripts are in the repository's `tests/ <https://github.com/Samm-Py/jetgp/tree/main/tests>`_
folder, one per method and test function (``tests/jetgp_degp/``, ``tests/gpytorch/``, ``tests/gek/``
and so on), with a runner for each group in ``tests/bash_scripts/``. Each run appends its result to
``tests/data/``, whose README records the machine, package versions and dates of the runs on this
page; GPyTorch and GEKPLS need their own environment (GPyTorch 1.13 with PyTorch 2.2.2, SMT 2.10.1).
JADE has since been removed from JetGP, and the scripts now train with the default optimizer: the ones
that made this page are at the tag
`archive/optimizers <https://github.com/Samm-Py/jetgp/tree/archive/optimizers/tests>`_.
``python tests/plots/plot_benchmarks_page.py`` redraws this page's figures and tables from those
results. The results behind the paper, timed on a different machine, are kept at the tag
`softwarex-2026-data <https://github.com/Samm-Py/jetgp/tree/softwarex-2026-data/tests/data>`_.

.. rubric:: Notes

.. [#batched] GPyTorch on Morris with N = 200: its posterior mean was predicted in batches of 200
   test points to fit in 12 GB. Training and NRMSE are unaffected.
