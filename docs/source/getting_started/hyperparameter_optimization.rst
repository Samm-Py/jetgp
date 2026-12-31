Hyperparameter Optimization
============================

Overview
--------
JetGP uses **maximum likelihood estimation (MLE)** to optimize the hyperparameters of Gaussian Process models.
The optimization is performed after model initialization and before making predictions.
All GP modules share a common optimization interface through the ``optimize_hyperparameters()`` method.

------------------------------------------------------------

Basic Usage
-----------

After initializing a GP model (DEGP, DDEGP, GDDEGP, WDEGP or SDEGP), 
hyperparameters are optimized by calling the ``optimize_hyperparameters()`` method:

**Example:**

::

    # Initialize the model
    gp = degp(
        X_train, y_train, n_order, n_bases=1, der_indices=der_indices,
        normalize=True, kernel="SE", kernel_type="anisotropic"
    )
    
    # Optimize hyperparameters
    params = gp.optimize_hyperparameters()

The method returns the optimized hyperparameters, which you pass to ``predict``
(see :doc:`making_predictions`).

For model initialization details, see :doc:`Initializing_JetGP_Modules`.

------------------------------------------------------------

What is Optimized
-----------------

The hyperparameters optimized depend on the kernel and kernel type selected during model initialization.

**Common hyperparameters:**

- **Signal variance** (:math:`\sigma_f^2`): Controls the overall magnitude of function variation.
  Larger values indicate greater function amplitude.

- **Length scale(s)** (:math:`\ell` or :math:`\ell_j`): Controls how quickly correlation decays with distance.
  In JetGP, :math:`\ell` multiplies the distance, so it is the inverse of the usual length scale: a larger
  :math:`\ell` lets the model vary faster.
  
  - *Isotropic kernels*: Single :math:`\ell` shared across all input dimensions
  - *Anisotropic kernels*: Separate :math:`\ell_j` for each input dimension, allowing different 
    correlation structures along different axes

- **Noise variance** (:math:`\sigma_n^2`): Models observation noise or measurement uncertainty.
  It is fitted like the others, also for noise-free simulations (see :ref:`relative_nugget`).

**Kernel-specific hyperparameters:**

- **Rational Quadratic (RQ)**: Shape parameter :math:`\alpha` controlling the mixture of length scales.
  Training searches :math:`\alpha` between 0.1 and 1000 with the anisotropic kernel and between
  0.37 and 148 with the isotropic one. At :math:`\alpha = 1000` the kernel is within
  :math:`3 \times 10^{-4}\,\sigma_f^2` of SE; larger values change it by less than that and cost
  accuracy in its evaluation (a relative rounding error of about :math:`\alpha \times 10^{-16}`).
- **Matern**: Smoothness parameter :math:`\nu` (typically fixed via ``smoothness_parameter``)
- **SineExp**: Period parameters :math:`p_j` for periodic structure

**Reading the returned values:**

The vector starts with the length scales, then RQ's :math:`\alpha` or SineExp's periods if the kernel has
them, then :math:`\sigma_f`, and :math:`\sigma_n` last. Each value is a :math:`\log_{10}`, except
:math:`\alpha` of the isotropic RQ kernel, which is a natural logarithm. With ``normalize=True`` they refer
to the normalized data. For example, a length scale of :math:`-2`, the lower limit of the anisotropic
kernels, means that the model sees no bend along that input: the function is constant there, or a straight
line, however steep.

**Number of hyperparameters:**

.. list-table:: Hyperparameter count by kernel configuration
   :header-rows: 1
   :widths: 30 35 35

   * - Kernel
     - Isotropic
     - Anisotropic
   * - SE (RBF)
     - 3 (:math:`\ell, \sigma_f, \sigma_n`)
     - :math:`2 + d` (:math:`\ell_1, \ldots, \ell_d, \sigma_f, \sigma_n`)
   * - RQ
     - 4 (:math:`\ell, \alpha, \sigma_f, \sigma_n`)
     - :math:`3 + d`
   * - Matern
     - 3 (ν typically fixed)
     - :math:`2 + d`
   * - SineExp
     - 4 (includes the period)
     - :math:`2 + 2d` (includes the periods)

where :math:`d` is the input dimension (``n_bases``).

.. note::
   For **WDEGP** models, hyperparameters are **shared across all submodels**.
   The optimization maximizes the combined log marginal likelihood, ensuring
   consistent covariance structure across the weighted ensemble.

------------------------------------------------------------

Default Optimizer
-----------------

By default, ``optimize_hyperparameters()`` runs L-BFGS from 10 starting points and returns the best
fit it finds. The points are spread over the search bounds by a Latin hypercube with a fixed seed, so
repeated trainings start from the same places. From each one, L-BFGS follows the analytic gradient of
the log marginal likelihood to a nearby optimum. One value is not drawn at random: every start has its
noise at :math:`\sigma_n = 10^{-3.5}`. The likelihood hardly changes when the noise is very small, so a
run that starts there tends to leave the noise where it is, even when a larger value would fit better.

We tested this default on data that played no part in choosing it: 163 datasets from 27 functions (66 of
them successive rounds of active-learning loops), covering all five models and the SE, Matern and RQ
kernels, with 10 trainings on each. A training counts as a miss if its negative log marginal likelihood
ends more than 0.05 above the best value found by a search from 96 starting points. The default missed
in 8 of the 1,630 trainings. JetGP's previous default, a particle swarm, missed in 517 at about the same
computing cost. With 3 starting points instead of 10, the L-BFGS default missed in 56. These counts leave
out five datasets where the best value could not be confirmed, because the rounding error of the
likelihood is itself larger than 0.05, and the periodic SineExp kernel, which is covered below.

These results are for data with little or no noise, such as the output of a deterministic simulation:
142 of the 163 datasets had none, and the rest had at most 0.01% of each quantity's standard deviation.
For noisier data, tell the model how large the noise is. Training fits a noise of at most
:math:`\sigma_n = 10^{-3}` (0.1%, with ``normalize=True``), and beyond that the model starts to follow the
noise in the data. Pass the noise as ``sigma_data`` when you create the model: one standard deviation per
observation, in the order of ``y_train`` and in its original units. In a small test with 1% noise (a 2-D
DEGP), this reduced the prediction error from 3--4% of the function's standard deviation to about 0.5%.
If the last value returned by ``optimize_hyperparameters()`` is :math:`-3`, the fitted noise is at its
limit. Your data may then be noisier than the model assumes, but not necessarily: 12% of the trainings
above ended there on data with little or no noise.

With nearly noise-free data, the fitted noise often stays close to :math:`-3.5`, where the search starts
it: 634 of the 1,630 trainings ended within 0.1 of that value. This is not an estimate of the noise in
your data. It usually means that a smaller noise would fit equally well, so nothing moved it. In 572 of
those 634 trainings, the same optimizer without the fixed noise start reached the same likelihood with a
noise at least 10 times smaller, and the prediction errors agreed to within 0.3%.

The SineExp kernel is harder to train, because its likelihood has many separate optima. On 6 datasets from
two periodic functions, the default reached the best known likelihood in only 1 of 60 trainings. Most of
the fits were still useful: in 52 of the 60, the prediction error was below 10% of the function's standard
deviation, against 47 for the particle swarm. More starting points help: with 3 instead of 10, only 38
fits were that good. When you use this kernel, check the predictions at points that were not used for
training, and raise ``n_restart_optimizer`` if they are poor.

**Large training sets.** With many observations, following every starting point to the end becomes slow, and most
of the starts end at the same fit. For DEGP, DDEGP and GDDEGP models with 500 or more observations, counting every
value and every derivative, you can ask for a faster search in two stages:

::

    params = gp.optimize_hyperparameters(n_restart_optimizer=10, rough_iterations=20)

The number of starting points stays at 10; ``rough_iterations`` sets the length of the short runs. Each start first
gets at most 20 L-BFGS iterations on a sparse version of the model (an SDEGP on the same data). This is much cheaper,
and it shows which optimum the start is heading for. JetGP stops launching starts once six of them agree on the best
one, and then runs L-BFGS on the full model once for each different optimum found.

We compared this search with the default on nine problems with 600 to 720 observations, 54 trainings with each search. It
took 41% of the default's training time (the median; 17% to 67% across the designs), and the prediction errors were the same.
No training ended more than 0.05 above the best known negative log marginal likelihood. The search is less exact,
though: 23 of the 54 trainings ended more than 0.01 above it, against 5 with the default. That is why it is not the
default. Keep the 10 starting points when you use it: with 3, it missed by more than 0.05 in 5 of 54 trainings,
against 1 with the default.

We do not recommend this search for smaller models, which train quickly anyway, or for WDEGP and SDEGP. Those two have
no sparse version to use, so the short runs are made on the model itself, and in our tests that form missed the best
fit more often than the default.

The defaults need no tuning in most cases. These are the options you are most likely to change:

- ``n_restart_optimizer`` (default 10): the number of starting points. More is slower but less likely to
  miss the best fit.
- ``x0`` (default none): your own first starting point, such as the result of an earlier training. It is
  used exactly as given, noise included, and the other starting points are generated as usual.
- ``seed`` (default 42): the seed of the generated starting points. ``None`` draws new ones on every call.
- ``start_noise`` (default :math:`-3.5`): :math:`\log_{10}` of the noise at every generated starting point.
  ``None`` draws it like the other values.
- ``maxiter`` (default 200): the most iterations L-BFGS may take from each starting point.
- ``rough_iterations`` (default ``None``: off): turns on the two-stage search described above. The value is the
  length of the short runs; we tested 20.
- ``debug`` (default ``False``): prints the result from each starting point.

The :doc:`API reference </api/hyperparameter_optimizers>` lists the rest. An option that L-BFGS does not
know is ignored with a warning.

**Example:**

::

    params = gp.optimize_hyperparameters(n_restart_optimizer=20, x0=previous_params)

L-BFGS is the only optimizer that comes with JetGP. A script that names one of the older ones, for example
``optimizer='pso'``, gets an error that says what to call instead. To use an optimizer of your own, pass it
as a function: ``optimizer(func, lb, ub, **kwargs)`` returns the best point and its value.

------------------------------------------------------------

Checking a Fit
--------------

The best check is the prediction error at points that were not used for training. The fit itself also
gives some signs:

- **Do the starting points agree?** ``debug=True`` prints the negative log marginal likelihood reached from
  each one. In our tests, 8 of 10 on average came within 0.05 of the best. If only one gets there, try a
  larger ``n_restart_optimizer``.
- **Is the noise at its upper limit,** :math:`-3`? The data may be noisier than the model assumes (see
  above).
- **Is a length scale at its upper limit (1 for the anisotropic kernels)?** The model then sees almost no
  relation between the training points. In our tests this happened only with fewer than 20 observations in
  3 inputs, and the predictions were no better than a constant.

A length scale at its *lower* limit is normal: it happened in 41% of our trainings, and means that the
model sees no bend along that input. It does not mean that the input is unimportant, because the function
may follow a steep straight line there.

If the predictions are poor, try more data, another kernel, or ``sigma_data`` if the data are noisy.
