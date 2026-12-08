MSE and IMSE for Any Observations
=================================

This chapter gives the theory behind ``jetgp.active_learning``: posterior covariances of
arbitrary derivative observations, and two variance-based criteria for choosing new ones, the
mean squared error (MSE) at a candidate and the reduction of the integrated mean squared error
(IMSE). The package computes these scores; the loop that uses them (which observations to
consider, their costs, when to retrain) is left to the user. An example is in
:doc:`/JetGP_module_examples/active_learning/scoring_mse_imse`.

---

Observations as linear functionals
----------------------------------
Every observation is a linear functional of :math:`f` at one point :math:`\mathbf{x}`: a
weighted sum of partial derivatives,

.. math::

   z = \sum_{\boldsymbol\alpha} c_{\boldsymbol\alpha}\, \partial^{\boldsymbol\alpha} f(\mathbf{x}),
   \qquad
   \partial^{\boldsymbol\alpha} = \frac{\partial^{|\boldsymbol\alpha|}}
   {\partial x_1^{\alpha_1} \cdots \partial x_d^{\alpha_d}},

with :math:`\boldsymbol\alpha = \mathbf{0}` the value itself. A partial derivative has a single
term. A directional derivative of order :math:`k` along :math:`\mathbf{v}` expands, by the
multinomial theorem, into every multi-index of order :math:`k`:

.. math::

   D_{\mathbf{v}}^k f(\mathbf{x}) = \sum_{|\boldsymbol\alpha| = k}
   \frac{k!}{\boldsymbol\alpha!}\, \mathbf{v}^{\boldsymbol\alpha}\,
   \partial^{\boldsymbol\alpha} f(\mathbf{x}).

A *bundle* is a list of such observations, for example what one run of an automatic
differentiation tool returns. The GP needs no particular structure in a bundle: any subset of
partial derivatives can be observed (an order-:math:`k` evaluation along one direction returns
the lower orders too, but which of them to train on is a separate choice).

Posterior covariance
--------------------
Because differentiation is linear, the covariance of two observations is the kernel
differentiated accordingly, :math:`\mathrm{Cov}(\partial^{\boldsymbol\alpha} f(\mathbf{x}),
\partial^{\boldsymbol\beta} f(\mathbf{x}')) = \partial^{\boldsymbol\alpha}_{\mathbf{x}}
\partial^{\boldsymbol\beta}_{\mathbf{x}'} k(\mathbf{x}, \mathbf{x}')`, and for lists
:math:`\mathbf{z}, \mathbf{z}'` of observations, given the training data :math:`\mathbf{y}` at
:math:`X` with covariance :math:`K` (noise included),

.. math::

   \mathrm{Cov}_n(\mathbf{z}, \mathbf{z}') = K_{\mathbf{z}\mathbf{z}'}
   - K_{\mathbf{z}X}\, K^{-1} K_{X\mathbf{z}'} .

The posterior covariance does not involve :math:`\mathbf{y}`. For fixed hyperparameters, the
uncertainty left after observing :math:`\mathbf{z}` therefore does not depend on the values
that will be observed: scoring candidates needs no made-up ("fantasy") values. The values
matter only when the hyperparameters are retrained.

JetGP computes the kernel derivatives with hypercomplex (OTI) automatic differentiation.
Covariances between derivatives of order up to :math:`k` need kernel derivatives of order
:math:`2k`, so their cost grows with the number of OTI coefficients,
:math:`\binom{d + 2k}{2k}`: 21, 66 and 231 for first-order observations in :math:`d = 5, 10,
20`; 126, 1001 and 10,626 for second-order ones.

MSE criterion
-------------
The MSE criterion scores an observation by its posterior variance. To compare observations of
different kinds, ``Posterior.mse`` reports it relative to a prior scale:

.. math::

   \mathrm{MSE}(z) = \frac{\mathrm{Var}_n(z)}{s_k},
   \qquad
   s_0 = \mathrm{Var}_0(f), \quad
   s_k = \lambda_{\max}\!\left(\mathrm{Cov}_0\big(\partial^{\boldsymbol\alpha} f(\mathbf{x})
   : |\boldsymbol\alpha| = k\big)\right),

for a value (:math:`k = 0`) or an order-:math:`k` derivative. For first order, :math:`s_1` is
the largest prior variance of any unit directional derivative. The prior is the same at every
point for JetGP's kernels, which see only differences of inputs.

The ranking of values against derivatives under MSE is a convention, not a measure of
information: a value's variance and a derivative's variance are different quantities. In
synthetic tests (squared-exponential kernel, :math:`d = 2` to :math:`5`, choosing between a
value at a new point and a derivative at an existing point at equal costs), MSE picked a
derivative in 6 to 11 of 20 trials and IMSE in 0 to 4, and MSE's choice reached a median of 37%
to 96% of the best IMSE reduction. IMSE is the criterion to compare observation types.

IMSE criterion
--------------
The integrated mean squared error is the posterior variance of :math:`f` integrated over the
input domain, approximated with reference points :math:`\mathbf{r}_1, \dots, \mathbf{r}_M` and
weights :math:`w_m` (summing to one):

.. math::

   \mathrm{IMSE} = \int \mathrm{Var}_n\big(f(\mathbf{x})\big)\, p(\mathbf{x})\, d\mathbf{x}
   \approx \sum_{m=1}^{M} w_m \mathrm{Var}_n\big(f(\mathbf{r}_m)\big).

The references can be Monte Carlo or quasi-Monte Carlo samples of an input density
:math:`p` (uniform weights), points of a grid or a data pool, or uniform samples with weights
:math:`w_m \propto p(\mathbf{r}_m)`.

Observing :math:`\mathbf{z}` with noise covariance :math:`N` reduces the posterior variance of
:math:`f(\mathbf{r})` by the Schur complement

.. math::

   \Delta\mathrm{Var}(\mathbf{r}) = \mathbf{c}(\mathbf{r})^\top
   \big(S + N\big)^{-1} \mathbf{c}(\mathbf{r}),
   \qquad
   \mathbf{c}(\mathbf{r}) = \mathrm{Cov}_n\big(f(\mathbf{r}), \mathbf{z}\big),
   \quad
   S = \mathrm{Cov}_n(\mathbf{z}, \mathbf{z}),

so the IMSE reduction of a bundle is :math:`\sum_m w_m \Delta\mathrm{Var}(\mathbf{r}_m)`. This
holds for any bundle: values, gradients, Hessian entries, directional derivatives of any order,
or several points at once. It equals the drop in IMSE of the model retrained on the data plus
:math:`\mathbf{z}` with the same hyperparameters (checked in JetGP's tests against such models,
to about :math:`10^{-14}`).

Noise of new observations
-------------------------
By default a new observation has the model's own noise: the noise hyperparameter, which lives
in the model's normalized units, scaled to original units like the observation (by
:math:`\sigma_y^2` for a value and :math:`\sigma_y^2 / \prod_j \sigma_{x_j}^{2\alpha_j}` for
:math:`\partial^{\boldsymbol\alpha} f`). A known measurement noise variance can be given per
observation instead (``noise=`` in the ``Observations`` constructors, original units).

Units and hyperparameters
-------------------------
All covariances, variances and IMSE values are in original units, so scores are comparable
across rounds of an active-learning loop. The hyperparameters are those passed to
``Posterior``. With ``normalize=True`` they are stored in units scaled by the training data, so
rebuilding a model with added points and the same hyperparameter values changes the model in
original units (by 20% for 5 + 1 points and 3% for 40 + 5 in a 2D test): convert them, or
retrain.
