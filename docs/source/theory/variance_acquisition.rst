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
the lower orders too, but which of them to train on is a separate choice). ``Observations.jet``
builds what a multi-direction evaluation returns: along directions
:math:`\mathbf{v}_1, \dots, \mathbf{v}_m`, every
:math:`D_{\mathbf{v}_1}^{a_1} \cdots D_{\mathbf{v}_m}^{a_m} f` with
:math:`1 \le |\mathbf{a}| \le k`, whose coefficient on :math:`\partial^{\boldsymbol\alpha} f` is
that of :math:`\boldsymbol\xi^{\boldsymbol\alpha}` in :math:`\prod_i (\mathbf{v}_i \cdot
\boldsymbol\xi)^{a_i}`. ``Observations.main_terms`` builds the pure partials
:math:`\partial^a f / \partial x_j^a` along each input, without cross terms. Neither includes the
value, which a new point adds explicitly.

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

GDDEGP predicts directional derivatives along a ray given at each test point. To get every
partial of order :math:`k \le K` at a point from one ray slot, JetGP repeats the point once per
direction :math:`\mathbf{u}_c` of the lattice :math:`\{\boldsymbol\beta : |\boldsymbol\beta| = K\}`
(normalized, in the model's scaled inputs) and solves
:math:`D_{\mathbf{u}_c}^k f = \sum_{|\boldsymbol\alpha| = k} \tfrac{k!}{\boldsymbol\alpha!}
\mathbf{u}_c^{\boldsymbol\alpha} \partial^{\boldsymbol\alpha} f` for the partials (polarization;
the lattice is unisolvent for forms of degree :math:`K`, so the solve is exact, and well
conditioned: condition number below 70 up to :math:`d = 8`, :math:`K = 4`). A point costs
:math:`\binom{d + K - 1}{K}` prediction points, :math:`d` at first order.

MSE criterion
-------------
The MSE criterion scores an observation by its posterior variance. ``Posterior.mse`` reports
it relative to a prior scale, so that it does not depend on the units of the output or of the
inputs. For a value, :math:`\mathrm{MSE}(f(\mathbf{x})) = \mathrm{Var}_n(f(\mathbf{x})) /
\mathrm{Var}_0(f)`. Derivatives are measured in the model's *scaled inputs*
:math:`\tilde x_j = x_j / \sigma_j`, with :math:`\sigma_j` the spread of input :math:`j` in the
training data (the model's ``sigmas_x``). A change of an input's units changes its spread by the
same factor, so scores in scaled inputs do not change. An order-:math:`k` derivative
:math:`z = \sum_{\boldsymbol\alpha} c_{\boldsymbol\alpha} \partial^{\boldsymbol\alpha} f` has
coefficients :math:`\tilde c_{\boldsymbol\alpha} = c_{\boldsymbol\alpha} /
\boldsymbol\sigma^{\boldsymbol\alpha}` on the scaled partials, and

.. math::

   \mathrm{MSE}(z) = \frac{\mathrm{Var}_n(z)}{\|\tilde{\mathbf{c}}\|^2\, s_k},
   \qquad
   \|\tilde{\mathbf{c}}\|^2 = \sum_{|\boldsymbol\alpha| = k}
   \tilde c_{\boldsymbol\alpha}^2\, \frac{\boldsymbol\alpha!}{k!},

where :math:`\|\cdot\|` is the Bombieri–Weyl norm: a directional derivative
:math:`D_{\mathbf{v}}^k f` along a unit vector (in scaled inputs) has norm one, so the length of
:math:`\mathbf{v}` does not matter. :math:`s_k` is the largest prior variance per unit norm of
any order-:math:`k` derivative (a generalized eigenvalue). At first order this is
:math:`\mathbf{v}^\top H \mathbf{v} / \lambda_{\max}(H_0)` for a unit :math:`\mathbf{v}`, the
normalization of the group's earlier active-learning code, now in scaled inputs. The prior is
the same at every point for JetGP's kernels, which see only differences of inputs.

Scaling by each input's own prior derivative variance instead (or, equivalently, measuring
inputs in units of the kernel's length scales) would also remove the units, but it rewards
directions along inputs that barely matter: their prior derivative variance is tiny, so the
relative variance stays near one. In the synthetic tests below it did worse than random
directions with an inactive input.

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

Observations the posterior already knows carry no information: a value at a training point
when the noise is negligible, or a derivative already in the data. Their :math:`S + N` and
:math:`\mathbf{c}` are then round-off, and a ratio of round-off can be any size. JetGP therefore
inverts :math:`S + N` only along its directions above :math:`10^{-10}` of their prior variance,
after scaling each observation to unit prior variance; the other directions gain nothing.
Conditioning, greedy selection and the choice of directions use the same rule.

Choosing a direction
--------------------
A directional derivative of order :math:`k` along a unit vector :math:`\mathbf{v}` is a linear
combination of the order-:math:`k` partial derivatives :math:`\mathbf{p}`,
:math:`D_{\mathbf{v}}^k f = \mathbf{a}(\mathbf{v})^\top \mathbf{p}` with
:math:`a_{\boldsymbol\alpha}(\mathbf{v}) = \tfrac{k!}{\boldsymbol\alpha!}\mathbf{v}^{\boldsymbol\alpha}`.
With :math:`\mathbf{g}(\mathbf{r}) = \mathrm{Cov}_n(f(\mathbf{r}), \mathbf{p})`,
:math:`H = \mathrm{Cov}_n(\mathbf{p})` and the noise of each partial :math:`N` (diagonal), its
IMSE reduction is a ratio of quadratic forms in :math:`\mathbf{a}`:

.. math::

   \Delta\mathrm{IMSE}(\mathbf{v}) =
   \frac{\mathbf{a}^\top A\, \mathbf{a}}{\mathbf{a}^\top (H + N)\, \mathbf{a}},
   \qquad
   A = \sum_m w_m\, \mathbf{g}(\mathbf{r}_m)\, \mathbf{g}(\mathbf{r}_m)^\top .

The default noise of the derivative is :math:`\mathbf{a}^\top N \mathbf{a}`, the noise of the
partials combined like the derivative; a fixed noise variance :math:`\sigma^2` replaces it by
:math:`\sigma^2`. At first order :math:`\mathbf{a} = \mathbf{v}`, so the reduction is a
*generalized Rayleigh quotient*, maximized by the top generalized eigenvector of
:math:`(A, H + N)` (with a fixed noise, of :math:`(A, H + \sigma^2 I)`), and the maximum is the
top eigenvalue: a :math:`d \times d` eigenproblem per point, with no search. The MSE version
maximizes :math:`\tilde{\mathbf{v}}^\top \tilde H \tilde{\mathbf{v}}` in scaled inputs, the top
eigenvector of the scaled gradient covariance. The two differ: MSE looks for the direction in
which the derivative is least known, IMSE for the one in which knowing it tells most about
:math:`f` over the domain. In synthetic tests (inputs with equal spreads) the MSE direction
reached a median of 76% to 99% of the best IMSE reduction when all inputs mattered; the
per-direction relative variance :math:`\mathbf{v}^\top H \mathbf{v} / \mathbf{v}^\top H_0
\mathbf{v}`, another candidate normalization, fell to 14% with an inactive input, below random
directions.

**Units.** With the default noise, the IMSE direction does not depend on the units of the
inputs: rescaling the inputs transforms :math:`A`, :math:`H` and :math:`N` alike, so the
generalized eigenvector describes the same physical direction (checked in the tests with input
units differing by :math:`10^5`). A fixed noise variance :math:`\sigma^2` is the same for every
unit direction in original units, which ties the choice to those units.

**Given observations.** To choose a direction to go with other new observations
:math:`G` (a value at the same point, a planned batch), both matrices are first conditioned on
:math:`G` by the Schur complement, :math:`\mathbf{g} \leftarrow \mathbf{g} - C_{\mathbf{r}G}
(S_G + N_G)^{-1} S_{G\mathbf{p}}` and :math:`H \leftarrow H - S_{\mathbf{p}G} (S_G + N_G)^{-1}
S_{G\mathbf{p}}`. The result is the extra reduction of the derivative on top of :math:`G`.

**Higher orders and finite sets.** For :math:`k \ge 2`, :math:`\mathbf{a}(\mathbf{v})` is a
polynomial of degree :math:`k` in :math:`\mathbf{v}` and the ratio has no eigenvector solution;
it is maximized numerically on the unit sphere (multistart BFGS from the coordinate axes and
random directions). A finite set of allowed directions (the coordinate axes, or directions an
evaluation tool supports) is scored directly.

The closed form was checked against brute force (refactorizing the covariance for 3601
directions in 2D and 20,000 in 3D: it matched or beat every sampled direction) and, in JetGP's
tests, against the IMSE reduction of the returned direction and dense scans of directions.

Actions and costs
-----------------
An action is a kind of observation that can be made: a bundle template (for example a new value
and its gradient, or the directional derivative along the best direction), a cost (a number, a
function of the point, or one value per candidate, as for stored runs) and the points where it
can be made. ``Reference.best_action`` scores each action at each candidate by the IMSE reduction
of its bundle against the current data, the *gain* :math:`g`, and combines it with the cost
:math:`c` by an objective, :math:`g / c` by default (any function, for example
:math:`g - \lambda c`). It returns the best and every score; when to stop, what to retrain and
how to batch stay in the user's loop.

An action can be made at a finite set of candidates (a pool, the training points) or anywhere in a
box. In a box, ``best_action`` scores a scrambled Sobol set (256 points by default), refines the
best three with L-BFGS-B (finite differences, in the box's unit coordinates so the search does not
depend on input units, with the objective scaled by the best screened score) and keeps the best of
both. Gain landscapes can have several near-equal peaks, and best-direction gains have kinks where
the best direction switches, so the result is the best local peak found. In tests, refinement from
64 screened points found the peak of a smooth 2D landscape (beyond a 101 x 101 grid's best), beat
4096 screened points in 5D by 2-5%, and on a rugged 2D landscape (four peaks within 1%) reached a
peak within 1% of the best.

Several directional derivatives at one point are fine. Once one is observed, the next best
direction moves to where information remains (not necessarily orthogonal to the first). Without
noise, a first-order direction beyond :math:`d` independent ones gains nothing, since they
determine the gradient; with noise, repeating a direction counts as a replicate and still gains a
little.

Choosing what to train on
-------------------------
A tool run returns a bundle, but every component the GP trains on enlarges it.
``Reference.select_greedy`` picks components of a candidate bundle one at a time, each the one
whose IMSE reduction after the earlier picks is largest, and stops at a share of the whole
bundle's reduction (99% by default), after :math:`k` picks, or below a minimum gain. Each pick
conditions the candidates' joint covariance by a rank-one update, so the selection is a pivoted
Cholesky factorization with an IMSE pivot rule (largest posterior variance would be the MSE rule).
An optional closure rule picks a partial derivative only after its lower-order parents at the
same point, as in dimension-adaptive sparse grids. In a 2D test (15 points with value, gradient and
Hessian, 90 observations) greedy picks reached 99% of the full reduction with 18-22 observations
and 99.9% with 33, against 36 and 52 for random order.

Conditioning: batches and lookahead
-----------------------------------
For fixed hyperparameters the posterior after further observations :math:`\mathbf{z}` (noise
:math:`N`) is again Gaussian, with every covariance updated by a rank-:math:`k` term,

.. math::

   \mathrm{Cov}_{n+z}(a, b) = \mathrm{Cov}_n(a, b)
   - \mathrm{Cov}_n(a, \mathbf{z}) \left(\mathrm{Cov}_n(\mathbf{z}, \mathbf{z}) + N\right)^{-1}
     \mathrm{Cov}_n(\mathbf{z}, b),

and no observed values are needed. ``Posterior.condition`` returns this posterior, so any score of
a next observation can be taken as if :math:`\mathbf{z}` were already made: a batch is picked
greedily (pick, condition, pick again), a lookahead compares branches from the same posterior, and
several directional derivatives at one point follow one another. Conditioning again extends
:math:`\mathbf{z}`; the prior, and with it the MSE scale, is unchanged. It agrees with a model
rebuilt with :math:`\mathbf{z}` in its training data (same hyperparameters) to round-off.

Noise of new observations
-------------------------
By default a new observation gets the model's noise hyperparameter, which lives in the model's
normalized units, scaled to original units like the observation: each partial derivative's noise
as DEGP observes it (:math:`\sigma_y^2` for a value,
:math:`\sigma_y^2 / \prod_j \sigma_{x_j}^{2\alpha_j}` for :math:`\partial^{\boldsymbol\alpha} f`),
combined like the observation (:math:`\mathbf{a}^\top N \mathbf{a}` for a directional
derivative). One convention serves every model. It is the model's own noise for DEGP, and for
GDDEGP at first order and along the coordinate axes. GDDEGP observes a directional derivative of
order :math:`k \ge 2` along an off-axis direction :math:`\mathbf{v}` with noise
:math:`\sigma_y^2 \sigma_n^2 \|\mathbf{v} / \boldsymbol\sigma_x\|^{2k}`, up to half the default;
the default slightly lowers such scores (IMSE reductions 0.2% low at noise standard deviation 0.1,
7e-5 at 0.01, in a 2D test). A known measurement noise variance can be given per observation
instead (``noise=`` in the ``Observations`` constructors, original units).

Units and hyperparameters
-------------------------
All covariances, variances and IMSE values are in original units, so scores are comparable
across rounds of an active-learning loop. The hyperparameters are those passed to
``Posterior``. With ``normalize=True`` they are stored in units scaled by the training data, so
rebuilding a model with added points and the same hyperparameter values changes the model in
original units (by 20% for 5 + 1 points and 3% for 40 + 5 in a 2D test): convert them, or
retrain.
