Note on Observation Noise
=========================

In practice, it is typical that the observed outputs are contaminated with independent Gaussian noise, so that

.. math::

    y_i = f(\mathbf{x}_i) + \epsilon_i, 
    \quad \epsilon_i \sim \mathcal{N}(0, \sigma_n^2)

Using the block notation :math:`\Sigma_{ij}` for covariance matrices, where :math:`\Sigma_{11}` denotes the covariance of the training outputs with themselves, the presence of noise modifies only this block:

.. math::

    \Sigma_{11} \;\;\longrightarrow\;\; \Sigma_{11} + \sigma_n^2 I

All posterior and marginal-likelihood expressions follow from this replacement. This convention applies generally, including cases with derivatives or multi-output structures.

Noisy Joint Distribution
-------------------------

.. math::
    :label: eqn_noisy_joint

    \begin{pmatrix}
        \mathbf{y} \\
        f(\mathbf{X}_*)
    \end{pmatrix}
    \sim \mathcal{N}\left(
    \mathbf{0},
    \begin{pmatrix}
        \Sigma_{11} + \sigma_n^2 I & \Sigma_{12} \\
        \Sigma_{21} & \Sigma_{22}
    \end{pmatrix}
    \right)

Noisy Posterior
---------------

.. math::
    :label: eqn_noisy_posterior

    p(f(\mathbf{X}_*) \mid \mathbf{y}) &= \mathcal{N}(\boldsymbol{\mu}_*, \boldsymbol{\Sigma}_*) \\
    \boldsymbol{\mu}_* &= \Sigma_{21} \left(\Sigma_{11} + \sigma_n^2 I\right)^{-1} \mathbf{y}, \\
    \boldsymbol{\Sigma}_* &= \Sigma_{22} - \Sigma_{21} \left(\Sigma_{11} + \sigma_n^2 I\right)^{-1} \Sigma_{12}

Noisy Marginal Log-Likelihood
------------------------------

.. math::
    :label: eqn_noisy_mll

    \log p(\mathbf{y} \mid \mathbf{X}, \boldsymbol{\psi}, \sigma_n^2)
    = -\tfrac{1}{2}\mathbf{y}^\top\!\left(\Sigma_{11} + \sigma_n^2 I\right)^{-1}\mathbf{y}
    -\tfrac{1}{2}\log\!\left|\Sigma_{11} + \sigma_n^2 I\right|
    -\tfrac{n}{2}\log(2\pi)

Generalization
^^^^^^^^^^^^^^

For augmented problems such as derivative-enhanced GPs or multi-output GPs, the same substitution rule applies. If the training covariance block is, for example, :math:`\Sigma^{G}_{11}` or :math:`\Sigma^{H}_{11}` of size :math:`M \times M`, then

.. math::

    \Sigma^{G}_{11} \;\;\longrightarrow\;\; \Sigma^{G}_{11} + \sigma_n^2 I_{M}, 
    \qquad
    \Sigma^{H}_{11} \;\;\longrightarrow\;\; \Sigma^{H}_{11} + \sigma_n^2 I_{M}

All posterior and marginal-likelihood expressions remain valid under this substitution.

Directional Derivatives
^^^^^^^^^^^^^^^^^^^^^^^

JetGP fits its models in normalized inputs (each input divided by its spread in the training
data when ``normalize=True``). There, :math:`\sigma_n^2` is the noise of a function value and of
a derivative along *unit* directions. A partial derivative along a coordinate axis (DEGP) has a
unit direction. A directional derivative along a ray :math:`\mathbf{r}`, as GDDEGP, DDEGP and
the directional submodels of SDEGP and WDEGP store it (in normalized inputs a ray given in
original units becomes
:math:`\mathbf{r} = \mathbf{v} / \boldsymbol\sigma_x`), scales with its length, and so does
its noise: an observation of order :math:`a_t` along rays :math:`\mathbf{r}_t` gets

.. math::

    \sigma_n^2 \prod_t \|\mathbf{r}_t\|^{2 a_t}.

The noise then scales like the derivative, so a directional model on coordinate-axis rays is
the same model as its DEGP counterpart on the same data (GDDEGP or DDEGP as DEGP; WDEGP and
SDEGP with ``submodel_type='ddegp'`` or ``'gddegp'`` as with ``'degp'``), and changing the units of
an input does not change the model.

Heteroscedastic Noise
^^^^^^^^^^^^^^^^^^^^^

If distinct observation types have different noise levels (e.g., function values versus gradients, or different outputs), the diagonal correction is replaced with a block-diagonal noise matrix

.. math::

    N = \operatorname{diag}(\underbrace{\sigma_{n,f}^2 I_{n}}_{\text{function block}},\; 
                              \underbrace{\sigma_{n,g}^2 I_{n d}}_{\text{gradient block}},\; \ldots)

and the substitution becomes :math:`\Sigma_{11} \to \Sigma_{11} + N`.

.. _relative_nugget:

Conditioning: the relative nugget
---------------------------------

Smooth kernels and derivative observations make :math:`\Sigma_{11}` nearly singular, and
training often makes it worse: when the data carry no noise, the likelihood drives
:math:`\sigma_n` to its lower bound, and the noise no longer keeps the rows apart. In
active-learning loops on smooth test functions the condition number reached :math:`10^{19}`,
and the Cholesky factorization failed. JetGP therefore adds a small multiple of each row's own
prior variance before the noise, in DEGP, DDEGP, GDDEGP, SDEGP and WDEGP:

.. math::
    :label: eqn_relative_nugget

    \Sigma_{11} \;\;\longrightarrow\;\; \Sigma_{11} + \varepsilon \operatorname{diag}(\Sigma_{11}) + \sigma_n^2 I,
    \qquad \varepsilon = 10^{-12}

The nugget is relative because the rows of :math:`\Sigma_{11}` live on different scales: a
function value has prior variance :math:`\sigma_f^2`, a derivative's also depends on the length
scales, and both move during training. Scale every row and column by its prior standard
deviation, with :math:`D = \operatorname{diag}(\Sigma_{11})`:

.. math::

    D^{-1/2} \left(\Sigma_{11} + \varepsilon D\right) D^{-1/2} = H + \varepsilon I

:math:`H` has a unit diagonal, so its :math:`n` eigenvalues are non-negative and sum to
:math:`n`. Those of :math:`H + \varepsilon I` therefore lie between :math:`\varepsilon` and
:math:`n + \varepsilon`, and the condition number is at most

.. math::
    :label: eqn_nugget_bound

    1 + \frac{n}{\varepsilon}

for any hyperparameters, any kernel and any mix of values and derivatives. It is the condition
number of this scaled matrix that decides whether a Cholesky factorization succeeds
:footcite:`demmel1989cholesky`. In a
held-out loop with 51 rows it fell from :math:`10^{18}` to :math:`1.7 \times 10^{13}`, under the
bound of :math:`5.1 \times 10^{13}`. A fixed jitter, the same for every row, has no such bound,
and its effect depends on the scale of each row.

With the nugget, every observation carries a noise of at least :math:`\varepsilon` times its
prior variance, so a model no longer reproduces its training data exactly. Write
:math:`N = \varepsilon \operatorname{diag}(\Sigma_{11}) + \sigma_n^2 I` for the whole noise. The
residual at the training data is :math:`\mathbf{r} = N (\Sigma_{11} + N)^{-1} \mathbf{y}`, and
under the fitted model its covariance, :math:`N (\Sigma_{11} + N)^{-1} N`, is at most
:math:`N`: each residual's standard deviation is at most its own row's noise standard deviation.
For a function value that is

.. math::

    \sqrt{\varepsilon \sigma_f^2 + \sigma_n^2}

(times the standard deviation of the training values when ``normalize=True``): a millionth of
:math:`\sigma_f` when the fitted noise is at its lower bound. It grows with :math:`\sigma_f`. In
one of the unit tests, a GDDEGP on the Branin function, training makes :math:`\sigma_f` about
650 times the data's standard deviation. One noise standard deviation is then 0.04, on values
up to 222; the largest residual is 0.013, and the model's error away from its training points
is 0.16 (RMSE).

The nugget can also cost accuracy away from the training points when a model is very accurate.
On seven of the examples in this documentation we compared predictions with and without it at
the same hyperparameters. In four, the error changed by 15% or less. In the other three it rose:
by up to 1.9 times for a GDDEGP on the Branin function, by up to 7 times for a DDEGP on the same
function, and by up to 10 times for a DDEGP on a quadratic (up to 113 times for a directional
derivative that model was not trained on). Without the nugget these three had errors of at
most :math:`2 \times 10^{-4}` of the function's range, most of them below :math:`10^{-4}`;
with it they stay below :math:`2 \times 10^{-4}`. A DEGP example that was just as accurate
did not change.

Data from a deterministic simulation carry no noise, and it is tempting to fix
:math:`\sigma_n` at zero. There is no need. With the nugget in place, fitting :math:`\sigma_n`
and pinning it at its lower bound gave the same accuracy, within the run-to-run spread, in the
12 active-learning loops where we compared them, all with DEGP; three of those were on a
function the kernel fits badly. JetGP therefore has no noise-free option, and
:math:`\sigma_n` stays the last hyperparameter of every model. To pin it anyway, narrow its
bounds before training (the particle swarm needs an interval, not a point):

.. code-block:: python

    model.bounds[-1] = (-16, -15.99)   # log10 of sigma_n

The nugget is one module constant, ``jetgp.nugget.EPS``, shared by every model in the Python
process. Setting it to zero switches the nugget off and gives the same numbers as JetGP did
before it:

.. code-block:: python

    import jetgp.nugget
    jetgp.nugget.EPS = 0.0

Set it before training. A trained model keeps the factorization it was trained with, and an
active-learning ``Posterior`` built from it uses the same one, so a later change of the
constant does not reach them. Without the nugget the bound above no longer holds, and a
factorization can fail again when training drives the noise to its lower bound.

With :math:`\varepsilon = 10^{-12}`, matrices built by JetGP at deliberately near-singular
hyperparameters factorize in 48 of 48 cases with up to 4020 rows, against 15 of 48 without the
nugget: DEGP with first and with second derivatives, and GDDEGP. The bound's worst case, a
matrix of all ones, factorizes up to 8000 rows. In 24 active-learning loops on functions not
used to choose :math:`\varepsilon` (DEGP, GDDEGP and SDEGP, up to 330 rows), no factorization
failed and no condition number exceeded the bound; none failed without the nugget on those
functions either. WDEGP was checked at trained hyperparameters: none of 988 matrices failed, the
largest with 960 rows. DDEGP is covered by its tests only. Larger problems than these are
untested.

Two kernels need a remark. The rational quadratic kernel is computed with a relative rounding
error of about :math:`\alpha \times 10^{-16}`, which at large :math:`\alpha` exceeds the nugget;
this is why training searches :math:`\alpha` only up to :math:`10^{3}`. Even so, up to 0.1% of
the matrices met during training did not factorize in our runs (DEGP and WDEGP). The optimizer
rejects such a point, and none occurred at a trained optimum. With the periodic kernel (SineExp)
the nugget changes where the optimizer ends, in both directions: of 42 trainings, 9 ended with a
larger error than every training of the same case without the nugget, and 7 with a smaller one.
No matrix failed at an optimum. The lever is the search box of the kernel's periods: with the
periods capped at 10, none of 18 trainings with the nugget ended outside the range of those
without. That cap costs accuracy on another test function, so it is not a remedy. None of our
test functions is periodic, so the kernel's intended use is untested here.

References
----------

.. footbibliography::
