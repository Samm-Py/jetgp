.. image:: docs/source/_static/JetGP_logo_auto.svg
   :alt: JetGP
   :width: 460
   :align: center
   :target: https://samm-py.github.io/jetgp/

**JetGP builds Gaussian process surrogates that learn from derivatives as well as values.** If your
model can give you slopes, gradients or higher derivatives, for example from an adjoint solver or
automatic differentiation, JetGP trains on all of them together and tells you how uncertain its
predictions are. When derivatives are cheap compared with extra runs, that can give you a better
surrogate for the same budget: see `Is a Derivative Worth Its Cost? <https://samm-py.github.io/jetgp/getting_started/derivative_worth.html>`__

**Documentation:** https://samm-py.github.io/jetgp/

.. figure:: docs/source/_static/front_page_slopes.png
   :width: 100%
   :alt: Two panels with the same six training runs. With values only, the prediction misses the curve
         between the points and its uncertainty band is wide. With slopes, it follows the curve.

   The same six runs, without and with their slopes. This is an easy case, a smooth function of one
   input with exact slopes, and twelve plain runs would do about as well: slopes pay off when they
   cost less than the runs they replace.

This is the code behind the right panel:

.. code-block:: python

   import numpy as np
   from jetgp.full_degp.degp import degp

   # Six runs of a model that returns its value and its slope
   X = np.linspace(0, 4, 6).reshape(-1, 1)
   y = np.sin(3 * X) + 0.5 * X
   dy = 3 * np.cos(3 * X) + 0.5

   model = degp(X, [y, dy], n_order=1, n_bases=1,
                der_indices=[[[[1, 1]]]],                   # the first derivative along x1...
                derivative_locations=[[0, 1, 2, 3, 4, 5]])  # ...at all six points
   params = model.optimize_hyperparameters()

   X_new = np.linspace(0, 4, 400).reshape(-1, 1)
   mean, var = model.predict(X_new, params, calc_cov=True)

What JetGP can do
=================

- **Derivatives of any order**, at all of your points or only some.
- **Only the directions that matter:** a few directional derivatives instead of the whole gradient, the
  same everywhere or different at each point.
- **Large training sets:** two models train on smaller pieces, trading some accuracy for speed.
- **Choose the next run:** `score new runs and new derivatives
  <https://samm-py.github.io/jetgp/JetGP_module_examples/active_learning/index.html>`__ by how
  much uncertainty each removes for its cost.
- **Uncertainty and noisy data:** a variance with every prediction, and `known noise <https://samm-py.github.io/jetgp/JetGP_module_examples/noisy_data.html>`__
  for each value or derivative.
- **Predict derivatives too**, even along inputs whose slopes you never measured.

Which model should I use?
=========================

.. list-table::
   :header-rows: 1
   :widths: 75 25

   * - Your derivatives
     - Model
   * - Along the inputs: slopes, gradients, second derivatives, mixed terms
     - `DEGP <https://samm-py.github.io/jetgp/JetGP_module_examples/degp_getting_started.html>`__
   * - Along other directions, the same ones at every point
     - `DDEGP <https://samm-py.github.io/jetgp/JetGP_module_examples/ddegp_getting_started.html>`__
   * - Along directions that change from point to point
     - `GDDEGP <https://samm-py.github.io/jetgp/JetGP_module_examples/gddegp_getting_started.html>`__
   * - Any of these, when training gets too slow
     - `SDEGP <https://samm-py.github.io/jetgp/JetGP_module_examples/sdegp_getting_started.html>`__ first, or `WDEGP <https://samm-py.github.io/jetgp/JetGP_module_examples/wdegp_getting_started.html>`__

You don't need every derivative at every point.

Install
=======

JetGP isn't on pip yet. You clone it from GitHub and run it in a conda environment, together with otilib,
the library that does its derivative arithmetic. A setup script patches and builds otilib for you. The
`installation guide <https://samm-py.github.io/jetgp/getting_started/installation.html>`__ takes you through it step by step.

The paper
=========

JetGP is described in an open-access paper. If it helps your work, please cite it:

  S. Roberts, M. Aristizabal, J. C. Velasquez-Gonzalez, D. Y. Risk-Mora, D. Restrepo and H. Millwater,
  *JetGP: A derivative enhanced Gaussian process library*, SoftwareX 35, 102734 (2026).
  https://doi.org/10.1016/j.softx.2026.102734

The paper's examples, updated to run on today's version, have `their own page <https://samm-py.github.io/jetgp/JetGP_module_examples/paper_examples.html>`__. The
`Benchmarks page <https://samm-py.github.io/jetgp/benchmarks/index.html>`__ compares JetGP with GPyTorch and GEKPLS.
