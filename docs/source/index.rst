#####
JetGP
#####

**JetGP builds Gaussian process surrogates that learn from derivatives as well as values.** If your
model can give you slopes, gradients or higher derivatives, for example from an adjoint solver or
automatic differentiation, JetGP trains on all of them together and tells you how uncertain its
predictions are. When derivatives are cheap compared with extra runs, that can give you a better
surrogate for the same budget: see :doc:`Is a Derivative Worth Its Cost?
</getting_started/derivative_worth>`

.. figure:: /_static/front_page_slopes.png
   :width: 100%
   :align: center
   :alt: Two panels with the same six training runs. With values only, the prediction misses the curve
         between the points and its uncertainty band is wide. With slopes, it follows the curve.

   The same six runs, without and with their slopes. From six values alone, the GP can't tell how
   smooth the function is, so between the points it drifts back to the average. The slopes show it,
   and the prediction follows the curve closely. This is an easy case, a smooth function of one input
   with exact slopes, and twelve plain runs would do about as well: slopes pay off when they cost less
   than the runs they replace.

This is the code behind the right panel:

.. jupyter-execute::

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

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: Derivatives of any order

      Slopes, gradients, second derivatives, mixed terms and beyond, at all of your points or only
      some: see the :doc:`DEGP examples </JetGP_module_examples/degp_getting_started>`.

   .. grid-item-card:: Only the directions that matter

      Use a few directional derivatives instead of the whole gradient: the same directions everywhere
      (:doc:`DDEGP </JetGP_module_examples/ddegp_getting_started>`), or different ones at each point
      (:doc:`GDDEGP </JetGP_module_examples/gddegp_getting_started>`).

   .. grid-item-card:: Large training sets

      Derivatives make training slow as the data grows.
      :doc:`SDEGP </JetGP_module_examples/sdegp_getting_started>` and
      :doc:`WDEGP </JetGP_module_examples/wdegp_getting_started>` train on smaller blocks, trading some
      accuracy for speed.

   .. grid-item-card:: Choose the next run

      :doc:`Score new runs and new derivatives </JetGP_module_examples/active_learning/index>` by how
      much uncertainty each removes for its cost, and find the :doc:`best direction
      </JetGP_module_examples/active_learning/choosing_directions>` for a derivative.

   .. grid-item-card:: Uncertainty and noisy data

      Get a variance with :doc:`every prediction </getting_started/making_predictions>`. If you know how
      noisy each value or derivative is, :doc:`pass it in </JetGP_module_examples/noisy_data>`.

   .. grid-item-card:: Predict derivatives too

      Ask for :doc:`slopes at new points </getting_started/making_predictions>`, even along inputs whose
      slopes you never measured.

All five models take squared-exponential, Matérn, rational quadratic and periodic
:doc:`kernels </JetGP_module_examples/degp_kernel_comparison>`.

Which model should I use?
=========================

Start from the derivatives you have:

.. list-table::
   :header-rows: 1
   :widths: 80 20

   * - Your derivatives
     - Model
   * - Along the inputs: slopes, gradients, second derivatives, mixed terms
     - :doc:`DEGP </JetGP_module_examples/degp_getting_started>`
   * - Along other directions, the same ones at every point
     - :doc:`DDEGP </JetGP_module_examples/ddegp_getting_started>`
   * - Along directions that change from point to point
     - :doc:`GDDEGP </JetGP_module_examples/gddegp_getting_started>`

You don't need every derivative at every point.

For large training sets
-----------------------

If training gets too slow, use a model that trains on smaller pieces. Both of these take any of the
derivatives above: along the inputs, along the same directions at every point, or along directions that
change from point to point. Here too, you don't need every derivative at every point.

- :doc:`SDEGP </JetGP_module_examples/sdegp_getting_started>` trains on small groups of nearby points and
  predicts with the full model. We suggest trying this one first.
- :doc:`WDEGP </JetGP_module_examples/wdegp_getting_started>` splits the derivatives among smaller models
  and can blend their predictions. In our tests, SDEGP was usually more accurate.

Install
=======

JetGP isn't on pip yet. You clone it from GitHub and run it in a conda environment, together with otilib,
the library that does its derivative arithmetic. A setup script patches and builds otilib for you. The
:doc:`installation guide </getting_started/installation>` takes you through it step by step.

Benchmarks
==========

We compared JetGP with two other libraries that learn from gradients: GPyTorch and SMT's GEKPLS. On three
test functions with 6, 8 and 20 inputs, and with the same training points for everyone, JetGP's DEGP had
the lowest error in all nine cases. The :doc:`Benchmarks page </benchmarks/index>` has the full results,
with training times and the settings we used.

The paper
=========

JetGP is described in an open-access paper: Roberts et al., `JetGP: A derivative enhanced Gaussian process
library <https://doi.org/10.1016/j.softx.2026.102734>`_, SoftwareX 35, 102734 (2026). If JetGP helps your
work, please cite it. The paper's examples, updated to run on today's version, have :doc:`their own page
</JetGP_module_examples/paper_examples>`.

.. dropdown:: BibTeX entry

   .. code-block:: bibtex

      @article{Roberts2026JetGP,
        title   = {{JetGP}: A derivative enhanced {Gaussian} process library},
        author  = {Roberts, Samuel and Aristizabal, Mauricio and Velasquez-Gonzalez, Juan C.
                   and Risk-Mora, David Yamil and Restrepo, David and Millwater, Harry},
        journal = {SoftwareX},
        volume  = {35},
        pages   = {102734},
        year    = {2026},
        doi     = {10.1016/j.softx.2026.102734}
      }

.. JetGP theory
.. toctree::
   :hidden:
   :maxdepth: 3

   theory/index

.. JetGP API
.. toctree::
   :hidden:
   :maxdepth: 2

   api/index

.. Getting Started with JetGP
.. toctree::
   :hidden:
   :maxdepth: 2

   getting_started/index

.. JetGP Module Examples
.. toctree::
   :hidden:
   :maxdepth: 2

   JetGP_module_examples/index

.. JetGP Numerical examples
.. toctree::
   :hidden:
   :maxdepth: 2

   numerical_examples/index

.. Benchmarks
.. toctree::
   :hidden:
   :maxdepth: 2

   benchmarks/index

.. Help & Reference
.. toctree::
   :hidden:
   :maxdepth: 2

   help_and_reference/index


.. Coverage
.. toctree::
   :hidden:
   :maxdepth: 2

   coverage/coverage
