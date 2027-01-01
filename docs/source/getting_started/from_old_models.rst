:orphan:

From DEGP, DDEGP and GDDEGP to GP
=================================

``GP`` does the work of all three older models, with less to write. If you have code for one of them, this page shows what to write
now.

**Coming from the JetGP paper?** Its examples :footcite:`Roberts2026JetGP` use the older models, because ``GP`` is newer than the
paper. The first three use DEGP, DDEGP and GDDEGP, and you can rewrite them as shown here. The fourth uses WDEGP, which ``GP``
doesn't replace: see step 5.

You can expect the same results. We ran the paper's first three examples and seven other cases with an old model and with ``GP``.
Each model was trained by itself, and the predictions differed by at most 0.001% of the spread of the function. Where the data
were exact, we told ``GP`` so with ``noise=0``: see step 5.

Step 1: One model, before and after
-----------------------------------
Here are fifteen runs of a function of two inputs, with a value and a gradient each:

.. jupyter-execute::

   import numpy as np

   def f(X):
       return np.sin(3 * X[:, 0]) * np.exp(X[:, 1])

   def gradients(X):
       return np.column_stack([3 * np.cos(3 * X[:, 0]) * np.exp(X[:, 1]), f(X)])

   X = np.random.default_rng(1).random((15, 2))
   y, G = f(X), gradients(X)
   X_new = np.array([[0.3, 0.3], [0.5, 0.5], [0.7, 0.7]])

**Before**, with DEGP:

.. code-block:: python

   from jetgp.full_degp.degp import degp

   model = degp(X, [y.reshape(-1, 1), G[:, [0]], G[:, [1]]],
                n_order=1, n_bases=2, der_indices=[[[[1, 1]], [[2, 1]]]])
   params = model.optimize_hyperparameters()
   mean, variance = model.predict(X_new, params, calc_cov=True)
   print(mean.round(5))          # [[1.05738 1.64461 1.73829]]

**Now**, with ``GP``:

.. jupyter-execute::

   from jetgp.core import GP, Data, gradient

   model = GP(X, [Data(y, noise=0), *gradient(G, noise=0)]).fit()
   p = model.predict(X_new, variance=True)
   print(p.mean.round(5))

The numbers are the same, but there is less to keep track of:

- **You say what each number is.** ``Data`` holds the values and ``gradient`` the slopes along every input. The nested lists
  of ``der_indices`` are gone, and so are ``n_order`` and ``n_bases``: ``GP`` sees them from the data.
- **Exact data say so,** with ``noise=0``. The old models took your data as nearly exact anyway; ``GP`` looks for noise unless you
  tell it there is none: see step 5.
- **Your arrays stay as they are.** Values are a plain array, with no ``reshape(-1, 1)``, and a table of gradients goes in whole.
- **The model remembers its training.** ``predict`` no longer needs ``params``.
- **Results have names:** ``p.mean``, ``p.variance`` and ``p.sd``, the standard deviation.

Step 2: What each old argument is now
-------------------------------------
Here ``e1`` and ``e2`` are the directions of the two inputs, ``e1, e2 = np.eye(2)``:

.. list-table::
   :header-rows: 1
   :widths: 48 52

   * - DEGP
     - ``GP``
   * - ``y_train[0]``, the values
     - ``Data(y)``
   * - ``[[1, 1]]`` in ``der_indices``, a slope along the first input
     - ``Data(g1, along=[e1])``
   * - ``[[1, 1]], [[2, 1]]``, the whole gradient
     - ``*gradient(G)``
   * - ``[[1, 2]]``, the second derivative along the first input
     - ``Data(h11, along=[e1, e1])``
   * - ``[[1, 1], [2, 1]]``, the mixed derivative
     - ``Data(h12, along=[e1, e2])``
   * - ``derivative_locations=[[0, 4, 9]]``
     - ``at=[0, 4, 9]`` in that ``Data``
   * - ``sigma_data``, one long list for all the data
     - ``noise=`` in each ``Data``, also a standard deviation
   * - no ``sigma_data``, because the data are exact
     - ``noise=0`` in each ``Data``
   * - ``kernel="Matern", smoothness_parameter=2``
     - ``kernel="Matern", smoothness=2``
   * - ``kernel_type="isotropic"``
     - ``isotropic=True``
   * - ``normalize=True``
     - always on; you work in your own units
   * - ``optimize_hyperparameters(n_restart_optimizer=20)``
     - ``fit(n_restart_optimizer=20)``
   * - ``params``, logarithms for normalized data
     - ``model.length_scales``, ``model.signal`` and ``model.fitted_noise``, in your units

:doc:`Your Data <your_data>` explains ``along``, ``at`` and the helpers for whole tables.

**If your code builds the old lists itself,** you don't have to rewrite that part. This loop turns them into ``Data``, and old
arrays with a single column can stay as they are. Here the lists hold the gradient at every run and the mixed derivative at three
of them:

.. jupyter-execute::

   # The old lists
   some = [0, 4, 9]
   mixed = 3 * np.cos(3 * X[some, 0]) * np.exp(X[some, 1])
   y_train = [y, G[:, 0], G[:, 1], mixed]
   der_indices = [[[[1, 1]], [[2, 1]]],
                  [[[1, 1], [2, 1]]]]
   derivative_locations = [range(15), range(15), some]

   # The same as Data
   axes = np.eye(2)
   data = [Data(y_train[0], noise=0)]
   indices = [index for order in der_indices for index in order]
   for index, at, numbers in zip(indices, derivative_locations, y_train[1:]):
       along = [axes[i - 1] for i, times in index for _ in range(times)]
       data.append(Data(numbers, along=along, at=at, noise=0))

   print(GP(X, data))

Step 3: DDEGP and GDDEGP
------------------------
The two models for slopes along other directions are now both ``along``. One direction holds for all runs, as in DDEGP. A table
with one row per run gives every run its own, as in GDDEGP:

.. jupyter-execute::

   v = np.array([1.0, 1.0]) / np.sqrt(2)               # the same direction for all runs
   V = G / np.linalg.norm(G, axis=1, keepdims=True)    # the steepest direction at each run
   slopes_v, slopes_V = G @ v, np.sum(G * V, axis=1)   # the slopes along them

**Before**, with DDEGP and with GDDEGP:

.. code-block:: python

   ddegp(X, [y.reshape(-1, 1), slopes_v.reshape(-1, 1)], n_order=1,
         rays=v.reshape(-1, 1), der_indices=[[[[1, 1]]]])      # predicts [1.05743 1.64454 1.73792]

   gddegp(X, [y.reshape(-1, 1), slopes_V.reshape(-1, 1)], n_order=1,
          rays_list=[V.T], der_indices=[[[[1, 1]]]])           # predicts [1.05737 1.64469 1.73805]

**Now**, with ``GP``:

.. jupyter-execute::

   same = GP(X, [Data(y, noise=0), Data(slopes_v, along=[v], noise=0)]).fit()
   own = GP(X, [Data(y, noise=0), Data(slopes_V, along=[V], noise=0)]).fit()
   print(same.predict(X_new).mean.round(5))
   print(own.predict(X_new).mean.round(5))

**Mind the shape.** ``rays_list`` has one column per run, ``along`` one row per run, like ``X``. So transpose an old table with
``.T``.

**You can mix them.** One model takes slopes along the inputs, along one direction and along each run's own direction, in any
combination. Here is the steepest slope at every run, and the slope along ``v`` at three of them:

.. jupyter-execute::

   mixed = GP(X, [Data(y, noise=0), Data(slopes_V, along=[V], noise=0),
                  Data(slopes_v[some], along=[v], at=some, noise=0)]).fit()
   print(mixed.predict(X_new).mean.round(5))

**The loop of step 2 works here too.** In these models, ``der_indices`` counts directions instead of inputs. So replace ``axes``
with ``rays.T`` for DDEGP, or with ``[rays.T for rays in rays_list]`` for GDDEGP.

Step 4: Predicting
------------------
Each call to ``predict`` now gives you one thing, the function or one derivative, and ``along`` says which:

.. list-table::
   :header-rows: 1
   :widths: 48 52

   * - Before
     - Now
   * - ``predict(X_new, params)``
     - ``predict(X_new).mean``
   * - ``predict(X_new, params, calc_cov=True)``
     - ``predict(X_new, variance=True)``
   * - ``return_deriv=True``
     - ``along=[e1]``, one call per derivative
   * - ``derivs_to_predict=[[[1, 2]]]``
     - ``along=[e1, e1]``
   * - ``rays_predict=[W.T]``, in GDDEGP
     - ``along=[W]``, one row per new point

With ``return_deriv=True`` you got a table: the function in the first row, and one more row for each derivative in the training
data. If your code needs that table, one line builds it. Here is the model of step 1 again:

.. jupyter-execute::

   e1, e2 = np.eye(2)
   table = np.array([model.predict(X_new, along=a).mean for a in ([], [e1], [e2])])
   print(table.round(3))

The last row repeats the first because this function equals its own slope along the second input.

**Any direction will do.** DDEGP could only predict slopes along the directions it was trained on. ``GP`` predicts them along any
direction. How good they are depends on your data, so look at their standard deviation: see :doc:`Predictions <predictions>`.

Step 5: What is different or gone
---------------------------------
**Exact data.** The old models took your data as nearly exact unless you gave ``sigma_data``. ``GP`` finds out by itself how noisy
they are. If they come from a simulation without noise, say so with ``noise=0`` on every ``Data``, ``gradient`` and ``hessian``, and
it trains as the old models did. This matters most when you have only a few runs.

**SDEGP** is now a way to train a ``GP``: ``fit(points_per_group=10)`` trains on groups of about ten neighbouring runs. If you had
``m`` groups before, write the number of runs divided by ``m``. In six tests with 60 runs, both gave the same error.

**WDEGP** has no successor. It blended the predictions of several smaller models, and in our tests SDEGP was more accurate in 34 of
38 cases.

**Kernels.** ``GP`` has the squared exponential and Matérn. We left out the rational quadratic: compared with the better of those
two, it was more accurate in 4 of 18 tests, less accurate in 3, and the same within 5% in the others. The periodic kernel,
``SineExp``, is gone as well, so ``GP`` has no kernel yet for functions that repeat.

**The covariance between new points.** ``return_full_cov=True`` is now ``covariance=True``, and the matrix is ``.covariance`` of what
``predict`` returns. You need it to draw functions from the GP, or for the variance of a mean or a difference. DDEGP didn't have it.

**Scaling.** ``GP`` always normalizes the data inside, so ``normalize=False`` is gone. Everything goes in and comes out in your units.

**The older models are still part of JetGP for now.** You need them for the paper's fourth example and for functions that repeat.
They need otilib: see :doc:`their installation <installation>`. When you run code from the paper, call ``optimize_hyperparameters()``
without arguments. The paper trains some models with ``"pso"`` or ``"jade"``, which are gone.

References
----------

.. footbibliography::
