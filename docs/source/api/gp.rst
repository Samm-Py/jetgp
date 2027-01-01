:orphan:

GP
==

Everything you need comes from one place:

.. code-block:: python

   from jetgp.core import GP, Data, gradient, hessian, main_terms

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - To
     - write
   * - say what you measured
     - ``Data(values)``, ``Data(slopes, along=[v])``, ``*gradient(G)``, ``*hessian(H)``
   * - build and train a model
     - ``model = GP(X, [...]).fit()``
   * - see what it found
     - ``print(model)``
   * - predict, with the standard deviation
     - ``p = model.predict(X_new, variance=True)``, then ``p.mean`` and ``p.sd``
   * - predict a slope
     - ``model.predict(X_new, along=[v])``
   * - give it more data
     - ``model = model.add(X_more, [...])``
   * - keep it for another day
     - ``model.save(path)``, then ``model = GP.load(path)``

:doc:`Your Data </getting_started/your_data>` and :doc:`Predictions </getting_started/predictions>` show them at work.

The model
---------

.. autoclass:: jetgp.core.GP

   .. automethod:: fit
   .. automethod:: predict
   .. automethod:: add
   .. automethod:: save
   .. automethod:: load

.. autoclass:: jetgp.core.gp.Prediction
   :members: sd

The data
--------

.. autoclass:: jetgp.core.Data

.. autofunction:: jetgp.core.gradient

.. autofunction:: jetgp.core.hessian

.. autofunction:: jetgp.core.main_terms

Options of ``fit``
------------------
Besides ``points_per_group``, ``fit`` takes the options of the search for the best settings. You rarely need more than the first two:

.. list-table::
   :header-rows: 1
   :widths: 27 13 60

   * - Option
     - Default
     - What it does
   * - ``n_restart_optimizer``
     - 10
     - the number of starting points; the best end is kept
   * - ``rough_iterations``
     - none
     - for bigger problems, try 20: every start first gets a short, cheap search of so many steps, and only the best ends a full one
   * - ``agree``
     - 6
     - with ``rough_iterations``: no more new starts once so many have led to the same best place
   * - ``x0``
     - none
     - the first starting point; ``model.hyperparameters`` goes on from the present settings
   * - ``seed``
     - 42
     - for the random starting points; with ``None`` they are new every time
   * - ``maxiter``
     - 200
     - the most steps of one full search
   * - ``debug``
     - ``False``
     - print the result of every search

The others are listed under :doc:`Hyperparameter Optimizers <hyperparameter_optimizers>`.
