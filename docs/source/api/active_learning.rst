Active Learning
===============

MSE and IMSE scores for any observations of a trained model: values, partial derivatives of any
order and directional derivatives, alone or in bundles. Theory: :doc:`/theory/variance_acquisition`;
examples: :doc:`/JetGP_module_examples/active_learning/scoring_mse_imse`,
:doc:`/JetGP_module_examples/active_learning/choosing_directions`,
:doc:`/JetGP_module_examples/active_learning/active_learning_loop`.

Supported models: DEGP and GDDEGP, and SDEGP with ``submodel_type='degp'`` or ``'gddegp'``.
``Posterior.add`` (rebuild the model with new observations at their values) supports all of
them.

.. automodule:: jetgp.active_learning

Observations
------------

.. autoclass:: jetgp.active_learning.Observations
    :members: value, partial, gradient, hessian, directional, jet, main_terms, components, d,
              orders

.. autofunction:: jetgp.active_learning.observations.alpha_from_spec

.. autofunction:: jetgp.active_learning.observations.spec_from_alpha

Posterior and reference points
------------------------------

.. autoclass:: jetgp.active_learning.Posterior
    :members: cov, prior_cov, var, noise, mse, best_direction, best_directions, reference,
              condition, add, conditioned_on, derivative_worth

.. autoclass:: jetgp.active_learning.Reference
    :members: imse, imse_reduction, imse_reductions, best_direction, best_directions,
              best_action, select_greedy

.. autoclass:: jetgp.active_learning.Selection
    :members: fraction

What a derivative is worth
--------------------------

.. autoclass:: jetgp.active_learning.DerivativeWorth
    :members: pays

Actions and costs
-----------------

.. autoclass:: jetgp.active_learning.Action
    :members: best_directional

.. autoclass:: jetgp.active_learning.ActionResult

Directions
----------

.. automodule:: jetgp.active_learning.directions
    :members: order_alphas, direction_coefficients, condition, best_direction

Adapters
--------

.. automodule:: jetgp.active_learning.adapters
    :members: PredictAdapter, GDDEGPAdapter, adapter_for
