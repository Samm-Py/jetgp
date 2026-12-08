Active Learning
===============

MSE and IMSE scores for any observations of a trained model: values, partial derivatives of any
order and directional derivatives, alone or in bundles. Theory: :doc:`/theory/variance_acquisition`;
example: :doc:`/JetGP_module_examples/active_learning/scoring_mse_imse`.

Supported models: DEGP, and SDEGP with ``submodel_type='degp'``.

.. automodule:: jetgp.active_learning

Observations
------------

.. autoclass:: jetgp.active_learning.Observations
    :members: value, partial, gradient, hessian, directional, components, d, orders

.. autofunction:: jetgp.active_learning.observations.alpha_from_spec

.. autofunction:: jetgp.active_learning.observations.spec_from_alpha

Posterior and reference points
------------------------------

.. autoclass:: jetgp.active_learning.Posterior
    :members: cov, prior_cov, var, noise, mse, reference

.. autoclass:: jetgp.active_learning.Reference
    :members: imse, imse_reduction, imse_reductions

Adapters
--------

.. automodule:: jetgp.active_learning.adapters
    :members: PredictAdapter, adapter_for
