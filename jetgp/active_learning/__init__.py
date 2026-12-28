"""
Active-learning machinery for JetGP models: MSE and IMSE scores for any observations.

Observations are values, partial derivatives of any order and directional derivatives, alone or
combined into bundles (``Observations``), including what one automatic-differentiation run
returns (``Observations.jet``, ``Observations.main_terms``). ``Posterior`` gives their posterior covariances and
the MSE criterion; ``Posterior.reference`` gives the IMSE criterion over reference points. Both
choose the best direction for a directional derivative (``best_direction``: a closed form at
first order, a numerical search at higher orders, or the best of a finite set). The
package provides scores, not a loop: which observations to consider, what they cost and when to
retrain the hyperparameters stay with the caller.

Supported models: DEGP and GDDEGP, and SDEGP with ``submodel_type='degp'`` or ``'gddegp'``.
"""
from jetgp.active_learning.actions import Action, ActionResult
from jetgp.active_learning.observations import Observations
from jetgp.active_learning.posterior import Posterior, Reference
from jetgp.active_learning.selection import Selection
from jetgp.active_learning.worth import DerivativeWorth

__all__ = ["Action", "ActionResult", "DerivativeWorth", "Observations", "Posterior", "Reference", "Selection"]
