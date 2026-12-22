"""
The sparse twin of a DEGP, DDEGP or GDDEGP: an SDEGP on the same data, whose likelihood is cheap on large training sets.
The two-stage search (option ``rough_iterations``) uses it to find out where its starting points lead.
"""
import contextlib
import io

import numpy as np

# Training points per group of the twin
GROUP_SIZE = 3


def sparse_twin(model):
    """
    An SDEGP with the data, kernel and hyperparameter bounds of ``model``, in groups of about ``GROUP_SIZE`` points.

    Returns None where there is none: for any model but DEGP, DDEGP and GDDEGP, for fewer than three training
    points, and where SDEGP does not take the model's data or searches other bounds.
    """
    from jetgp.full_ddegp.ddegp import ddegp
    from jetgp.full_degp.degp import degp
    from jetgp.full_gddegp.gddegp import gddegp
    from jetgp.sdegp.sdegp import sdegp

    kind = next((c.__name__ for c in (degp, ddegp, gddegp) if isinstance(model, c)), None)
    if kind is None or len(model.x_train_input) < 3:
        return None
    n = len(model.x_train_input)
    y = [np.asarray(v, dtype=float).reshape(-1, 1) for v in model.y_train_input]
    options = dict(normalize=model.normalize, sigma_data=model.sigma_data_input, kernel=model.kernel,
                   kernel_type=model.kernel_type, normalization=getattr(model, "normalization_input", None),
                   smoothness_parameter=model.smoothness_parameter_input)
    order = model.n_order if model.flattened_der_indices else 0
    if order > 0:
        options.update(der_indices=model.der_indices,
                       derivative_locations=[list(locations) for locations in model.derivative_locations])
        if kind == "ddegp":
            options.update(submodel_type="ddegp", rays=model.rays_input)
        elif kind == "gddegp":
            options.update(submodel_type="gddegp", rays_list=model.rays_list_input)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            twin = sdegp(np.asarray(model.x_train_input, dtype=float), y, order, max(3, round(n / GROUP_SIZE)), **options)
    except ValueError:                      # data that SDEGP refuses
        return None
    mine, its = np.array(model.bounds, dtype=float), np.array(twin.bounds, dtype=float)
    return twin if mine.shape == its.shape and np.allclose(mine, its) else None


def rough_objective(model):
    """
    ``f(x) -> (value, gradient)`` of the negative log marginal likelihood of ``model``'s sparse twin, or None without one.
    """
    twin = sparse_twin(model)
    if twin is None:
        return None
    return lambda x: twin.optimizer.nll_and_grad(x)       # holds the twin: its optimizer refers to it weakly
