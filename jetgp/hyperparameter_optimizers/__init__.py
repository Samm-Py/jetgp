from .lbfgs import lbfgs

__all__ = ["lbfgs", "get_optimizer", "model_options"]

# Optimizers by name
OPTIMIZERS = {
    "lbfgs": lbfgs,
}

# Removed on 2026-12-21; the last commit that has them is tagged archive/optimizers
REMOVED = ("pso", "jade", "adam", "rprop", "powell", "cobyla")


def get_optimizer(optimizer):
    """
    The function that ``optimizer`` stands for: a name in ``OPTIMIZERS``, or a callable
    ``optimizer(func, lb, ub, **kwargs)`` returning the best point and its value, which is returned as given.
    """
    if not isinstance(optimizer, str):
        return optimizer
    if optimizer in REMOVED:
        raise ValueError(
            f"The optimizer '{optimizer}' was removed from JetGP. Call optimize_hyperparameters() without it and "
            f"without its options to use the default, multistart L-BFGS. The git tag archive/optimizers has the old code.")
    if optimizer not in OPTIMIZERS:
        raise ValueError(f"Unknown optimizer '{optimizer}'. Available: {list(OPTIMIZERS)}, or a callable.")
    return OPTIMIZERS[optimizer]


# Where the models' default optimizer (lbfgs) starts the noise: log10 of its standard deviation at every
# generated starting point. The likelihood is flat in a very small noise, so a descent that starts there
# cannot move it; -3.5 is near the upper end of the search range, (-16, -3).
START_NOISE = -3.5

def model_options(model, nll_and_grad, options):
    """
    ``options`` of ``lbfgs`` completed with the defaults of JetGP's models: the model's own value and gradient, and the
    noise started at ``START_NOISE``. If the caller asks for the two-stage search (``rough_iterations``), its rough
    descents use the model's sparse twin (:func:`jetgp.sdegp.twin.sparse_twin`), or the model itself without one.
    """
    options = dict(options)
    own = "func_and_grad" not in options and "grad_func" not in options
    if own:
        options["func_and_grad"] = nll_and_grad
    options.setdefault("start_noise", START_NOISE)
    if (own and options.get("rough_iterations") and options.get("n_restart_optimizer", 10) > 1
            and "rough_func_and_grad" not in options):
        from jetgp.sdegp.twin import rough_objective
        options["rough_func_and_grad"] = rough_objective(model)
    return options
