from .lbfgs import lbfgs

__all__ = ["lbfgs", "get_optimizer"]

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
