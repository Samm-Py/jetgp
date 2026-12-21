import warnings

import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc  # For quasi-random sequences


def lbfgs_smart(func, lb, ub, **kwargs):
    """
    Multistart L-BFGS-B: one bounded descent from each starting point, the lowest end returned.
    See :func:`lbfgs` for the options.
    """
    x0 = kwargs.pop("x0", None)
    n_restarts = kwargs.pop("n_restart_optimizer", 10)
    strategy = kwargs.pop("strategy", "lhs")
    seed = kwargs.pop("seed", 42)
    start_noise = kwargs.pop("start_noise", None)
    maxiter = kwargs.pop("maxiter", 200)
    ftol = kwargs.pop("ftol", 1e-8)
    gtol = kwargs.pop("gtol", 1e-8)
    debug = kwargs.pop("debug", False)
    disp = kwargs.pop("disp", False)
    func_and_grad = kwargs.pop("func_and_grad", None)  # callable returning (f, g) — preferred
    grad_func = kwargs.pop("grad_func", None)           # fallback: separate gradient callable

    if kwargs:
        warnings.warn(
            f"lbfgs does not know the option(s) {', '.join(sorted(kwargs))} and ignores them. Its options are "
            f"listed in help(jetgp.hyperparameter_optimizers.lbfgs); to use another optimizer's options, name "
            f"that optimizer (for example optimizer='pso').", UserWarning, stacklevel=3)

    lb = np.array(lb, dtype=float)
    ub = np.array(ub, dtype=float)
    ndim = len(lb)

    best_x = None
    best_val = np.inf
    
    # Pre-generate starting points based on strategy
    if strategy == 'lhs':
        sampler = qmc.LatinHypercube(d=ndim, seed=seed)
        samples = sampler.random(n=n_restarts)
        starting_points = qmc.scale(samples, lb, ub)
    elif strategy == 'sobol':
        sampler = qmc.Sobol(d=ndim, seed=seed)
        samples = sampler.random(n=n_restarts)
        starting_points = qmc.scale(samples, lb, ub)
    else:
        starting_points = None  # Generate on-the-fly
    
    for i in range(n_restarts):
        # Determine starting point
        if x0 is not None and i == 0:
            x_init = np.array(x0)
        elif starting_points is not None:
            x_init = starting_points[i]
        else:  # random
            x_init = np.random.uniform(lb, ub)

        if start_noise is not None and not (x0 is not None and i == 0):
            # The generated starts only: a caller's x0 is used as given.
            x_init[-1] = np.clip(start_noise, lb[-1], ub[-1])
        
        # Run optimization
        opts = {"maxiter": maxiter, "ftol": ftol, "gtol": gtol, "disp": disp}
        if callable(func_and_grad):
            # Single call returns (f, g) — one Cholesky per step
            res = minimize(func_and_grad, x_init, method="L-BFGS-B", jac=True,
                           bounds=list(zip(lb, ub)), options=opts)
        elif callable(grad_func):
            # Separate calls — two Cholesky per step (kept for back-compat)
            def _fg(x): return func(x), grad_func(x)
            res = minimize(_fg, x_init, method="L-BFGS-B", jac=True,
                           bounds=list(zip(lb, ub)), options=opts)
        else:
            res = minimize(func, x_init, method="L-BFGS-B",
                           bounds=list(zip(lb, ub)), options=opts)
        
        # Update best
        if res.fun < best_val:
            best_val = res.fun
            best_x = res.x
        
        if debug:
            print(f"[L-BFGS-B {strategy}] Restart {i+1}/{n_restarts} | "
                  f"f={res.fun:.6e} | best={best_val:.6e} | ")
    
    
    return best_x, best_val



# =============================================================================
# Unified interface
# =============================================================================

def lbfgs(func, lb, ub, **kwargs):
    """
    Multistart L-BFGS-B: one bounded descent from each starting point, the lowest end returned.

    Parameters
    ----------
    func : callable
        Function to minimize.
    lb, ub : array-like
        Lower and upper bounds.
    kwargs : dict
        - n_restart_optimizer : number of starting points (default=10)
        - x0 : the first starting point, used exactly as given (default: generated like the others)
        - strategy : how the starting points are drawn, 'lhs' (Latin hypercube, the default) or 'sobol'
          (Sobol sequence); any other name draws them uniformly from numpy's global random state
        - seed : seed of the 'lhs' and 'sobol' points (default=42); None draws new points at every call
        - start_noise : value given to the last coordinate of every generated starting point, moved to
          the nearest bound if it lies outside them (default=None: the points as drawn). In JetGP's
          models the last hyperparameter is log10 of the noise standard deviation.
        - func_and_grad : callable returning (value, gradient) in one call; the models pass their own
        - grad_func : callable returning the gradient, if func_and_grad is not given
        - maxiter (200), ftol (1e-8), gtol (1e-8), disp : L-BFGS-B options
        - debug : print the result of every descent (default=False)

    An option not in this list is ignored with a warning.
    """
    strategy = kwargs.get("strategy", "lhs")
    

    return lbfgs_smart(func, lb, ub, **kwargs)



# =============================================================================
# Example usage and comparison
# =============================================================================
