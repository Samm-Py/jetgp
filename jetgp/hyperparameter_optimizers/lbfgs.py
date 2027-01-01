import warnings

import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc  # For quasi-random sequences


def _remembering(fun, returns_gradient):
    """
    fun, wrapped so that every value it returns is kept, and the dict of those values (keyed by the point's bytes).
    """
    values = {}

    def wrapped(x):
        out = fun(x)
        values[np.asarray(x, dtype=float).tobytes()] = float(out[0] if returns_gradient else out)
        return out

    return wrapped, values


def _same_valley(a, b, radius, noise_last):
    """Whether two ends differ by at most radius in every coordinate (the noise, if it is the last one, left out)."""
    gap = np.abs(a - b)
    return bool((gap[:-1] if noise_last else gap).max(initial=0.0) <= radius)


def _valleys(ends, radius, noise_last):
    """The lowest end (value, point) of every valley, lowest first."""
    found = []
    for end in sorted(ends, key=lambda e: e[0]):
        if not any(_same_valley(end[1], other[1], radius, noise_last) for other in found):
            found.append(end)
    return found


def lbfgs_smart(func, lb, ub, **kwargs):
    """
    Multistart L-BFGS-B: bounded descents from several starting points, the lowest end returned.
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
    rough_iterations = kwargs.pop("rough_iterations", None)
    rough_func_and_grad = kwargs.pop("rough_func_and_grad", None)
    agree = kwargs.pop("agree", 6)
    valley_radius = kwargs.pop("valley_radius", 0.3)

    if kwargs:
        warnings.warn(
            f"lbfgs does not know the option(s) {', '.join(sorted(kwargs))} and ignores them. Its options are "
            f"listed in help(jetgp.hyperparameter_optimizers.lbfgs).", UserWarning, stacklevel=3)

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

    if callable(func_and_grad):
        objective, has_gradient = func_and_grad, True       # one call returns (f, g): one Cholesky per step
    elif callable(grad_func):
        # Separate calls: two Cholesky per step (kept for back-compat)
        def objective(x): return func(x), grad_func(x)
        has_gradient = True
    else:
        objective, has_gradient = func, False

    def descend(x_init, iterations, objective=objective, has_gradient=has_gradient):
        """One descent: the value at its end point, and the end point."""
        fun, values = _remembering(objective, has_gradient)
        res = minimize(fun, x_init, method="L-BFGS-B", jac=True if has_gradient else None,
                       bounds=list(zip(lb, ub)),
                       options={"maxiter": iterations, "ftol": ftol, "gtol": gtol,
                                **({"disp": disp} if disp else {})})        # SciPy 1.18 no longer knows it, and warns
        # The value at the end point, as it was computed during the descent. After a line search that ends
        # abnormally, res.fun can belong to another point than res.x.
        end_val = values.get(np.asarray(res.x, dtype=float).tobytes())
        if end_val is None:
            out = objective(res.x)
            end_val = float(out[0] if has_gradient else out)
        return end_val, res.x

    noise_last = start_noise is not None
    rough = bool(rough_iterations) and n_restarts > 1       # a single start is simply descended to its end
    ends = []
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

        if not rough:
            ends.append(descend(x_init, maxiter))
        elif callable(rough_func_and_grad):
            ends.append(descend(x_init, rough_iterations, rough_func_and_grad, True))
        else:
            ends.append(descend(x_init, rough_iterations))

        if debug:
            print(f"[L-BFGS-B {strategy}] {'Rough start' if rough else 'Restart'} {i+1}/{n_restarts} | "
                  f"f={ends[-1][0]:.6e} | best={min(e[0] for e in ends):.6e} | ")

        if rough:
            low = min(ends, key=lambda e: e[0])[1]
            if sum(_same_valley(x, low, valley_radius, noise_last) for _, x in ends) >= agree:
                break

    if rough:
        # One full descent of the function itself from the lowest rough end of every valley
        found = _valleys(ends, valley_radius, noise_last)
        ends = []
        for i, (_, x) in enumerate(found):
            x = x.copy()
            if noise_last and callable(rough_func_and_grad):
                # The noise fitted to the cheaper function is not this one's. Where it is so small that this one is
                # flat in it, the descent stalls: it is raised. A larger one is kept: it belongs to the valley, and
                # from a small one the descent can end in another, where the noise counts as part of the function.
                x[-1] = np.clip(max(start_noise, x[-1]), lb[-1], ub[-1])
            ends.append(descend(x, maxiter))
            if debug:
                print(f"[L-BFGS-B {strategy}] Valley {i+1}/{len(found)} | f={ends[-1][0]:.6e} | "
                      f"best={min(e[0] for e in ends):.6e} | ")

    for end_val, x in ends:
        if end_val < best_val:
            best_val, best_x = end_val, x

    return best_x, best_val



# =============================================================================
# Unified interface
# =============================================================================

def lbfgs(func, lb, ub, **kwargs):
    """
    Multistart L-BFGS-B: bounded descents from several starting points, the lowest end returned, with the
    value of ``func`` computed there.

    By default every start is descended to its end. With ``rough_iterations``, the search has two stages: every start gets a short, rough descent, which shows the valley it leads to, and one full descent
    follows from the lowest rough end of every valley found. No more starts are launched once ``agree`` rough
    descents share the lowest one's valley. The rough descents can use a cheaper function (``rough_func_and_grad``).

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
        - start_noise : value given to the last coordinate of every generated starting point, and of the starts of
          the full descents that follow rough ones on ``rough_func_and_grad``, moved to the nearest bound if it lies outside them (default=None: the points as drawn). In JetGP's
          models the last hyperparameter is log10 of the noise standard deviation.
        - func_and_grad : callable returning (value, gradient) in one call; the models pass their own
        - grad_func : callable returning the gradient, if func_and_grad is not given
        - rough_iterations : iterations of a rough descent (default=None: one stage, every start descended to its
          end). A single starting point is always descended to its end.
        - rough_func_and_grad : callable returning (value, gradient) of a cheaper function with its valleys in about
          the same places, for the rough descents (default=None: the function itself)
        - agree : rough descents that must share the lowest one's valley to stop launching starts (default=6)
        - valley_radius : two ends share a valley when every coordinate differs by at most this much (default=0.3);
          the last coordinate is left out if ``start_noise`` is given
        - maxiter (200), ftol (1e-8), gtol (1e-8), disp : L-BFGS-B options (maxiter: of a full descent)
        - debug : print the result of every descent (default=False)

    An option not in this list is ignored with a warning.
    """
    strategy = kwargs.get("strategy", "lhs")
    

    return lbfgs_smart(func, lb, ub, **kwargs)



# =============================================================================
# Example usage and comparison
# =============================================================================
