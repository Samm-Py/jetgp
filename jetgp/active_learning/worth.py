"""
How many plain runs is one point with derivatives worth? An answer from the fitted kernel, before any derivative is bought.

For fixed hyperparameters the posterior variance depends on where and what is observed, not on the values. So designs that do
not exist yet can be compared: ``n`` points with derivatives against designs of plain function values, both spread over the
input box by Latin hypercube sampling. The worth ``k`` is the number of plain points, per point with derivatives, that reach the
same average posterior variance. If a point with its derivatives costs less than ``k`` plain runs, the derivatives pay.
"""
import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve
from scipy.stats import qmc

from jetgp.active_learning.actions import _check_bounds
from jetgp.active_learning.observations import Observations

_FLOOR = 1e-9                # average relative variance below which round-off and the nugget decide


MARGIN = 1.6                 # largest overestimate seen on real functions so far, rounded up (see ``pays``)


class DerivativeWorth:
    """
    What ``Posterior.derivative_worth`` returns.

    Attributes
    ----------
    worth : float
        Plain runs that one point with its derivatives replaces: the break-even cost of the whole point (its value included), in
        runs. NaN when it could not be resolved (see ``note``).
    sampling_range : tuple of float
        5% and 95% quantiles of ``worth`` when the random designs are resampled. **Not a confidence interval**: it leaves out the
        largest error, a fitted kernel that is wrong. Leave a margin (``pays``).
    numbers : float
        Observations per point: for well-placed plain points, the most a point can be worth.
    share : float
        ``worth / numbers``.
    n : int
        Points with derivatives in the compared designs.
    relative_error : float
        Average posterior standard deviation of those designs, as a fraction of the prior's.
    note : str
        Empty, or why ``worth`` is NaN.
    """

    def __init__(self, worth, sampling_range, numbers, n, relative_error, note=""):
        self.worth, self.sampling_range = float(worth), tuple(float(v) for v in sampling_range)
        self.numbers, self.n = float(numbers), int(n)
        self.share = self.worth / self.numbers
        self.relative_error, self.note = float(relative_error), note

    def pays(self, cost, margin=MARGIN):
        """
        Does a point that costs ``cost`` plain runs in all (its value included) beat plain runs?

        True if it does with room to spare (``cost < worth / margin``), False if not (``cost >= worth``), and None in between
        (too close to call) or when ``worth`` is unresolved. The default margin, 1.6, is just above the largest overestimate in
        twelve comparisons with measured test errors on three functions (kernels fitted on plain runs): 0.9 to 1.4 times the
        measured worth for one slope or the gradient, 0.7 and 1.55 times for all derivatives up to order 2. A provisional choice.
        """
        if margin < 1:
            raise ValueError("margin must be at least 1")
        if np.isnan(self.worth):
            return None
        return True if cost < self.worth / margin else (False if cost >= self.worth else None)

    def __repr__(self):
        if np.isnan(self.worth):
            return f"DerivativeWorth(unresolved: {self.note})"
        safe, even = max(self.worth / MARGIN - 1, 0), max(self.worth - 1, 0)
        return (f"DerivativeWorth(about {self.worth:.1f} plain runs per point, of {self.numbers:g} numbers, if the fitted kernel is right: "
                f"derivatives that cost under {safe:.1f} runs should pay, over {even:.1f} should not)")


def _value_and_gradient(X):
    return Observations.value(X) + Observations.gradient(X)


def _design(n, d, rng):
    """A Latin hypercube in the unit box: the best of 8 by the smallest distance between points."""
    best, score = None, -1.0
    for _ in range(8):
        X = qmc.LatinHypercube(d, seed=rng).random(n)
        gap = np.inf if n == 1 else np.min(np.sum((X[:, None] - X[None]) ** 2, axis=2)[~np.eye(n, dtype=bool)])
        if gap > score:
            best, score = X, gap
    return best


def _log_variance(posterior, obs, reference, prior_var):
    """log of the average relative variance left at the reference points after observing ``obs`` from scratch."""
    S = posterior.prior_cov(obs)
    scale = np.sqrt(np.diag(S))
    keep = scale > 0
    S = S + np.diag(posterior.noise(obs))
    C = posterior.prior_cov(reference, obs)
    S, C = S[np.ix_(keep, keep)] / np.outer(scale[keep], scale[keep]), C[:, keep] / scale[keep]
    for jitter in (0.0, 1e-12, 1e-10):
        try:
            factor = cho_factor(S + jitter * np.eye(len(S)), lower=True)
            break
        except LinAlgError:
            continue
    else:
        return np.log(_FLOOR)
    left = 1.0 - np.einsum('ij,ji->i', C, cho_solve(factor, C.T)) / prior_var
    return float(np.log(max(np.mean(left), _FLOOR)))


def _crossing(target, sizes, curve):
    """Size at which the (non-increasing) curve reaches ``target``, linear between sizes; NaN beyond the last."""
    curve = np.minimum.accumulate(curve)
    hit = np.flatnonzero(curve <= target)
    if len(hit) == 0:
        return np.nan
    i = int(hit[0])
    if i == 0:
        return float(sizes[0])
    return sizes[i - 1] + (sizes[i] - sizes[i - 1]) * (curve[i - 1] - target) / (curve[i - 1] - curve[i])


def derivative_worth(posterior, bounds, observe=None, n=None, n_designs=8, n_ref=128, seed=0):
    """``Posterior.derivative_worth``: see its docstring."""
    bounds = _check_bounds(bounds)
    d = posterior._adapter.d
    if len(bounds) != d:
        raise ValueError(f"bounds for {len(bounds)} inputs; the model has {d}")
    options = observe if isinstance(observe, dict) else {None: _value_and_gradient if observe is None else observe}
    if not options:
        raise ValueError("observe is an empty dict: give at least one option")
    n = d + 1 if n is None else int(n)
    if n < 1 or n_designs < 2:
        raise ValueError("n must be at least 1 and n_designs at least 2")
    lo, width = bounds[:, 0], bounds[:, 1] - bounds[:, 0]
    reference = Observations.value(lo + width * qmc.Sobol(d, seed=np.random.default_rng(seed)).random(n_ref))
    prior_var = float(posterior.prior_cov(Observations.value(lo[None]))[0, 0])

    def curve_at(size, make):
        # the designs depend on the seed and the size only, so every option meets the same ones
        rng = np.random.default_rng([seed, size])
        out = []
        for _ in range(n_designs):
            obs = make(lo + width * _design(size, d, rng))
            if not isinstance(obs, Observations):
                raise TypeError("observe must return Observations")
            out.append(_log_variance(posterior, obs, reference, prior_var))
        return np.array(out), len(obs) / size

    plain = {}

    def one(make):
        target, numbers = curve_at(n, make)
        error = float(np.exp(np.mean(target) / 2))
        if np.mean(target) <= np.log(100 * _FLOOR):
            return DerivativeWorth(np.nan, (np.nan, np.nan), numbers, n, error,
                                   "the designs already know the function to round-off; try a smaller n")
        # plain designs: sizes up to 1.5 times the numbers, stopping once they are clearly better
        sizes = []
        for size in np.unique(np.maximum(1, np.round(n * numbers * np.linspace(0.1, 1.5, 15)).astype(int))):
            size = int(size)
            if size not in plain:
                plain[size] = curve_at(size, Observations.value)[0]
            sizes.append(size)
            if len(sizes) > 1 and np.mean(plain[size]) < np.mean(target) - 0.7:
                break
        curves = np.array([plain[size] for size in sizes])
        sizes = np.array(sizes)
        worth = _crossing(np.mean(target), sizes, curves.mean(axis=1)) / n
        if np.isnan(worth):
            return DerivativeWorth(np.nan, (np.nan, np.nan), numbers, n, error,
                                   f"more than {sizes[-1] / n:.1f} plain runs per point: beyond the sizes compared")
        pick = np.random.default_rng(seed).integers(0, n_designs, (400, 2, n_designs))
        boot = np.array([_crossing(np.mean(target[a]), sizes, curves[:, b].mean(axis=1)) for a, b in pick]) / n
        return DerivativeWorth(worth, np.nanquantile(boot, [0.05, 0.95]), numbers, n, error)

    results = {name: one(make) for name, make in options.items()}
    return results if isinstance(observe, dict) else results[None]
