"""
Training on small groups of points instead of all the data at once (the sliced likelihood of Cheng & Zimmermann, 2024, with the groups JetGP's SDEGP made).

The points are split into groups of neighbours, joined by a tree. The likelihood of all the data is replaced by

    the sum over the tree's links of the likelihood of the two groups together,  minus  (links of a group - 1) times the likelihood of each group alone,

all of it small matrices. Only training uses it; predictions use all the data.
"""
import warnings

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import cdist

from jetgp.core.likelihood import Evaluation

RESTARTS, MANY_PLACES = 10, 1000        # of the k-means; above so many places only one (the time grows about as places^2.5, and one is within 0.5% of the best)


def _importance(lines, spread):
    """
    The mean square of the slope along each input, per spread of that input, from the slopes measured along the axes. An input without any counts as average;
    all are 1 if that says nothing.
    """
    inputs = len(spread)
    square = np.full(inputs, np.nan)
    for i in range(inputs):
        found = []
        for line in lines:
            if len(line.along) == 1:
                v = np.broadcast_to(line.along[0], (len(line.y), inputs))
                axis = (v[:, i] != 0) & (np.count_nonzero(v, axis=1) == 1)
                found.append((line.y[axis] / v[axis, i] * spread[i]) ** 2)
        found = np.concatenate(found) if found else np.zeros(0)
        if found.size:
            square[i] = found.mean()
    known = np.isfinite(square)
    return np.where(known, square, square[known].mean()) if square[known].any() else np.ones(inputs)      # none known, or all of them 0


def _equal_kmeans(Z, sizes, seed):
    """K-means whose groups have exactly the given sizes: points are assigned to places, as many per centre as its group has. Labels and inertia."""
    count, places = len(sizes), np.repeat(np.arange(len(sizes)), sizes)
    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.simplefilter("ignore", UserWarning)    # an empty first group is harmless: the assignment fills it
        centres, _ = kmeans2(Z, count, seed=seed, minit="++")
    labels = None
    for _ in range(100):
        rows, columns = linear_sum_assignment(cdist(Z, centres[places], "sqeuclidean"))
        new = np.empty(len(Z), dtype=int)
        new[rows] = places[columns]
        if labels is not None and np.array_equal(new, labels):
            break
        labels, centres = new, np.array([Z[new == c].mean(axis=0) for c in range(count)])
    return labels, ((Z - centres[labels]) ** 2).sum()


def places(X):
    """The different points, in their order, and the place of every point: one that is given again stays in one group with the first."""
    _, first, which = np.unique(X, axis=0, return_index=True, return_inverse=True)
    rank = np.empty(len(first), dtype=int)
    rank[np.argsort(first)] = np.arange(len(first))
    return X[np.sort(first)], rank[np.ravel(which)]


def split(X, lines, count):
    """
    ``count`` groups with (almost) the same number of different points, close to each other, and the links of a tree that joins them.

    Close in the inputs that matter: they are weighed by how strongly the function changes along them (``_importance``).
    """
    P, place = places(X)
    spread, n = P.std(axis=0), len(P)
    Z = P / spread * np.sqrt(_importance(lines, spread))
    sizes = [n // count + (i < n % count) for i in range(count)]
    labels, _ = min((_equal_kmeans(Z, sizes, r) for r in range(RESTARTS if n <= MANY_PLACES else 1)), key=lambda found: found[1])
    groups = [np.flatnonzero(labels[place] == c) for c in range(count)]
    centres = np.array([Z[labels == c].mean(axis=0) for c in range(count)])
    distance = cdist(centres, centres)
    distance[(distance == 0) & ~np.eye(count, dtype=bool)] = np.finfo(float).tiny       # 0 would mean no link
    return groups, sorted(tuple(sorted((int(i), int(j)))) for i, j in zip(*np.nonzero(minimum_spanning_tree(distance).toarray())))


def blocks(groups, links):
    """(weight, points) of every small likelihood in the sum."""
    degree = np.bincount(np.ravel(links), minlength=len(groups))
    return ([(1.0, np.sort(np.concatenate([groups[i], groups[j]]))) for i, j in links]
            + [(1.0 - degree[i], g) for i, g in enumerate(groups) if degree[i] > 1])


def lines_at(lines, points, count):
    """What was measured at some of the ``count`` points, which become points 0, 1, ... there."""
    new = np.full(count, -1)
    new[points] = np.arange(len(points))
    out = []
    for line in lines:
        here = new[line.at] >= 0
        out.append(line._replace(y=line.y[here], along=[v if v.ndim == 1 else v[here] for v in line.along], at=new[line.at[here]], noise=line.noise[here]))
    return out


class GroupedLikelihood:
    """The sum, with the interface of :class:`jetgp.core.likelihood.Likelihood`. It fails where one of the small likelihoods does."""

    def __init__(self, weighted):
        self._weighted = weighted                       # (weight, Likelihood)

    def add(self, weight, likelihood):
        self._weighted.append((weight, likelihood))

    def evaluate(self, x, gradient=True):
        value, slope = 0.0, 0.0
        for weight, likelihood in self._weighted:
            e = likelihood.evaluate(x, gradient)
            if e.failed:
                return e
            value += weight * e.value
            slope = slope + weight * e.gradient if gradient else None
        return Evaluation(value, slope, False)

    def close(self):
        for _, likelihood in self._weighted:
            likelihood.close()
