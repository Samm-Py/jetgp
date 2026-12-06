"""Test helper: DEGP-style ``y_train`` lists for SDEGP from a padded derivative array."""
import numpy as np


def as_list(y, G=None, locs=None):
    """[y, then one column of G per derivative, taken at its locations (every point by default)]."""
    y = np.asarray(y, dtype=float).reshape(-1, 1)
    if G is None:
        return [y]
    G = np.asarray(G, dtype=float).reshape(len(y), -1)
    if locs is None:
        locs = [range(len(y))] * G.shape[1]
    return [y] + [G[np.asarray(list(loc), dtype=int), j].reshape(-1, 1) for j, loc in enumerate(locs)]
