"""
Partitions and submodel specs for the Sliced DEGP likelihood.

The training points are split into m groups joined by a tree, and the joint
likelihood is approximated by the tree (junction-tree) factorization

    p(y) ~ prod_{edges (i, j)} p(y_i, y_j) / prod_i p(y_i)^(deg(i) - 1),

i.e. -log p(y) ~ sum_edges NLL(y_i u y_j) - sum_i (deg(i) - 1) NLL(y_i).
Each edge block gets weight +1 and each group of degree >= 2 a correction
block with weight -(deg(i) - 1). Both the function values and the derivative
observations of a block are restricted to its points.

Two built-in partitions:

* ``"balanced_kmeans"`` (default): k-means with equal group sizes (eq. 12
  sizes) in sensitivity-scaled coordinates z_k = sqrt(S_k) x_k, where
  S_k = mean(df/dx_k ** 2) (eq. 11), joined by a minimum spanning tree on the
  group centroids.
* ``"slice"``: the sample-space slicing of Cheng & Zimmermann (2024),
  eqs. 11-12: m equal slices along the coordinate with the largest S_k, joined
  as a chain. This is their 2-appendant likelihood (eq. 17), with pair blocks
  weighted +1 and interior single-slice blocks -1.

A callable can supply its own groups (and optionally the tree).
"""
import warnings

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import cdist

import jetgp.utils as utils

PARTITIONS = ("balanced_kmeans", "slice")


def partition_indices(X_train, grads, m):
    """
    Partition training sample indices into m balanced slices along the
    coordinate with the largest derivative-based sensitivity index
    (eq. 11: S_k = mean(grads[:, k]**2)). Slice sizes follow eq. 12.

    The sensitivity index is computed from the first-order gradients only
    (the first ``d`` columns of ``grads``), regardless of whether
    higher-order derivatives are also present.

    Parameters
    ----------
    X_train : ndarray of shape (N, d)
    grads   : ndarray of shape (N, n_deriv_cols)
        Derivative observations.  Only the first ``d`` columns (first-order
        coordinate gradients) are used for the sensitivity index.
    m       : int, number of slices (m >= 3 is required by the 2-appendant
              factorization so that at least one single-slice correction
              block exists).

    Returns
    -------
    slices : list of list[int] of length m
        slices[i] is the list of point indices (into X_train) in slice i.
    slice_dim : int
        Coordinate chosen for slicing (argmax of S_k).
    """
    if m < 3:
        raise ValueError(f"m must be >= 3 for 2-appendant sliced likelihood, got {m}")
    N, D = X_train.shape
    if N < m:
        raise ValueError(f"N={N} must be >= m={m}")

    # Use only first-order gradients (first D columns) for sensitivity
    first_order_grads = grads[:, :D]
    S = np.mean(first_order_grads ** 2, axis=0)
    slice_dim = int(np.argmax(S))

    sort_idx = np.argsort(X_train[:, slice_dim])
    N_floor = N // m
    N_r = N % m
    sizes = [N_floor + 1 if i < N_r else N_floor for i in range(m)]

    slices = []
    cursor = 0
    for sz in sizes:
        slices.append(sort_idx[cursor:cursor + sz].tolist())
        cursor += sz
    return slices, slice_dim


def balanced_sizes(N, m):
    """Group sizes of eq. 12: the first N % m groups get one extra point."""
    return [N // m + 1 if i < N % m else N // m for i in range(m)]


def _sensitivity(X_train, grads):
    """Derivative-based sensitivity indices S_k = mean(df/dx_k ** 2) (eq. 11),
    from the first-order gradient columns only."""
    D = X_train.shape[1]
    return np.mean(np.asarray(grads)[:, :D] ** 2, axis=0)


def _mst_edges(Z, groups):
    """Minimum spanning tree on the group centroids; edges as sorted (i, j), i < j."""
    m = len(groups)
    C = np.array([Z[g].mean(axis=0) for g in groups])
    D = cdist(C, C)
    # csgraph treats zero entries as missing edges: keep coincident centroids connected.
    D[(D == 0) & ~np.eye(m, dtype=bool)] = np.finfo(float).tiny
    T = minimum_spanning_tree(D).toarray()
    return sorted(tuple(sorted((int(i), int(j)))) for i, j in zip(*np.nonzero(T)))


def _balanced_lloyd(Z, centroids, slot_owner, max_iter):
    """Lloyd iterations whose assignment step gives each group exactly its
    capacity: points are matched to centroid "slots" (each centroid repeated by
    its group size) with linear_sum_assignment. Returns labels and inertia."""
    labels = None
    m = centroids.shape[0]
    for _ in range(max_iter):
        cost = cdist(Z, centroids[slot_owner], "sqeuclidean")
        rows, cols = linear_sum_assignment(cost)
        new = np.empty(len(Z), dtype=int)
        new[rows] = slot_owner[cols]
        if labels is not None and np.array_equal(new, labels):
            break
        labels = new
        centroids = np.array([Z[labels == c].mean(axis=0) for c in range(m)])
    return labels, float(((Z - centroids[labels]) ** 2).sum())


RESTARTS_SMALL_N = 10    # balanced k-means restarts up to LARGE_N points
LARGE_N = 2000           # above this, one restart (setup cost grows about as N^2.5)


def _default_restarts(N):
    """Restarts used by balanced_kmeans_indices when n_init is not given."""
    return RESTARTS_SMALL_N if N <= LARGE_N else 1


def balanced_kmeans_indices(X_train, grads, m, seed=0, n_init=None, max_iter=100):
    """
    Partition training points into m equal-size groups by balanced k-means in
    sensitivity-scaled coordinates, and join the groups by a minimum spanning
    tree on their centroids.

    Coordinates are scaled by sqrt(S_k), S_k = mean(df/dx_k ** 2) (eq. 11): for a
    GP with length scales l_k, E[(df/dx_k)^2] is proportional to 1 / l_k^2, so
    this approximates the kernel's own metric. Group sizes follow eq. 12, as in
    the slicing. Each restart starts from k-means++ centroids (restart r uses
    seed 1000 * seed + r) and runs Lloyd iterations with an exact
    capacity-constrained assignment; the restart with the lowest inertia is
    kept. By default 10 restarts are used up to N = 2000 points and 1 above. Groups are ordered by their mean along the most sensitive
    coordinate. In 1D the groups are contiguous intervals joined as a chain,
    as in the slicing; only which intervals get the N % m extra points can
    differ (identical when m divides N).

    Cost: each assignment step solves an N x N assignment problem; the setup
    time grows about as N^2.5 per restart. Measured on Morris 20D: 1.6 s at
    N = 1000 and 8 s at N = 2000 with 10 restarts; at N = 5000, 82 s with 10
    restarts but 9 s with 1, whose groups were within 0.5% of the best
    within-group spread. Hence one restart above N = 2000. Memory for the
    assignment is about 8 N^2 bytes (0.8 GB at N = 10000).

    Parameters
    ----------
    X_train : ndarray (N, d)
    grads   : ndarray (N, n_deriv_cols)
        Derivative observations; only the first d columns are used.
    m       : int, number of groups (>= 3)
    seed    : int, default=0
    n_init  : int, optional
        Number of restarts; default 10 for N <= 2000, else 1.
    max_iter : int, default=100

    Returns
    -------
    groups : list of list[int]
        Point indices of each group, sorted.
    edges : list of (int, int)
        The m - 1 tree edges between groups.
    """
    if m < 3:
        raise ValueError(f"m must be >= 3, got {m}")
    N = X_train.shape[0]
    if N < m:
        raise ValueError(f"N={N} must be >= m={m}")
    if n_init is None:
        n_init = _default_restarts(N)
    S = _sensitivity(X_train, grads)
    Z = np.asarray(X_train, dtype=float) * np.sqrt(S)
    slot_owner = np.repeat(np.arange(m), balanced_sizes(N, m))

    best = None
    for r in range(n_init):
        with warnings.catch_warnings():
            # Empty clusters in the unconstrained init are harmless: the
            # balanced assignment below fills every group.
            warnings.simplefilter("ignore", UserWarning)
            centroids, _ = kmeans2(Z, m, seed=1000 * seed + r, minit="++")
        labels, inertia = _balanced_lloyd(Z, centroids, slot_owner, max_iter)
        if best is None or inertia < best[0]:
            best = (inertia, labels)

    groups = [np.where(best[1] == c)[0] for c in range(m)]
    k = int(np.argmax(S))
    order = np.argsort([X_train[g, k].mean() for g in groups], kind="stable")
    groups = [sorted(groups[c].tolist()) for c in order]
    return groups, _mst_edges(Z, groups)


def _validate_partition(groups, edges, N):
    """Check that groups cover every point exactly once and edges form a spanning tree."""
    m = len(groups)
    if m < 2:
        raise ValueError(f"A partition needs at least 2 groups, got {m}")
    if any(len(g) == 0 for g in groups):
        raise ValueError("Partition groups must be non-empty")
    flat = np.concatenate([np.asarray(g, dtype=int) for g in groups])
    if len(flat) != N or not np.array_equal(np.sort(flat), np.arange(N)):
        raise ValueError(f"Partition groups must cover each of the {N} points exactly once")
    if len(edges) != m - 1:
        raise ValueError(f"A tree on {m} groups has {m - 1} edges, got {len(edges)}")
    parent = list(range(m))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, j in edges:
        if not (0 <= i < m and 0 <= j < m) or i == j:
            raise ValueError(f"Invalid edge ({i}, {j}) for {m} groups")
        ri, rj = find(i), find(j)
        if ri == rj:
            raise ValueError("Partition edges contain a cycle")
        parent[ri] = rj


def build_tree_submodels(X_train, y_vals, grads, groups, edges, n_order=1):
    """
    Build submodel specs for the tree-structured sliced likelihood.

    Edge blocks (the union of two joined groups, weight +1) come first, in edge
    order, followed by a correction block for each group of degree >= 2
    (weight -(deg - 1)), in group order. For the chain of slices this is
    exactly the 2-appendant likelihood of Cheng & Zimmermann (eq. 17).

    Returns
    -------
    submodel_data, derivative_specs_list, derivative_locations_list,
    function_locations_list, submodel_weights
    """
    D = X_train.shape[1]
    der_specs = utils.gen_OTI_indices(D, n_order)
    n_deriv_types = sum(len(group) for group in der_specs)
    y_col = np.asarray(y_vals).reshape(-1, 1)

    deg = np.zeros(len(groups), dtype=int)
    for i, j in edges:
        deg[i] += 1
        deg[j] += 1
    blocks = [(sorted(list(groups[i]) + list(groups[j])), 1.0) for i, j in edges]
    blocks += [(sorted(groups[i]), -(deg[i] - 1.0))
               for i in range(len(groups)) if deg[i] > 1]

    submodel_data = []
    derivative_specs_list = []
    derivative_locations_list = []
    function_locations_list = []
    weights = []
    for idx, w in blocks:
        grad_cols = [grads[idx, j:j + 1] for j in range(n_deriv_types)]
        submodel_data.append([y_col[idx].reshape(-1, 1)] + grad_cols)
        derivative_specs_list.append(der_specs)
        derivative_locations_list.append([idx for _ in range(n_deriv_types)])
        function_locations_list.append(idx)
        weights.append(w)
    return (submodel_data, derivative_specs_list, derivative_locations_list,
            function_locations_list, np.asarray(weights, dtype=np.float64))


def build_sliced_submodels(X_train, y_vals, grads, m, n_order=1,
                           partition="balanced_kmeans", partition_seed=0):
    """
    Partition the training points and build the submodel specs for SDEGP.

    Parameters
    ----------
    X_train : ndarray (N, d)
    y_vals  : ndarray (N,) or (N, 1)
    grads   : ndarray (N, n_deriv_types)
        All derivative observations stacked column-wise in the order
        produced by ``gen_OTI_indices(d, n_order)``.  For ``n_order=1``
        this is ``(N, d)``; for ``n_order=2`` in 2D this is ``(N, 5)``.
    m       : int, number of groups (>= 3 for the built-in partitions)
    n_order : int, default=1
        Maximum derivative order.
    partition : {"balanced_kmeans", "slice"} or callable, default="balanced_kmeans"
        ``"balanced_kmeans"``: equal-size groups in sensitivity-scaled
        coordinates joined by a minimum spanning tree (see
        ``balanced_kmeans_indices``). ``"slice"``: Cheng & Zimmermann's slices
        along the most sensitive coordinate, joined as a chain (2m - 3
        submodels). A callable ``partition(X_train, grads, m)`` returns a list
        of index groups, or a tuple ``(groups, edges)`` with the tree edges;
        without edges a minimum spanning tree in sensitivity-scaled
        coordinates is used.
    partition_seed : int, default=0
        Seed for ``"balanced_kmeans"``.

    Returns
    -------
    submodel_data : list
        Ready to pass as `y_train` to sdegp(...).
    derivative_specs_list : list
        Ready to pass as `der_indices` to sdegp(...).
    derivative_locations_list : list
    function_locations_list : list of list[int]
        Per-submodel global point indices for the function-value block.
    submodel_weights : ndarray
        +1 for edge blocks, -(deg - 1) for group correction blocks.
    slice_dim : int or None
        Coordinate used for slicing (``"slice"`` only).
    groups : list[list[int]]
        Point indices of each group (slice or cluster).
    edges : list of (int, int)
        Tree edges between groups.
    """
    N = X_train.shape[0]
    slice_dim = None
    if callable(partition):
        result = partition(X_train, grads, m)
        if isinstance(result, tuple) and len(result) == 2:
            groups, edges = result
        else:
            groups, edges = result, None
        groups = [sorted(int(i) for i in g) for g in groups]
        if edges is None:
            Z = np.asarray(X_train, dtype=float) * np.sqrt(_sensitivity(X_train, grads))
            edges = _mst_edges(Z, groups)
        edges = [tuple(sorted((int(i), int(j)))) for i, j in edges]
    elif partition == "slice":
        groups, slice_dim = partition_indices(X_train, grads, m)
        edges = [(i, i + 1) for i in range(m - 1)]
    elif partition == "balanced_kmeans":
        groups, edges = balanced_kmeans_indices(X_train, grads, m, seed=partition_seed)
    else:
        raise ValueError(
            f"partition must be one of {PARTITIONS} or a callable, got {partition!r}")
    _validate_partition(groups, edges, N)

    specs = build_tree_submodels(X_train, y_vals, grads, groups, edges, n_order=n_order)
    return specs + (slice_dim, groups, edges)
