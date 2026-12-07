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


def partition_indices(X_train, grads, m, der_indices=None, derivative_locations=None,
                      sensitivity=None):
    """
    Partition training sample indices into m balanced slices along the
    coordinate with the largest derivative-based sensitivity index
    (eq. 11: S_k = mean((df/dx_k)**2)). Slice sizes follow eq. 12.

    The sensitivity index uses the first-order derivative columns only. Without
    ``der_indices`` these are the first ``d`` columns of ``grads``; with it, the
    columns whose multi-index is a single first derivative, each averaged over
    its ``derivative_locations``. The slice coordinate is the most sensitive
    coordinate among those with first-order data.

    Parameters
    ----------
    X_train : ndarray of shape (N, d)
    grads   : ndarray of shape (N, n_deriv_cols)
        Derivative observations, one column per entry of ``der_indices``.
    m       : int, number of slices (m >= 3 is required by the 2-appendant
              factorization so that at least one single-slice correction
              block exists).
    der_indices, derivative_locations : optional
        As in ``sdegp``.
    sensitivity : ndarray (d,), optional
        S_k to use instead of computing them from ``grads``.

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

    S = (_sensitivity(X_train, grads, der_indices, derivative_locations)
         if sensitivity is None else np.asarray(sensitivity, dtype=float))
    if np.isnan(S).all():
        warnings.warn("No first-order derivatives to rank the inputs: slicing along x1; "
                      "the balanced_kmeans partition does not need them.")
    slice_dim = _most_sensitive(S)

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


def _first_order_columns(D, der_indices):
    """Column of grads holding df/dx_k for each coordinate k, or None if absent."""
    if der_indices is None:
        return list(range(D))
    cols = [None] * D
    for j, idx in enumerate(utils.flatten_der_indices(der_indices)):
        if len(idx) == 1 and idx[0][1] == 1:
            cols[idx[0][0] - 1] = j
    return cols


def _sensitivity(X_train, grads, der_indices=None, derivative_locations=None):
    """Derivative-based sensitivity indices S_k = mean(df/dx_k ** 2) (eq. 11),
    from the first-order derivative columns only, each averaged over the points
    where it is observed. NaN for coordinates without first-order data."""
    D = X_train.shape[1]
    grads = np.asarray(grads)
    S = np.full(D, np.nan)
    for k, j in enumerate(_first_order_columns(D, der_indices)):
        if j is None:
            continue
        rows = slice(None) if derivative_locations is None else derivative_locations[j]
        S[k] = np.mean(grads[rows, j] ** 2)
    return S


def directional_sensitivity(rays_by_point, grads, der_indices, correction=False):
    """
    Sensitivity indices S_k = mean(df/dx_k ** 2) from first-order directional derivatives.

    At each point the gradient is reconstructed by least squares from the directional
    derivatives observed there, g_hat = R (R^T R)^+ p (rays R, values p = R^T g): the projection
    P g of the gradient onto the span of that point's rays. S_k is the mean of g_hat_k ** 2 over
    the points with at least one such derivative. It is exact where the rays span the gradient
    (e.g. the gradient direction is one of them, or the rays span the inputs) and a lower bound
    otherwise (|P g| <= |g|).

    With ``correction=True`` each point's estimate is corrected for rays drawn independently and
    uniformly at random (a random q-dimensional span): E[(P g)_k^2] = (A + B) g_k^2 + B |g|^2
    with B = q (d - q) / (d (d - 1) (d + 2)), A + B = q / d - d B, and E|P g|^2 = (q / d) |g|^2,
    so (g_hat_k^2 - B (d / q) |g_hat|^2) / (A + B) is unbiased for g_k^2. Without the correction
    such rays keep the ranking but flatten the contrast (the B |g|^2 floor). Only valid for
    random rays: for chosen ones (gradient direction, active learning) it distorts S_k.

    Parameters
    ----------
    rays_by_point : list of ndarray (N, d)
        For each direction (basis b + 1 of der_indices), its ray at each point; NaN where none.
    grads : ndarray (N, n_der)
        Derivative values, one column per entry of der_indices (flattened); NaN where unobserved.
    der_indices : list
        Derivative multi-indices grouped as in DEGP; only first-order entries [[b, 1]] are used.
    correction : bool, default=False

    Returns
    -------
    S : ndarray (d,)
        Non-negative (negative corrected means, from noise, are set to 0); NaN if no point has
        first-order directional data.
    """
    N, d = rays_by_point[0].shape if rays_by_point else (np.shape(grads)[0], 0)
    first = [(j, idx[0][0] - 1) for j, idx in enumerate(utils.flatten_der_indices(der_indices))
             if len(idx) == 1 and idx[0][1] == 1 and idx[0][0] - 1 < len(rays_by_point)]
    total, count = np.zeros(d), 0
    for i in range(N):
        cols = [(rays_by_point[b][i], grads[i, j]) for j, b in first
                if np.isfinite(grads[i, j]) and np.all(np.isfinite(rays_by_point[b][i]))]
        if not cols:
            continue
        R = np.column_stack([r for r, _ in cols])
        p = np.array([v for _, v in cols])
        g = np.linalg.lstsq(R.T, p, rcond=None)[0]       # min-norm solution of R^T g = p
        s = g * g
        if correction:
            q = np.linalg.matrix_rank(R)
            if q < d:
                B = q * (d - q) / (d * (d - 1) * (d + 2))
                s = (s - B * (d / q) * s.sum()) / (q / d - d * B)
        total += s
        count += 1
    if count == 0:
        return np.full(d, np.nan)
    return np.maximum(total / count, 0.0)


def _scaling(S):
    """Sensitivities used to scale coordinates. A coordinate without first-order
    data (NaN) gets the mean of the known S_k ("average importance"); all ones
    if no coordinate has any.

    Chosen 2026-12-04 over the max of the known S_k and no scaling at all, with
    first derivatives removed for half the inputs (most, least or randomly
    sensitive): NRMSE / oracle (true S_k) 0.99 (worst seed 2.5x) on Morris and
    borehole, 1.03 (1.66x) held out on OTL; no scaling 1.14 and 1.08.
    """
    known = ~np.isnan(S)
    if known.all():
        return S
    if not known.any():
        return np.ones_like(S)
    return np.where(known, S, np.mean(S[known]))


def _most_sensitive(S):
    """Most sensitive coordinate among those with first-order data (0 if none)."""
    return 0 if np.isnan(S).all() else int(np.nanargmax(S))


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


def balanced_kmeans_indices(X_train, grads, m, seed=0, n_init=None, max_iter=100,
                            der_indices=None, derivative_locations=None, sensitivity=None):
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
        Derivative observations, one column per entry of ``der_indices``;
        only the first-order columns are used.
    m       : int, number of groups (>= 3)
    seed    : int, default=0
    n_init  : int, optional
        Number of restarts; default 10 for N <= 2000, else 1.
    max_iter : int, default=100
    der_indices, derivative_locations : optional
        As in ``sdegp``. A coordinate without first-order data is scaled by
        the mean of the known S_k (see ``_scaling``).
    sensitivity : ndarray (d,), optional
        S_k to use instead of computing them from ``grads`` (NaN where unknown;
        all NaN means no scaling).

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
    S = (_sensitivity(X_train, grads, der_indices, derivative_locations)
         if sensitivity is None else np.asarray(sensitivity, dtype=float))
    Z = np.asarray(X_train, dtype=float) * np.sqrt(_scaling(S))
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
    k = _most_sensitive(S)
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


def validate_derivatives(X_train, grads, n_order, der_indices=None, derivative_locations=None,
                         n_bases=None):
    """
    Check the derivative specification of an SDEGP and return it normalized.

    Parameters
    ----------
    X_train : ndarray (N, d)
    grads   : ndarray (N, n_der)
        One column per entry of ``der_indices`` (flattened), in order.
    n_order : int
        Maximum derivative order; every entry of ``der_indices`` must be within it.
    der_indices : list, optional
        Derivative multi-indices grouped as in DEGP, e.g. ``[[[[1, 1]], [[2, 1]]]]``
        for df/dx1 and df/dx2. Default: every derivative up to ``n_order``
        (``gen_OTI_indices(n_bases, n_order)``).
    derivative_locations : list of list[int], optional
        Training points where each derivative is observed. Default: all points.
    n_bases : int, optional
        Number of directions the multi-indices refer to: the d coordinates (default) or,
        for directional derivatives, the number of ray directions.

    Returns
    -------
    der_indices : list
    derivative_locations : list of sorted list[int], or None for all points
    grads : ndarray (N, n_der)
    """
    N = X_train.shape[0]
    D = X_train.shape[1] if n_bases is None else int(n_bases)
    if n_order == 0:
        # function values only (a plain GP), as DEGP with n_order=0
        if der_indices is not None and len(utils.flatten_der_indices(der_indices)) > 0:
            raise ValueError("n_order=0 takes no derivatives; der_indices must be None or []")
        if derivative_locations:
            raise ValueError("n_order=0 takes no derivatives; derivative_locations must be None or []")
        if grads is not None and np.size(grads) > 0:
            raise ValueError("n_order=0 takes no derivatives; pass grads=None")
        return [], None, np.zeros((N, 0))
    if der_indices is None:
        der_indices = utils.gen_OTI_indices(D, n_order)
    flat = utils.flatten_der_indices(der_indices)
    if len(flat) == 0:
        raise ValueError("der_indices must contain at least one derivative (or use n_order=0)")
    seen = set()
    for idx in flat:
        if (len(idx) == 0 or any(len(t) != 2 for t in idx)
                or any(not (1 <= int(t[0]) <= D) or int(t[1]) < 1 for t in idx)):
            raise ValueError(
                f"Invalid derivative multi-index {idx}: expected [[dim, power], ...] "
                f"with 1 <= dim <= {D} and power >= 1")
        order = sum(int(t[1]) for t in idx)
        if order > n_order:
            raise ValueError(f"Derivative {idx} has order {order} > n_order={n_order}")
        key = tuple(sorted((int(t[0]), int(t[1])) for t in idx))
        if key in seen:
            raise ValueError(f"Derivative {idx} appears more than once in der_indices")
        seen.add(key)

    grads = np.asarray(grads, dtype=float)
    if grads.ndim == 1 and len(flat) == 1:
        grads = grads.reshape(-1, 1)
    if grads.shape != (N, len(flat)):
        raise ValueError(
            f"grads must have shape (N, n_der) = ({N}, {len(flat)}): one column per "
            f"derivative in der_indices, in order; got {grads.shape}")

    if derivative_locations is None:
        if not np.all(np.isfinite(grads)):
            raise ValueError(
                "grads contains non-finite values; pass derivative_locations to "
                "mark where each derivative is observed")
        return der_indices, None, grads
    if len(derivative_locations) != len(flat):
        raise ValueError(
            f"derivative_locations needs one list per derivative in der_indices "
            f"({len(flat)}), got {len(derivative_locations)}")
    locs = []
    for j, loc in enumerate(derivative_locations):
        loc = sorted(int(i) for i in loc)
        if len(loc) == 0:
            raise ValueError(f"derivative_locations[{j}] is empty; drop that derivative instead")
        if loc[0] < 0 or loc[-1] >= N or len(set(loc)) != len(loc):
            raise ValueError(
                f"derivative_locations[{j}] must hold distinct point indices in [0, {N})")
        if not np.all(np.isfinite(grads[loc, j])):
            raise ValueError(
                f"grads[:, {j}] has non-finite values at points listed in "
                f"derivative_locations[{j}]")
        locs.append(loc)
    return der_indices, locs, grads


def build_tree_submodels(X_train, y_vals, grads, groups, edges, n_order=1,
                         der_indices=None, derivative_locations=None):
    """
    Build submodel specs for the tree-structured sliced likelihood.

    Edge blocks (the union of two joined groups, weight +1) come first, in edge
    order, followed by a correction block for each group of degree >= 2
    (weight -(deg - 1)), in group order. For the chain of slices this is
    exactly the 2-appendant likelihood of Cheng & Zimmermann (eq. 17).

    Each block holds the function values at its points and, for each
    derivative, the observations at those of its points listed in
    ``derivative_locations`` (all of its points by default).

    Returns
    -------
    submodel_data, derivative_specs_list, derivative_locations_list,
    function_locations_list, submodel_weights
    """
    D = X_train.shape[1]
    der_specs = utils.gen_OTI_indices(D, n_order) if der_indices is None else der_indices
    n_deriv_types = sum(len(group) for group in der_specs)
    y_col = np.asarray(y_vals).reshape(-1, 1)
    loc_sets = (None if derivative_locations is None
                else [set(int(i) for i in loc) for loc in derivative_locations])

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
        if loc_sets is None:
            locs = [idx for _ in range(n_deriv_types)]
        else:
            locs = [[p for p in idx if p in loc_set] for loc_set in loc_sets]
        grad_cols = [grads[loc, j:j + 1] for j, loc in enumerate(locs)]
        submodel_data.append([y_col[idx].reshape(-1, 1)] + grad_cols)
        derivative_specs_list.append(der_specs)
        derivative_locations_list.append(locs)
        function_locations_list.append(idx)
        weights.append(w)
    return (submodel_data, derivative_specs_list, derivative_locations_list,
            function_locations_list, np.asarray(weights, dtype=np.float64))


def build_sliced_submodels(X_train, y_vals, grads, m, n_order=1,
                           partition="balanced_kmeans", partition_seed=0,
                           der_indices=None, derivative_locations=None, n_directions=None,
                           sensitivity=None):
    """
    Partition the training points and build the submodel specs for SDEGP.

    Parameters
    ----------
    X_train : ndarray (N, d)
    y_vals  : ndarray (N,) or (N, 1)
    grads   : ndarray (N, n_deriv_types)
        Derivative observations stacked column-wise, one column per entry of
        ``der_indices`` (flattened), in order. By default every derivative up
        to ``n_order`` in the order of ``gen_OTI_indices(d, n_order)``: for
        ``n_order=1`` this is ``(N, d)``; for ``n_order=2`` in 2D, ``(N, 5)``.
        Entries at points not listed in ``derivative_locations`` are ignored.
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
    der_indices : list, optional
        Derivative multi-indices, grouped as in DEGP. Default: all up to n_order.
    derivative_locations : list of list[int], optional
        Training points where each derivative is observed. Default: all points.
    n_directions : int, optional
        For directional derivatives (SDEGP ``'ddegp'``: global rays; ``'gddegp'``:
        rays per point): the number of directions ``der_indices`` refer to, and
        ``grads`` holds directional derivatives. These do not give the coordinate
        sensitivities (unless the rays span the inputs), so ``"balanced_kmeans"``
        and the tree for a callable without edges use unscaled coordinates, and
        ``"slice"`` (which needs the most sensitive coordinate) is not available, unless
        ``sensitivity`` is given.
    sensitivity : ndarray (d,), optional
        S_k to use for every partition instead of those computed from coordinate
        derivatives (NaN where unknown; all NaN means no scaling, and no ``"slice"``).

    Returns
    -------
    submodel_data : list
        Training data of each submodel, in DEGP's list form.
    derivative_specs_list : list
        ``der_indices`` of each submodel.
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
    der_indices, derivative_locations, grads = validate_derivatives(
        X_train, grads, n_order, der_indices, derivative_locations, n_bases=n_directions)
    custom = dict(der_indices=der_indices, derivative_locations=derivative_locations)
    # Sensitivities: given, or unknown for directional data (no scaling, decided 2026-12-07),
    # or None: computed from the coordinate derivatives by each partition.
    if sensitivity is not None:
        S_given = np.asarray(sensitivity, dtype=float)
    elif n_directions is not None:
        S_given = np.full(X_train.shape[1], np.nan)
    else:
        S_given = None
    slice_dim = None
    if callable(partition):
        result = partition(X_train, grads, m)
        if isinstance(result, tuple) and len(result) == 2:
            groups, edges = result
        else:
            groups, edges = result, None
        groups = [sorted(int(i) for i in g) for g in groups]
        if edges is None:
            S = S_given if S_given is not None else _sensitivity(X_train, grads, **custom)
            Z = np.asarray(X_train, dtype=float) * np.sqrt(_scaling(S))
            edges = _mst_edges(Z, groups)
        edges = [tuple(sorted((int(i), int(j)))) for i, j in edges]
    elif partition == "slice":
        if S_given is not None and np.isnan(S_given).all():
            raise ValueError(
                "partition='slice' cuts along the most sensitive coordinate, and there are no "
                "coordinate sensitivities (directional derivatives without an estimate, or "
                "partition_scaling='none'); use 'balanced_kmeans', a callable, or for directional "
                "data partition_scaling='projection'")
        groups, slice_dim = partition_indices(X_train, grads, m, sensitivity=S_given, **custom)
        edges = [(i, i + 1) for i in range(m - 1)]
    elif partition == "balanced_kmeans":
        groups, edges = balanced_kmeans_indices(X_train, grads, m, seed=partition_seed,
                                                sensitivity=S_given, **custom)
    else:
        raise ValueError(
            f"partition must be one of {PARTITIONS} or a callable, got {partition!r}")
    _validate_partition(groups, edges, N)

    specs = build_tree_submodels(X_train, y_vals, grads, groups, edges, n_order=n_order,
                                 **custom)
    return specs + (slice_dim, groups, edges)
