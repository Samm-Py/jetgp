"""
Sliced Derivative-Enhanced Gaussian Process (SDEGP)
====================================================

Generalizes Sliced GE-Kriging (SGE-Kriging) from Cheng & Zimmermann (2024).
Training points are partitioned into m groups joined by a tree, and the
likelihood used for training is approximated as a signed sum of block
log-likelihoods: +1 for each pair of joined groups, -(deg - 1) for each group
(the tree factorization; for the paper's chain of slices this is eq. 20).

The partition is chosen with ``partition``: balanced k-means (default), the
paper's coordinate slicing, or a user callable; see ``sliced_partition.py``.
The blocks hold coordinate derivatives (``submodel_type='degp'``, default),
directional derivatives along global rays (``'ddegp'``), or along rays that differ
from point to point (``'gddegp'``).
"""

import numpy as np
from jetgp.threads import blas_limited
import jetgp.utils as utils
from jetgp.kernel_funcs.kernel_funcs import KernelFactory, get_oti_module


class _DifferenceRange:
    """
    Stand-in for one input's global (n x n) differences in SDEGP's kernel factory.

    The factory reads only the range of the real parts (bounds for ``normalize=False``),
    which is ``x.max() - x.min()``: the same floats the dense differences hold, since
    rounding is monotone. The full OTI differences are built only when used.
    """

    def __init__(self, x_col):
        lo, hi = float(np.min(x_col)), float(np.max(x_col))
        self._min, self._max = lo - hi, hi - lo

    @property
    def real(self):
        return self

    def min(self):
        return self._min

    def max(self):
        return self._max


def _check_rays(submodel_type, rays, rays_list, dim):
    """
    Check submodel_type, rays ('ddegp') and rays_list ('gddegp'); return (rays, rays_list) as
    float arrays, None where unused.
    """
    valid = ("degp", "ddegp", "gddegp")
    if submodel_type not in valid:
        raise ValueError(f"submodel_type must be one of {valid}, got {submodel_type!r}")
    if rays is not None and submodel_type != "ddegp":
        raise ValueError("rays is only used with submodel_type='ddegp'")
    if rays_list is not None and submodel_type != "gddegp":
        raise ValueError("rays_list is only used with submodel_type='gddegp'")
    if submodel_type == "ddegp":
        if rays is None:
            raise ValueError(
                "submodel_type='ddegp' needs rays: an array of shape (d, n_rays), one direction "
                "per column")
        rays = np.asarray(rays, dtype=float)
        if rays.ndim != 2 or rays.shape[0] != dim or rays.shape[1] < 1:
            raise ValueError(f"rays must have shape (d, n_rays) = ({dim}, n_rays), got {rays.shape}")
        if not np.all(np.isfinite(rays)):
            raise ValueError("rays must be finite")
        return rays, None
    if submodel_type == "gddegp":
        if rays_list is None or not isinstance(rays_list, (list, tuple)) or len(rays_list) == 0:
            raise ValueError(
                "submodel_type='gddegp' needs rays_list, as in GDDEGP: rays_list[i] of shape "
                "(d, len(derivative_locations[i])) holds the direction of derivative i at each "
                "of its points, in the order of derivative_locations[i]")
        out = []
        for i, r in enumerate(rays_list):
            r = np.asarray(r, dtype=float)
            if r.ndim != 2 or r.shape[0] != dim:
                raise ValueError(f"rays_list[{i}] must have shape (d, n_points) = ({dim}, ...), "
                                 f"got {r.shape}")
            if not np.all(np.isfinite(r)):
                raise ValueError(f"rays_list[{i}] must be finite")
            out.append(r)
        return None, out
    return None, None


def _rays_by_point(rays_list, n_points, n_flat, derivative_locations):
    """
    rays_list in GDDEGP's form (rays_list[i] at the points of derivative_locations[i], in that
    order) as one (n_points, d) array per entry, NaN where derivative i is unobserved.
    """
    if len(rays_list) > n_flat:
        raise ValueError(f"rays_list has {len(rays_list)} entries but der_indices only "
                         f"{n_flat} derivatives")
    locs = derivative_locations if derivative_locations is not None else [range(n_points)] * n_flat
    out = []
    for i, r in enumerate(rays_list):
        loc = np.asarray(list(locs[i]), dtype=int)
        if r.shape[1] != len(loc):
            raise ValueError(f"rays_list[{i}] has {r.shape[1]} columns but derivative_locations[{i}] "
                             f"lists {len(loc)} points")
        R = np.full((n_points, r.shape[0]), np.nan)
        R[loc] = r.T
        out.append(R)
    return out


PARTITION_SCALINGS = ("auto", "none", "projection", "random_directions")


def _partition_sensitivity(scaling, submodel_type, grads, der_indices, rays, rays_by_point, n_points,
                           dim):
    """
    S_k for the partition from partition_scaling, or None for "auto" (coordinate derivatives
    for 'degp', no scaling for directional data). See sliced_partition.directional_sensitivity.
    """
    if scaling not in PARTITION_SCALINGS:
        raise ValueError(f"partition_scaling must be one of {PARTITION_SCALINGS}, got {scaling!r}")
    if scaling == "auto":
        return None
    if scaling == "none":
        return np.full(dim, np.nan)
    if submodel_type == "degp":
        raise ValueError(
            f"partition_scaling={scaling!r} is for directional derivatives (submodel_type='ddegp' "
            f"or 'gddegp'); 'degp' ranks the inputs by its coordinate derivatives ('auto')")
    if scaling == "random_directions" and submodel_type != "gddegp":
        raise ValueError(
            "partition_scaling='random_directions' assumes rays drawn independently at random at "
            "each point (submodel_type='gddegp'); for global rays use 'projection'")
    if grads is None:          # no derivatives (n_order=0)
        return np.full(dim, np.nan)
    from jetgp.sdegp.sliced_partition import directional_sensitivity
    if submodel_type == "ddegp":
        rays_by_point = [np.tile(rays[:, b], (n_points, 1)) for b in range(rays.shape[1])]
    return directional_sensitivity(rays_by_point, grads, der_indices,
                                   correction=(scaling == "random_directions"))


def _derivative_array(y_train, n_points, n_bases, n_order, der_indices, derivative_locations):
    """
    Function values and the padded derivative array from DEGP's list form.

    ``y_train`` is ``[function values, one array per derivative in der_indices
    (flattened), holding its values at derivative_locations]``. Returns the function
    values (n_points,) and an (n_points, n_der) array with NaN where a derivative
    is not observed (None for ``n_order=0``), the layout the partition code uses.
    Shapes and indices are checked here; ``validate_derivatives`` checks the rest.
    """
    if not isinstance(y_train, (list, tuple)):
        raise TypeError(
            "SDEGP takes y_train as a list, like DEGP: [function values, then one array "
            "per derivative in der_indices holding its values at derivative_locations]. "
            "The padded grads array is no longer accepted; for a first-order model, "
            "sdegp(x_train, [y] + [grads[:, k] for k in range(d)], n_order=1, m=m).")
    if len(y_train) == 0:
        raise ValueError("y_train is empty; it needs at least the function values")
    y_vals = np.asarray(y_train[0], dtype=float).ravel()
    if len(y_vals) != n_points:
        raise ValueError(
            f"y_train[0] must hold the function value at every training point "
            f"({n_points}), got {len(y_vals)}")
    if n_order == 0:
        if len(y_train) != 1:
            raise ValueError("n_order=0 takes no derivatives; y_train must be [y]")
        return y_vals, None
    flat = utils.flatten_der_indices(
        der_indices if der_indices is not None else utils.gen_OTI_indices(n_bases, n_order))
    if len(y_train) != 1 + len(flat):
        raise ValueError(
            f"y_train needs 1 + {len(flat)} arrays: the function values, then one per "
            f"derivative in der_indices; got {len(y_train)}")
    locs = (derivative_locations if derivative_locations is not None
            else [range(n_points)] * len(flat))
    if len(locs) != len(flat):
        raise ValueError(
            f"derivative_locations needs one list per derivative in der_indices "
            f"({len(flat)}), got {len(locs)}")
    grads = np.full((n_points, len(flat)), np.nan)
    for j, loc in enumerate(locs):
        loc = np.asarray(list(loc), dtype=int)
        vals = np.asarray(y_train[j + 1], dtype=float).ravel()
        if len(vals) != len(loc):
            raise ValueError(
                f"y_train[{j + 1}] has {len(vals)} values but derivative_locations[{j}] "
                f"lists {len(loc)} points")
        if len(loc) and (loc.min() < 0 or loc.max() >= n_points):
            raise ValueError(
                f"derivative_locations[{j}] must hold distinct point indices in [0, {n_points})")
        if not np.all(np.isfinite(vals)):
            raise ValueError(
                f"y_train[{j + 1}] has non-finite values; list only the points where "
                f"that derivative is observed in derivative_locations[{j}]")
        grads[loc, j] = vals
    return y_vals, grads


class sdegp:
    """
    Sliced Derivative-Enhanced Gaussian Process (SDEGP) regression model.

    Generalizes the sliced GE-Kriging (SGE-Kriging) method of
    Cheng & Zimmermann (2024). Training points are partitioned into *m*
    groups joined by a tree; hyperparameters are trained on a signed sum of
    block log-likelihoods (+1 for each pair of joined groups, -(deg - 1) for
    each group). Prediction always uses the full model (DEGP, DDEGP for
    ``submodel_type='ddegp'``, or GDDEGP for ``'gddegp'``).

    Parameters
    ----------
    x_train : ndarray of shape (n_samples, n_features)
        Input training points.
    y_train : list of ndarray
        Training observations in DEGP's list form: the function values at every
        training point (shape (n_samples,) or (n_samples, 1)), then one array per
        derivative in ``der_indices`` (flattened, in order) holding its values at
        the points in the matching ``derivative_locations`` list (every point by
        default). By default ``der_indices`` holds every derivative up to
        ``n_order``, so for ``n_order=1`` this is
        ``[y, df/dx1, ..., df/dxd]``; with ``submodel_type='ddegp'`` it is
        ``[y, D_r1 f, ..., D_rq f]``, the derivatives along the columns of ``rays``;
        with ``'gddegp'``, entry i + 1 holds each point's derivative along its own
        ray in ``rays_list[i]``.
    n_order : int
        Maximum derivative order (typically 1). ``n_order=0`` uses function
        values only (a plain GP trained on the sliced likelihood), as in DEGP;
        ``y_train = [y]``.
    m : int
        Number of groups (must be >= 3 for the built-in partitions).
    normalize : bool, default=True
        If True, normalizes the input and output data.
    sigma_data : ndarray, optional
        Known noise standard deviation of each observation, in DEGP's order:
        the function value at every training point, then each derivative in
        ``der_indices`` at its ``derivative_locations`` (every point by
        default), in the order given there. Added (squared) to the diagonal of
        every block's covariance, on top of the trained noise, and used by
        prediction. Scaled like the observations when ``normalize=True``.
    kernel : str, default='SE'
        Type of kernel to use: 'SE', 'RQ', 'Matern', or 'SineExp'.
    kernel_type : str, default='anisotropic'
        Whether kernel is 'anisotropic' or 'isotropic'.
    smoothness_parameter : int, optional
        Smoothness p of the Matern kernel (nu = p + 1/2); default 1. Must be at least
        ``n_order``: the process has derivatives up to order p only (``ValueError``
        otherwise).
    partition : {"balanced_kmeans", "slice"} or callable, default="balanced_kmeans"
        How training points are grouped:

        - ``"balanced_kmeans"``: equal-size groups (eq. 12 sizes) by k-means
          in sensitivity-scaled coordinates sqrt(S_k) x_k, joined by a
          minimum spanning tree. Produces m - 1 pair blocks plus one
          correction block per group of degree >= 2.
        - ``"slice"``: Cheng & Zimmermann's m slices along the coordinate with
          the largest sensitivity index, joined as a chain (2m - 3 submodels).
          Not available for ``submodel_type='ddegp'`` or ``'gddegp'`` (see Notes).
        - callable ``partition(x_train, grads, m)`` returning a list of index
          groups, or ``(groups, edges)`` with the tree edges. ``grads`` is the
          derivative data as an (n_samples, n_der) array, one column per
          derivative in ``der_indices``, with NaN where a derivative is not
          observed.
    partition_seed : int, default=0
        Seed for the balanced k-means restarts (results are deterministic).
    partition_scaling : {"auto", "none", "projection", "random_directions"}, default="auto"
        Sensitivities S_k that scale the coordinates for balanced k-means (and choose
        the ``"slice"`` coordinate); the values used are kept in ``partition_sensitivity``:

        - ``"auto"``: from the coordinate derivatives for ``'degp'``; no scaling for
          ``'ddegp'`` and ``'gddegp'``.
        - ``"none"``: no scaling, for any ``submodel_type`` (no ``"slice"``).
        - ``"projection"`` (``'ddegp'``, ``'gddegp'``): from the least-squares
          gradient at each point, given its directional derivatives. Exact where a
          point's rays span its gradient (e.g. the gradient direction is one of them,
          or the rays span the inputs); a lower bound otherwise.
        - ``"random_directions"`` (``'gddegp'``): ``"projection"`` corrected for rays
          drawn independently and uniformly at random at each point. Wrong for rays
          chosen otherwise (gradient direction, active learning).
    normalization : dict, optional
        Fixed normalization statistics ``{"mu_x": (d,), "sigma_x": (d,), "mu_y": float,
        "sigma_y": float}`` to use instead of the training data's global statistics
        (``normalize=True``; ``submodel_type='degp'`` or ``'gddegp'``), as in DEGP:
        ``sdegp(..., normalization=old.normalization)`` keeps the units of ``old``.
    der_indices : list, optional
        Derivative multi-indices, grouped as in DEGP: e.g.
        ``[[[[1, 1]], [[3, 1]]], [[[1, 2]]]]`` for df/dx1, df/dx3 and
        d2f/dx1^2. With ``submodel_type='ddegp'`` the indices refer to the
        columns of ``rays``, as in DDEGP: ``[[1, 1]]`` is the derivative along
        the first ray; with ``'gddegp'`` to the entries of ``rays_list``, as in
        GDDEGP. Default: every derivative up to ``n_order``
        (``utils.gen_OTI_indices(n, n_order)``, n = n_features, n_rays for
        ``'ddegp'``, or len(rays_list) for ``'gddegp'``).
    derivative_locations : list of list of int, optional
        For each derivative in ``der_indices``, the training points where it
        is observed, as in DEGP. Default: all points.
    submodel_type : {"degp", "ddegp", "gddegp"}, default="degp"
        Derivative data of the blocks: ``"degp"`` coordinate derivatives,
        ``"ddegp"`` directional derivatives along global rays, as in DDEGP,
        ``"gddegp"`` along rays given per point, as in GDDEGP (needs
        ``n_order >= 1``).
    rays : ndarray of shape (n_features, n_rays), optional
        Directions of the derivatives for ``submodel_type='ddegp'`` (one per
        column, in input units), shared by every training point.
    rays_list : list of ndarray, optional
        Directions for ``submodel_type='gddegp'``, as in GDDEGP:
        ``rays_list[i]`` has shape (n_features, len(derivative_locations[i]))
        and holds the ray of derivative i at each of its points, in the order
        of ``derivative_locations[i]`` (input units). Ray type t is placed at the
        points of ``derivative_locations[t - 1]``, so every derivative along it must
        be listed at a subset of those points (else ValueError).

    Notes
    -----
    The partitions rank coordinates by S_k = mean((df/dx_k)^2), using each
    first-order derivative at the points where it is observed. Coordinates
    without first-order data count as average importance (the mean of the
    known S_k) in balanced k-means; ``"slice"`` cuts along the most sensitive
    coordinate that has first-order data. Function values are needed at
    every training point.

    With ``submodel_type='ddegp'`` or ``'gddegp'``, derivatives along rays do not
    identify the S_k in general, so by default balanced k-means and the tree for a
    callable without edges use unscaled coordinates (see ``partition_scaling``).

    With ``'gddegp'`` each block is a full GDDEGP model on its points
    (``block_models``), built from the data normalized by the global statistics.
    """

    def __init__(
        self,
        x_train,
        y_train,
        n_order,
        m,
        normalize=True,
        sigma_data=None,
        kernel="SE",
        kernel_type="anisotropic",
        smoothness_parameter=None,
        partition="balanced_kmeans",
        partition_seed=0,
        der_indices=None,
        derivative_locations=None,
        submodel_type="degp",
        rays=None,
        rays_list=None,
        partition_scaling="auto",
        normalization=None,
    ):
        from jetgp.sdegp.sliced_partition import build_sliced_submodels

        rays, rays_list = _check_rays(submodel_type, rays, rays_list, np.shape(x_train)[1])
        if normalization is not None:
            if not normalize:
                raise ValueError("normalization needs normalize=True")
            if submodel_type == 'ddegp':
                raise ValueError("normalization is supported for submodel_type='degp' and "
                                 "'gddegp' so far")
        self._normalization_stats = (None if normalization is None else
                                     utils.normalization_arrays(normalization,
                                                                np.shape(x_train)[1]))
        if submodel_type == 'gddegp' and n_order == 0:
            raise ValueError("submodel_type='gddegp' needs derivatives (n_order >= 1); for "
                             "function values only use submodel_type='degp'")
        # Directions the derivative indices refer to: the coordinates, the rays ('ddegp'), or
        # the entries of rays_list ('gddegp', one ray per point each)
        if submodel_type == 'ddegp':
            n_bases = rays.shape[1]
        elif submodel_type == 'gddegp':
            n_bases = len(rays_list)
        else:
            n_bases = np.shape(x_train)[1]

        # Build submodel structures from raw data (the partition works on a padded array)
        y_vals, grads = _derivative_array(y_train, len(x_train), n_bases, n_order,
                                          der_indices, derivative_locations)
        der_all = (der_indices if der_indices is not None or n_order == 0
                   else utils.gen_OTI_indices(n_bases, n_order))
        if submodel_type == 'gddegp' and derivative_locations is not None:
            # On the global points, before the blocks (whose own check would report local ones)
            from jetgp.full_gddegp.gddegp import check_ray_locations
            check_ray_locations(utils.flatten_der_indices(der_all), derivative_locations,
                                len(rays_list))
        rays_by_point = (_rays_by_point(rays_list, len(x_train), len(utils.flatten_der_indices(der_all)),
                                        derivative_locations)
                         if submodel_type == 'gddegp' else None)
        sensitivity = _partition_sensitivity(partition_scaling, submodel_type, grads, der_all, rays,
                                             rays_by_point, len(x_train), np.shape(x_train)[1])
        (
            submodel_data,
            der_specs_list,
            der_locs_list,
            func_locs_list,
            weights,
            slice_dim,
            slices,
            partition_edges,
        ) = build_sliced_submodels(x_train, y_vals, grads, m, n_order=n_order,
                                   partition=partition, partition_seed=partition_seed,
                                   der_indices=der_indices,
                                   derivative_locations=derivative_locations,
                                   n_directions=None if submodel_type == 'degp' else n_bases,
                                   sensitivity=sensitivity)

        # Store partition metadata (slices holds the groups for every partition)
        self.m = m
        self.partition = partition
        self.partition_seed = partition_seed
        self.partition_scaling = partition_scaling
        self.partition_sensitivity = sensitivity  # S_k the partition used; None for "auto"
        self.slices = slices
        self.slice_dim = slice_dim
        self.partition_edges = partition_edges

        self._derivative_locations_input = derivative_locations

        # Store basic parameters
        self.x_train = x_train
        self.y_train = submodel_data
        self.n_order = n_order
        self.n_bases = n_bases
        self.der_indices = der_specs_list
        self.derivative_locations = der_locs_list
        self.function_locations = [list(fl) for fl in func_locs_list]
        self.submodel_weights = weights
        self.submodel_type = submodel_type
        self.rays = rays
        self.rays_list = rays_list
        # 'gddegp': each rays_list entry as an (N, d) array by point (NaN where unobserved)
        self._rays_by_point = rays_by_point
        self.normalize = normalize
        self.kernel = kernel
        self.kernel_type = kernel_type
        self.smoothness_parameter = smoothness_parameter

        # 'gddegp' blocks are GDDEGP models: two OTI bases per derivative, as GDDEGP sizes them
        self.oti = (get_oti_module(2 * len(utils.flatten_der_indices(der_specs_list[0])), n_order)
                    if submodel_type == 'gddegp' else get_oti_module(self.n_bases, n_order))

        self.num_points = len(x_train)
        self.dim = x_train.shape[1]
        self.num_submodels = len(submodel_data)

        # Store original input for reference
        self.y_train_input = [yt.copy() if hasattr(yt, 'copy') else yt
                              for yt in submodel_data]
        self.x_train_input = x_train.copy()

        # Validate configuration
        self._validate_config()
        
        # Set up derivative_locations defaults
        self._setup_derivative_locations()
        
        # Process derivative indices
        self._setup_derivative_indices()

        # Precompute kernel plans (purely structural — no hyperparameters)
        self._precompute_kernel_plans()

        # Known observation noise: standard deviation per (point, component)
        self.sigma_data = sigma_data
        self._noise_by_point = self._known_noise_by_point(sigma_data)

        # Normalize if requested
        if normalize:
            self._normalize_data()
        else:
            self.y_train_normalized = [utils.reshape_y_train(submodel) for submodel in self.y_train]
            self.x_train_normalized = x_train
            self.rays_normalized = rays
            self._rays_by_point_normalized = self._rays_by_point
        self.submodel_noise_sq = self._submodel_noise_sq()
        self.submodel_noise_scale = self._submodel_noise_scale()
            
        # Precompute differences
        self._precompute_differences()
        
        # Set up kernel
        x = self.x_train_normalized if self.normalize else self.x_train
        self.kernel_factory = KernelFactory(
            dim=self.dim,
            normalize=self.normalize,
            n_order=self.n_order,
            differences_by_dim=[_DifferenceRange(x[:, k]) for k in range(self.dim)],
            smoothness_parameter=smoothness_parameter,
            oti_module=self.oti,
            sparse_diffs=(self.submodel_type == 'degp')
        )
        self.kernel_func = self.kernel_factory.create_kernel(
            kernel_name=self.kernel,
            kernel_type=self.kernel_type,
            prewarm=False,
        )
        self.bounds = self.kernel_factory.bounds

        # Per-submodel kernels on local points (see _SubmodelView); None -> global path
        self.submodel_views = self._build_submodel_views()
        # 'gddegp': each block is a full GDDEGP model on its points (None otherwise)
        self.block_models = self._build_block_models()
        
        # Set up optimizer
        from jetgp.sdegp.optimizer import Optimizer
        self.optimizer = Optimizer(self)

        # Lazy-built full prediction model (built on first predict call)
        self._full_predict_model = None

    def _validate_config(self):
        """Validate the configuration parameters."""
        pass  # submodel_type and rays by _check_rays; partition by build_sliced_submodels

    def _setup_derivative_locations(self):
        """Set up derivative_locations with defaults.

        For SDEGP, derivative_locations are always provided by
        build_sliced_submodels, so this is a no-op safety net.
        """
        if self.derivative_locations is None:
            self.derivative_locations = []
            for submodel_idx in range(self.num_submodels):
                n_derivs = self._count_derivatives_for_submodel(submodel_idx)
                self.derivative_locations.append(
                    [list(range(self.num_points))] * n_derivs
                )

    def _count_derivatives_for_submodel(self, submodel_idx):
        """Count the number of derivative types for a submodel."""
        # Flatten der_indices for this submodel
        der_idx = self.der_indices[submodel_idx]
        count = 0
        for group in der_idx:
            count += len(group)
        return count

    def _setup_derivative_indices(self):
        """Process and flatten derivative indices for each submodel."""
        self.flattened_der_indices = []
        self.powers = []
        
        base_der_indices = utils.gen_OTI_indices(self.n_bases, self.n_order)
        
        for submodel_idx, ders in enumerate(self.der_indices):
            self.powers.append(
                utils.build_companion_array(self.n_bases, self.n_order, ders)
            )
            flat_indices = [i for sublist in ders for i in sublist]
            self.flattened_der_indices.append(flat_indices)

    def _compute_total_constraints(self):
        """Compute total number of constraints across all submodels."""
        total = 0
        for submodel_idx in range(self.num_submodels):
            # Function values (per-submodel)
            total += len(self.function_locations[submodel_idx])
            # Derivative values
            for locs in self.derivative_locations[submodel_idx]:
                total += len(locs)
        return total

    def _normalize_data(self):
        """Normalize input and output data.

        Normalization statistics (mu_y, sigma_y, mus_x, sigmas_x) are
        computed from the full x_train once, then applied consistently to
        each submodel's (potentially different) function-value subset.
        """
        stats = self._normalization_stats
        # Compute input normalization from full x_train (or use the given statistics)
        if stats is not None:
            self.mus_x, self.sigmas_x = stats[0], stats[1]
        else:
            self.mus_x = np.mean(self.x_train, axis=0).reshape(1, -1)
            self.sigmas_x = np.std(self.x_train, axis=0).reshape(1, -1)
        # Rays in normalized inputs, as in DDEGP: D_r f / sigma_y = D_{r / sigma_x} f_normalized
        self.rays_normalized = (None if self.rays is None
                                else utils.normalize_directions(self.sigmas_x, self.rays))
        self._rays_by_point_normalized = (None if self._rays_by_point is None
                                          else [R / self.sigmas_x for R in self._rays_by_point])

        # Output normalization from the function value at each training point,
        # counted once although a point appears in several submodels.
        # Deduplicating by point index (not by value) keeps distinct points
        # that happen to share a function value.
        y_by_point = {}
        for k in range(self.num_submodels):
            vals = np.asarray(self.y_train[k][0]).ravel()
            for pt, val in zip(self.function_locations[k], vals):
                y_by_point[pt] = val
        y_all = np.array([y_by_point[pt] for pt in sorted(y_by_point)])
        if stats is not None:
            self.mu_y, self.sigma_y = stats[2], stats[3]
        else:
            self.mu_y = np.mean(y_all).reshape(-1, 1)
            self.sigma_y = np.std(y_all).reshape(-1, 1)

        self.y_train_normalized = []
        for k, submodel_data in enumerate(self.y_train):
            # Normalize function values with global stats
            y_func_norm = (submodel_data[0] - self.mu_y) / self.sigma_y
            y_norm = y_func_norm
            # Normalize derivatives using chain rule
            for i, der_idx in enumerate(self.flattened_der_indices[k]):
                y_norm = np.vstack((y_norm.reshape(-1, 1),
                                   submodel_data[i + 1] * self._derivative_scale(der_idx)))
            self.y_train_normalized.append(y_norm.flatten())

        self.x_train_normalized = utils.normalize_x_data_test(self.x_train, self.sigmas_x,
                                                              self.mus_x)

    @property
    def normalization(self):
        """The global normalization statistics ``{"mu_x", "sigma_x", "mu_y", "sigma_y"}``
        (None unless ``normalize=True``), the input form of the ``normalization`` argument."""
        if not self.normalize:
            return None
        return {"mu_x": np.ravel(self.mus_x).copy(), "sigma_x": np.ravel(self.sigmas_x).copy(),
                "mu_y": float(np.ravel(self.mu_y)[0]), "sigma_y": float(np.ravel(self.sigma_y)[0])}

    def _derivative_scale(self, der_idx):
        """Normalized derivative = original * this (chain rule: prod sigma_x^p / sigma_y).
        Directional derivatives ('ddegp') are divided by sigma_y only: the normalized
        rays carry the input scaling."""
        factor = 1.0 / self.sigma_y
        if self.submodel_type == 'degp':
            for j in range(len(der_idx)):
                factor = factor * self.sigmas_x[0][der_idx[j][0] - 1] ** der_idx[j][1]
        return factor[0, 0]

    def _known_noise_by_point(self, sigma_data):
        """sigma_data (DEGP order) as an (N, 1 + n_der) array of standard deviations:
        column 0 function values, column j + 1 derivative j; NaN where unobserved."""
        if sigma_data is None:
            return None
        N = self.num_points
        n_der = len(utils.flatten_der_indices(self.der_indices[0]))
        locs = self._derivative_locations_input
        if locs is None:
            locs = [range(N)] * n_der
        sizes = [N] + [len(loc) for loc in locs]
        noise = np.asarray(sigma_data, dtype=float)
        if noise.ndim != 1 or noise.size != sum(sizes):
            raise ValueError(
                f"sigma_data needs one noise standard deviation per observation "
                f"({sum(sizes)}: function values at all {N} points, then each derivative "
                f"at its derivative_locations), got shape {noise.shape}")
        if not np.all(np.isfinite(noise)) or np.any(noise < 0):
            raise ValueError("sigma_data must be finite and non-negative")
        out = np.full((N, 1 + n_der), np.nan)
        out[:, 0] = noise[:N]
        offset = N
        for j, loc in enumerate(locs):
            out[[int(i) for i in loc], j + 1] = noise[offset:offset + len(loc)]
            offset += len(loc)
        return out

    def _submodel_noise_sq(self):
        """Known noise variance of each submodel observation, in the submodel's order and
        in normalized units if normalize=True; None without sigma_data."""
        if self._noise_by_point is None:
            return None
        out = []
        for k in range(self.num_submodels):
            scale = 1.0 / self.sigma_y[0, 0] if self.normalize else 1.0
            parts = [self._noise_by_point[self.function_locations[k], 0] * scale]
            for j, (der_idx, locs) in enumerate(zip(self.flattened_der_indices[k],
                                                    self.derivative_locations[k])):
                scale = self._derivative_scale(der_idx) if self.normalize else 1.0
                parts.append(self._noise_by_point[locs, j + 1] * scale)
            out.append(np.concatenate(parts) ** 2)
        return out

    def _submodel_noise_scale(self):
        """
        Factor on the noise hyperparameter for each submodel observation ('ddegp'), in the
        submodel's order: 1 for values, prod_t |r_t|^(2 a_t) for a derivative of order a_t
        along ray t (rays_normalized), as in DDEGP. None for 'degp' (partials: factor 1) and
        'gddegp' (its GDDEGP blocks scale their own noise).
        """
        if self.submodel_type != 'ddegp' or self.n_order == 0:
            return None
        lengths = np.linalg.norm(np.asarray(self.rays_normalized, dtype=float), axis=0)
        out = []
        for k in range(self.num_submodels):
            parts = [np.ones(len(self.function_locations[k]))]
            for spec, locs in zip(self.flattened_der_indices[k], self.derivative_locations[k]):
                factor = float(np.prod([lengths[t - 1] ** (2 * a) for t, a in spec]))
                parts.append(np.full(len(locs), factor))
            out.append(np.concatenate(parts))
        return out

    def _precompute_differences(self):
        """Defer the global differences: training uses each submodel's own (see _SubmodelView)."""
        self._differences_by_dim = None

    @property
    def differences_by_dim(self):
        """
        Global differences_by_dim over all training points (n x n per input), built on first use.

        Training with submodel views never reads them (each view has its own); only the
        global fallback path and direct calls to the Optimizer's global methods do. At
        N = 200 in 20D they take about 1.5 GB.
        """
        if self._differences_by_dim is None:
            x = self.x_train_normalized if self.normalize else self.x_train
            self._differences_by_dim = self._differences(x)
            self.kernel_factory.differences_by_dim = self._differences_by_dim
        return self._differences_by_dim

    def _differences(self, x):
        """
        Training differences of x with itself, one OTI array per input: e_k along input k
        for 'degp', the ray components sum_p r_pk e_p for 'ddegp' (as DDEGP builds them).
        """
        if self.submodel_type == 'gddegp':
            raise NotImplementedError(
                "SDEGP 'gddegp' trains on per-block GDDEGP models (block_models); it has no "
                "global difference arrays")
        if self.submodel_type == 'ddegp':
            from jetgp.full_ddegp import ddegp_utils
            return ddegp_utils.differences_by_dim_func(x, x, self.rays_normalized,
                                                       self.n_order, self.oti)
        from jetgp.sdegp import sdegp_utils
        return sdegp_utils.differences_by_dim_func(x, x, self.n_order, self.oti)

    def _precompute_kernel_plans(self):
        """Precompute structural kernel plans once per model.

        Plans depend only on (n_order, n_bases, derivative layout), not on
        hyperparameters, so they are built here and reused by the optimizer
        across every nll/nll_and_grad call.
        """
        self.kernel_plans = None
        if self.submodel_type == 'gddegp':
            return  # its blocks are GDDEGP models with their own plans (see _build_block_models)
        gp_utils = self._get_utils_module()
        if gp_utils is None or not hasattr(gp_utils, 'precompute_kernel_plan'):
            return
        self.kernel_plans = [
            self._make_kernel_plan(gp_utils, i, self.function_locations[i], self.derivative_locations[i])
            for i in range(len(self.derivative_locations))
        ]

    def _make_kernel_plan(self, gp_utils, i, function_locations, derivative_locations):
        """Kernel plan for submodel i, indexing a kernel array by the given point indices."""
        func_idx = np.asarray(function_locations, dtype=np.int64)
        plan = gp_utils.precompute_kernel_plan(
            self.n_order, self.n_bases,
            self.flattened_der_indices[i],
            self.powers[i],
            derivative_locations,
            function_locations=func_idx,
        )
        # Pre-bake everything the optimizer's hot path needs so it can
        # call _assemble_kernel_numba directly without any per-call dict
        # lookups on the plan.
        n_func = len(func_idx)
        plan['row_offsets_abs'] = plan['row_offsets'] + n_func
        plan['col_offsets_abs'] = plan['col_offsets'] + n_func
        plan['_numba_args'] = (
            plan['fd_flat_indices'], plan['df_flat_indices'], plan['dd_flat_indices'],
            plan['idx_flat'], plan['idx_offsets'], plan['index_sizes'],
            plan['signs'], plan['n_deriv_types'],
            plan['row_offsets_abs'], plan['col_offsets_abs'],
            func_idx,
        )
        return plan

    def _build_submodel_views(self):
        """
        One _SubmodelView per submodel, or None to keep the global n x n kernel path.

        Each submodel only couples its own points (a group or a pair of joined
        groups), so the likelihood never uses the kernel between points that share
        no submodel: for a chain of m slices it builds roughly (5m - 6) / m^2 of
        the n^2 entries.
        A view holds that submodel's points with local indices 0..|S|-1, in the same
        order as its global indices, so its K matrix is entry-for-entry the one the
        global path assembles.
        """
        if self.kernel_plans is None:
            return None
        gp_utils = self._get_utils_module()
        x = self.x_train_normalized if self.normalize else self.x_train
        views = []
        for i in range(self.num_submodels):
            S = [int(g) for g in self.function_locations[i]]
            local = {g: k for k, g in enumerate(S)}
            if any(int(g) not in local for locs in self.derivative_locations[i] for g in locs):
                return None  # derivatives outside the function-value set: use the global path
            der_local = [[local[int(g)] for g in locs] for locs in self.derivative_locations[i]]
            diffs = self._differences(x[S])
            factory = KernelFactory(
                dim=self.dim, normalize=self.normalize, n_order=self.n_order,
                differences_by_dim=diffs, smoothness_parameter=self.smoothness_parameter,
                oti_module=self.oti, sparse_diffs=(self.submodel_type == 'degp'),
            )
            views.append(_SubmodelView(
                model=self, i=i, points=S, derivative_locations=der_local, differences_by_dim=diffs,
                kernel_factory=factory,
                kernel_func=factory.create_kernel(kernel_name=self.kernel, kernel_type=self.kernel_type),
                kernel_plan=self._make_kernel_plan(gp_utils, i, range(len(S)), der_local),
            ))
        return views

    def _build_block_models(self):
        """
        For 'gddegp': one GDDEGP model per block, on its points with the data normalized by the
        global statistics (normalize=False), so its NLL is the block's term of the sliced
        likelihood; the optimizer sums them with the block weights. None otherwise.

        GDDEGP's kernel only differs from a normalized model's in its hyperparameter bounds, which
        the blocks do not use (SDEGP's own bounds are). A derivative a block does not observe
        keeps an empty location list, so every block uses the same OTI bases.
        """
        if self.submodel_type != 'gddegp':
            return None
        from jetgp.full_gddegp.gddegp import gddegp
        x = self.x_train_normalized
        blocks = []
        for i in range(self.num_submodels):
            S = [int(g) for g in self.function_locations[i]]
            local = {g: k for k, g in enumerate(S)}
            locs = [[int(g) for g in loc] for loc in self.derivative_locations[i]]
            y = np.asarray(self.y_train_normalized[i], dtype=float).ravel()
            sizes = [len(S)] + [len(loc) for loc in locs]
            parts = np.split(y, np.cumsum(sizes)[:-1])
            rays = [self._rays_by_point_normalized[j][locs[j]].T
                    for j in range(len(self._rays_by_point_normalized))]
            noise = (None if self.submodel_noise_sq is None
                     else np.sqrt(self.submodel_noise_sq[i]))
            block = gddegp(
                x[S], [p.reshape(-1, 1) for p in parts], self.n_order, rays, self.der_indices[i],
                derivative_locations=[[local[g] for g in loc] for loc in locs], normalize=False,
                sigma_data=noise, kernel=self.kernel, kernel_type=self.kernel_type,
                smoothness_parameter=self.smoothness_parameter)
            # Fused squared distance, as for the other SDEGP blocks (decided 2026-12-07): the
            # structured one costs a fixed ~28 us per call, more than it saves on 10-20 points
            block.kernel_factory.difference_structure = None
            blocks.append(block)
        return blocks

    def _get_utils_module(self):
        """
        Kernel assembly for every submodel_type: it depends only on the OTI bases and the
        derivative indices, not on what the bases stand for (coordinates or rays), and
        sdegp_utils supports each block's own function_locations.
        """
        from jetgp.sdegp import sdegp_utils
        return sdegp_utils

    def _check_full_predict_compat(self):
        """Validate that submodel observations can be merged for prediction.

        Requires identical ``der_indices`` across submodels (so we can union
        observations per component without re-mapping derivative types).

        The full function-value vector is reconstructed by merging all
        submodels' function values at their respective global indices.
        """
        for k in range(1, self.num_submodels):
            if self.der_indices[k] != self.der_indices[0]:
                raise ValueError(
                    "Prediction requires every submodel to share the "
                    "same der_indices."
                )

        # Reconstruct full function-value vector from per-submodel slices
        y_func_full = np.empty((self.num_points, 1))
        y_func_full[:] = np.nan
        for k in range(self.num_submodels):
            func_locs = self.function_locations[k]
            y_k = np.asarray(self.y_train_input[k][0]).ravel()
            for local_i, pt in enumerate(func_locs):
                val = float(y_k[local_i])
                if not np.isnan(y_func_full[pt, 0]) and not np.isclose(y_func_full[pt, 0], val):
                    raise ValueError(
                        f"Inconsistent function value at point {pt} across submodels."
                    )
                y_func_full[pt, 0] = val

        if np.any(np.isnan(y_func_full)):
            missing = np.where(np.isnan(y_func_full.ravel()))[0]
            raise ValueError(
                f"Prediction requires function values at all training "
                f"points; missing at indices {missing.tolist()}"
            )
        return y_func_full

    def _union_degp_derivs(self):
        """Union per-component (point -> value) observations across submodels.

        Returns
        -------
        full_locs : list of list of int
        full_y_derivs : list of ndarray (n_obs, 1)
        """
        n_components = len(self.flattened_der_indices[0])
        full_locs = []
        full_y_derivs = []
        for comp in range(n_components):
            merged = {}
            for k in range(self.num_submodels):
                locs_k = self.derivative_locations[k][comp]
                y_k = np.asarray(self.y_train_input[k][comp + 1]).ravel()
                for local_i, pt in enumerate(locs_k):
                    val = float(y_k[local_i])
                    if pt in merged and not np.isclose(merged[pt], val):
                        raise ValueError(
                            f"Inconsistent derivative value at point {pt}, "
                            f"component {comp} across submodels."
                        )
                    merged[pt] = val
            sorted_pts = sorted(merged.keys())
            full_locs.append(sorted_pts)
            full_y_derivs.append(
                np.array([merged[p] for p in sorted_pts], dtype=float).reshape(-1, 1)
            )
        return full_locs, full_y_derivs

    def _predicts_with_ddegp(self):
        """
        Whether prediction uses a full DDEGP: for 'ddegp' with derivatives. Without them
        (n_order=0) the rays play no part and DEGP is the same model (full DDEGP cannot
        predict with n_order=0).
        """
        return self.submodel_type == 'ddegp' and self.n_order > 0

    def _build_full_predict_model(self):
        """Build a full DEGP (DDEGP for 'ddegp') over the union of submodel observations.

        Prediction uses a single dense GP with the SDEGP-optimized
        hyperparameters — the sliced decomposition is only for training.
        """
        smoothness_param = getattr(self.kernel_factory, 'alpha', None)
        y_func_ref = self._check_full_predict_compat()
        full_locs, full_y_derivs = self._union_degp_derivs()
        y_train_full = [y_func_ref.reshape(-1, 1)] + full_y_derivs

        sigma_full = None
        if self._noise_by_point is not None:
            sigma_full = np.concatenate(
                [self._noise_by_point[:, 0]]
                + [self._noise_by_point[locs, j + 1] for j, locs in enumerate(full_locs)])

        if self.submodel_type == 'gddegp':
            from jetgp.full_gddegp.gddegp import gddegp
            # each rays_list entry at the (sorted) points of its derivative, as full_locs lists them
            rays = [self._rays_by_point[j][full_locs[j]].T for j in range(len(self._rays_by_point))]
            return gddegp(
                self.x_train_input,
                y_train_full,
                self.n_order,
                rays,
                self.der_indices[0],
                derivative_locations=full_locs,
                normalize=self.normalize,
                sigma_data=sigma_full,
                kernel=self.kernel,
                kernel_type=self.kernel_type,
                smoothness_parameter=smoothness_param,
                normalization=self.normalization,    # the global statistics, exactly
            )

        if self._predicts_with_ddegp():
            from jetgp.full_ddegp.ddegp import ddegp
            return ddegp(
                self.x_train_input,
                y_train_full,
                n_order=self.n_order,
                der_indices=self.der_indices[0],
                rays=self.rays,
                derivative_locations=full_locs,
                normalize=self.normalize,
                sigma_data=sigma_full,
                kernel=self.kernel,
                kernel_type=self.kernel_type,
                smoothness_parameter=smoothness_param,
            )

        from jetgp.full_degp.degp import degp
        return degp(
            self.x_train_input,
            y_train_full,
            n_order=self.n_order,
            n_bases=self.dim,  # coordinates; also for 'ddegp' with n_order=0
            der_indices=self.der_indices[0],
            derivative_locations=full_locs,
            normalize=self.normalize,
            sigma_data=sigma_full,
            kernel=self.kernel,
            kernel_type=self.kernel_type,
            smoothness_parameter=smoothness_param,
            normalization=self.normalization,        # the global statistics, exactly
        )

    @blas_limited
    def optimize_hyperparameters(self, *args, **kwargs):
        """
        Optimize hyperparameters via the configured optimizer.

        Returns
        -------
        ndarray
            Optimized hyperparameter vector.
        """
        self.params = self.optimizer.optimize_hyperparameters(*args, **kwargs)
        return self.params
    
    @blas_limited
    def predict(
        self,
        X_test,
        length_scales,
        calc_cov=False,
        return_deriv=False,
        derivs_to_predict=None,
        return_full_cov=False,
        rays_predict=None,
    ):
        """
        Compute posterior predictive mean and (optionally) covariance at test points.

        SDEGP uses a sliced likelihood for fast *training* (hyperparameter
        optimization), but prediction is always exact: a full DEGP model (DDEGP
        for ``submodel_type='ddegp'``, GDDEGP for ``'gddegp'``) is built over the
        union of all submodel observations and queried with the SDEGP-optimized
        hyperparameters.

        Parameters
        ----------
        X_test : ndarray of shape (n_test, n_features)
            Test input points.
        length_scales : ndarray
            Log-scaled kernel hyperparameters including noise level.
        calc_cov : bool, default=False
            If True, also compute and return predictive covariance.
        return_deriv : bool, default=False
            If True, also predict derivatives: coordinate-aligned, or along
            the rays for ``submodel_type='ddegp'``.
        derivs_to_predict : list, optional
            Specific derivatives to predict, indexed like ``der_indices``. If
            None, defaults to all derivatives within n_bases and n_order (for
            ``'ddegp'``, as in DDEGP: the derivatives used in training).
        return_full_cov : bool, default=False
            If True (requires calc_cov=True), return the full predictive
            covariance matrix instead of the variances, as in DEGP. Not
            available for ``submodel_type='ddegp'`` (DDEGP has no full
            covariance output).
        rays_predict : list of ndarray, optional
            For ``submodel_type='gddegp'`` with ``return_deriv=True``: the
            directions of the predicted derivatives at the test points, as in
            GDDEGP's ``predict``.

        Returns
        -------
        y_val : ndarray
            Predicted mean values. Shape depends on return_deriv.
        y_var : ndarray, optional
            Predictive variances (only if calc_cov=True).
        """
        if rays_predict is not None and self.submodel_type != 'gddegp':
            raise ValueError("rays_predict is only used with submodel_type='gddegp'")
        if self.submodel_type == 'gddegp':
            if self._full_predict_model is None:
                self._full_predict_model = self._build_full_predict_model()
            return self._full_predict_model.predict(
                X_test, length_scales, rays_predict=rays_predict, calc_cov=calc_cov,
                return_deriv=return_deriv, derivs_to_predict=derivs_to_predict,
                return_full_cov=return_full_cov)
        if self._predicts_with_ddegp():
            if return_full_cov:
                raise ValueError(
                    "return_full_cov is not available for submodel_type='ddegp': prediction "
                    "uses a full DDEGP, which returns variances only")
            if self._full_predict_model is None:
                self._full_predict_model = self._build_full_predict_model()
            return self._full_predict_model.predict(
                X_test, length_scales, calc_cov=calc_cov, return_deriv=return_deriv,
                derivs_to_predict=derivs_to_predict)
        if self._full_predict_model is None:
            self._full_predict_model = self._build_full_predict_model()
        return self._full_predict_model.predict(
            X_test, length_scales,
            calc_cov=calc_cov,
            return_deriv=return_deriv,
            derivs_to_predict=derivs_to_predict,
            return_full_cov=return_full_cov,
        )


class _SubmodelView:
    """
    One SDEGP submodel on its own points, exposing the attributes Optimizer reads.

    Optimizer works on a list of submodels sharing one n x n kernel. Given a view,
    it sees a one-submodel model whose kernel covers only that submodel's points,
    and the top-level Optimizer sums the weighted results over all views.
    """

    def __init__(self, model, i, points, derivative_locations, differences_by_dim,
                 kernel_factory, kernel_func, kernel_plan):
        self.n_order = model.n_order
        self.n_bases = model.n_bases
        self.kernel = model.kernel
        self.kernel_type = model.kernel_type
        self.submodel_type = model.submodel_type
        self.bounds = model.bounds
        self.x_train = model.x_train[points]
        # Inputs and rays as the block's differences were built (normalized if the model is)
        self.x_train_normalized = model.x_train_normalized[points]
        self.rays_normalized = model.rays_normalized
        self.der_indices = [model.der_indices[i]]
        self.flattened_der_indices = [model.flattened_der_indices[i]]
        self.powers = [model.powers[i]]
        self.y_train_normalized = [model.y_train_normalized[i]]
        self.submodel_noise_sq = (None if model.submodel_noise_sq is None
                                  else [model.submodel_noise_sq[i]])
        self.submodel_noise_scale = (None if model.submodel_noise_scale is None
                                     else [model.submodel_noise_scale[i]])
        self.submodel_weights = np.asarray([model.submodel_weights[i]])
        self.function_locations = [list(range(len(points)))]
        self.derivative_locations = [derivative_locations]
        self.differences_by_dim = differences_by_dim
        self.kernel_factory = kernel_factory
        self.kernel_func = kernel_func
        self.kernel_plans = [kernel_plan]
