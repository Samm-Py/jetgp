"""
Unified Weighted Derivative-Enhanced Gaussian Process (WDEGP)
==============================================================

Supports DEGP, DDEGP, or GDDEGP mode for all submodels.

Submodel Types:
- 'degp': Coordinate-aligned derivatives (standard DEGP)
- 'ddegp': Global directional derivatives (same rays at all points)
- 'gddegp': Point-wise directional derivatives (unique rays per point)
"""

import numpy as np
from jetgp.threads import blas_limited
from numpy.linalg import cholesky
from scipy.linalg import cho_solve, cho_factor, solve_triangular
import jetgp.utils as utils
from jetgp import nugget
from jetgp.kernel_funcs.kernel_funcs import KernelFactory, get_oti_module


class wdegp:
    """
    Unified Weighted Derivative-Enhanced Gaussian Process (WDEGP) regression model.

    Supports multiple submodels with DEGP, DDEGP, or GDDEGP derivative structure.
    All submodels use the same derivative type.

    Parameters
    ----------
    x_train : ndarray of shape (n_samples, n_features)
        Input training points.
    y_train : list of lists of arrays
        Each element is a submodel's data: [y_func, y_der1, y_der2, ...]
    n_order : int
        Maximum derivative order to be supported.
    n_bases : int
        Number of OTI basis terms used.
    der_indices : list of lists
        Multi-indices of derivatives for each submodel.
    derivative_locations : list of lists of lists, optional
        For each submodel, which points have which derivatives.
        derivative_locations[submodel][deriv_type] = [point_indices]
        If None, all points have all derivatives.
    submodel_type : str, default='degp'
        Type of derivative structure: 'degp', 'ddegp', or 'gddegp'.
    rays : ndarray, optional
        For 'ddegp' mode: global ray directions, shape (d, n_directions).
        All submodels share these rays.
    rays_list : list of list of ndarray, optional
        For 'gddegp' mode: point-wise rays organized by submodel.
        rays_list[submodel_idx][dir_idx] has shape (d, n_points_with_dir). As in GDDEGP, ray
        type t of a submodel is placed at that submodel's derivative_locations[t - 1]: every
        derivative along it must be listed at a subset of those points (else ValueError).
        Example: rays_list[0] = [rays_dir1_sm1, rays_dir2_sm1] for submodel 1.
    normalize : bool, default=True
        If True, normalizes the input and output data.
    sigma_data : float or ndarray, optional
        Known observation noise: standard deviations in original units, one per training
        observation as y_train lists them (for each submodel its function values, then each
        derivative at its derivative_locations), or a scalar for all. Each submodel adds its
        block to its own covariance. Every submodel holds the value at every training point, and
        its noise must be the same in all of them (``ValueError`` otherwise).
    kernel : str, default='SE'
        Type of kernel to use: 'SE', 'RQ', 'Matern', or 'SineExp'.
    kernel_type : str, default='anisotropic'
        Whether kernel is 'anisotropic' or 'isotropic'.
    smoothness_parameter : int, optional
        Smoothness p of the Matern kernel (nu = p + 1/2); default 1. Must be at least
        ``n_order``: the process has derivatives up to order p only (``ValueError``
        otherwise).

    Notes
    -----
    The noise hyperparameter (last entry of ``params``) is the noise of a value, and of a
    derivative along unit directions in the model's inputs (divided by their training spread
    when ``normalize=True``). For 'ddegp' and 'gddegp', an observation of order a_t along rays
    r_t, as stored, gets noise ``sigma_n^2 * prod_t |r_t|^(2 a_t)`` (``submodel_noise_scale``), so
    the model does not depend on the units of the inputs and equals 'degp' on coordinate-axis
    rays.
    """

    def __init__(
        self, 
        x_train, 
        y_train, 
        n_order, 
        n_bases, 
        der_indices,
        derivative_locations=None,
        submodel_type='degp',
        rays=None,
        rays_list=None,
        normalize=True, 
        sigma_data=None, 
        kernel="SE", 
        kernel_type="anisotropic",
        smoothness_parameter=None
    ):
        # Store basic parameters
        self.x_train = x_train
        self.y_train = y_train
        self.n_order = n_order
        self.n_bases = n_bases
        self.der_indices = der_indices
        self.derivative_locations = derivative_locations
        self.submodel_type = submodel_type
        self.rays = rays
        self.rays_list = rays_list
        self.normalize = normalize
        self.kernel = kernel
        self.kernel_type = kernel_type
        
        if submodel_type == 'degp' or submodel_type == 'ddegp':
            self.oti = get_oti_module(self.n_bases, n_order)
        elif submodel_type == 'gddegp':
            self.oti = get_oti_module(2*self.n_bases, n_order)
            
        self.num_points = len(x_train)
        self.dim = x_train.shape[1]
        self.num_submodels = len(y_train)
        
        # Store original input for reference
        self.y_train_input = [yt.copy() if hasattr(yt, 'copy') else yt for yt in y_train]
        self.x_train_input = x_train.copy()

        # Validate configuration
        self._validate_config()
        
        # Set up derivative_locations defaults
        self._setup_derivative_locations()
        self._check_derivative_locations_disjoint()
        
        # Process derivative indices
        self._setup_derivative_indices()
        for k in range(self.num_submodels):
            utils.check_training_data(y_train[k], self.derivative_locations[k], len(self.flattened_der_indices[k]),
                                      self.num_points, where=f"submodel {k}: ")
        if self.submodel_type == 'gddegp' and self.n_order > 0:
            from jetgp.full_gddegp.gddegp import check_ray_locations
            for k in range(self.num_submodels):
                check_ray_locations(self.flattened_der_indices[k], self.derivative_locations[k],
                                    len(self.rays_list[k]), where=f"submodel {k}: ")

        # Precompute kernel plans (purely structural — no hyperparameters)
        self._precompute_kernel_plans()

        # Known observation noise: standard deviations in original units, one per row of y_train
        # (each submodel's function values, then its derivatives, as y_train lists them)
        self.sigma_data = self._check_sigma_data(sigma_data)

        # Normalize if requested
        if normalize:
            self._normalize_data()
        else:
            self.y_train_normalized = [utils.reshape_y_train(submodel) for submodel in y_train]
            self.x_train_normalized = x_train

        # Noise hyperparameter: the noise of a value, and of a derivative along unit directions
        # in the model's inputs (as GDDEGP / DDEGP): a derivative along rays r_t of orders a_t
        # gets sigma_n^2 * prod_t |r_t|^(2 a_t), rays as stored (divided by sigmas_x when
        # normalize=True).
        self.submodel_noise_scale = self._submodel_noise_scale()
        # Known noise variance of each submodel observation, in normalized units (None: none)
        self.submodel_noise_sq = self._submodel_noise_sq()

        # Precompute differences
        self._precompute_differences()
        
        # Set up kernel. For 'ddegp', the kernel builds the training squared distance from the
        # inputs and the rays (jetgp.full_gddegp.structured, global rays), not the differences.
        self.difference_structure = None
        if self.submodel_type == 'ddegp' and self.n_order > 0:
            from jetgp.full_gddegp.structured import TrainingStructure
            self.difference_structure = TrainingStructure.for_global_rays(
                self.x_train_normalized, self.rays)
        self.kernel_factory = KernelFactory(
            dim=self.dim,
            normalize=self.normalize,
            n_order=self.n_order,
            differences_by_dim=self.differences_by_dim,
            smoothness_parameter=smoothness_parameter,
            oti_module=self.oti,
            sparse_diffs=(self.submodel_type == 'degp'),
            difference_structure=self.difference_structure
        )
        self.kernel_func = self.kernel_factory.create_kernel(
            kernel_name=self.kernel,
            kernel_type=self.kernel_type,
        )
        self.bounds = self.kernel_factory.bounds
        
        # Set up optimizer
        from jetgp.wdegp.optimizer import Optimizer
        self.optimizer = Optimizer(self)

        # Lazy-built full prediction model for predict(mode='full')
        self._full_predict_model = None

    def _validate_config(self):
        """Validate the configuration parameters."""
        valid_types = ['degp', 'ddegp', 'gddegp']
        if self.submodel_type not in valid_types:
            raise ValueError(f"submodel_type must be one of {valid_types}, got '{self.submodel_type}'")
        
        if self.submodel_type == 'ddegp':
            if self.rays is None:
                raise ValueError("rays parameter is required for submodel_type='ddegp'")
            if self.rays.shape[0] != self.dim:
                raise ValueError(f"rays must have shape (d, n_directions), got {self.rays.shape}")
                
        if self.submodel_type == 'gddegp':
            if self.rays_list is None:
                raise ValueError("rays_list parameter is required for submodel_type='gddegp'")
            if len(self.rays_list) != self.num_submodels:
                raise ValueError(
                    f"rays_list must have {self.num_submodels} entries (one per submodel), "
                    f"got {len(self.rays_list)}"
                )
            for sm_idx, sm_rays in enumerate(self.rays_list):
                for dir_idx, r in enumerate(sm_rays):
                    if r.shape[0] != self.dim:
                        raise ValueError(
                            f"rays_list[{sm_idx}][{dir_idx}] must have shape (d, n_points), "
                            f"got {r.shape}"
                        )

    def _setup_derivative_locations(self):
        """Set up derivative_locations with defaults."""
        if self.derivative_locations is None:
            # Default: all points have all derivatives for all submodels
            self.derivative_locations = []
            for submodel_idx in range(self.num_submodels):
                n_derivs = self._count_derivatives_for_submodel(submodel_idx)
                self.derivative_locations.append(
                    [list(range(self.num_points))] * n_derivs
                )
        
        # For GDDEGP, validate rays_list matches derivative_locations per submodel
        if self.submodel_type == 'gddegp':
            for sm_idx, sm_rays in enumerate(self.rays_list):
                submodel_locs = self.derivative_locations[sm_idx]
                for dir_idx, r in enumerate(sm_rays):
                    if dir_idx < len(submodel_locs):
                        expected_size = len(submodel_locs[dir_idx])
                        if r.shape[1] != expected_size:
                            raise ValueError(
                                f"rays_list[{sm_idx}][{dir_idx}] has {r.shape[1]} columns but "
                                f"derivative_locations[{sm_idx}][{dir_idx}] expects {expected_size} points"
                            )

    def _check_sigma_data(self, sigma_data):
        """sigma_data as a vector of standard deviations, one per row of y_train (a scalar is
        the same for every row); None without known noise."""
        if sigma_data is None:
            return None
        total = self._compute_total_constraints()
        noise = np.asarray(sigma_data, dtype=float)
        if noise.ndim == 0:
            noise = np.full(total, float(noise))
        noise = noise.ravel()
        if noise.size != total:
            raise ValueError(
                f"sigma_data needs one noise standard deviation per training observation, as "
                f"y_train lists them ({total}: for each submodel its {self.num_points} function "
                f"values, then each derivative at its derivative_locations), or a scalar; got "
                f"{noise.size}")
        if not np.all(np.isfinite(noise)) or np.any(noise < 0):
            raise ValueError("sigma_data must be finite and non-negative")
        values = [parts[0] for parts in self._noise_by_component(noise)]
        for k in range(1, self.num_submodels):
            differs = np.flatnonzero(~np.isclose(values[k], values[0], rtol=1e-8, atol=0.0))
            if differs.size:
                j = differs[0]
                raise ValueError(
                    f"sigma_data gives a function value one noise in submodel 0 and another in submodel {k}, "
                    f"first at training point {j}: {values[0][j]:g} and {values[k][j]:g}. A value is one "
                    f"observation, so its noise must be the same in every submodel")
        return noise

    def _noise_by_component(self, noise):
        """noise (one entry per row of y_train) as y_train is nested: for each submodel, the array
        of its function values, then the array of each derivative."""
        out, start = [], 0
        for locs_k in self.derivative_locations:
            parts = []
            for size in [self.num_points] + [len(locs) for locs in locs_k]:
                parts.append(noise[start:start + size])
                start += size
            out.append(parts)
        return out

    def _submodel_noise_sq(self):
        """
        Known noise variance of each observation of each submodel, in the submodel's order and
        in normalized units when normalize=True: values / sigma_y; 'degp' partials by the
        chain rule (prod sigma_x^p / sigma_y); directional derivatives / sigma_y (the
        normalized rays carry the input scaling). None without sigma_data.
        """
        if self.sigma_data is None:
            return None
        out = []
        for k, parts in enumerate(self._noise_by_component(self.sigma_data)):
            sizes = [len(part) for part in parts]
            noise = np.concatenate(parts)
            if self.normalize:
                sigma_y = float(np.ravel(self.sigma_y)[0])
                sigmas_x = np.ravel(self.sigmas_x)
                factors = [1.0 / sigma_y]
                for spec in self.flattened_der_indices[k]:
                    factor = 1.0 / sigma_y
                    if self.submodel_type == 'degp':
                        for dim, power in spec:
                            factor *= sigmas_x[dim - 1] ** power
                    factors.append(factor)
                noise *= np.repeat(factors, sizes)
            out.append(noise ** 2)
        return out

    def _submodel_noise_scale(self):
        """
        Factor on the noise hyperparameter for each observation of each submodel, in the
        submodel's order (all function values, then each derivative at its locations): 1 for
        values; prod_t |r_t|^(2 a_t) for a derivative of order a_t along ray t. 'ddegp': the
        global rays; 'gddegp': the submodel's ray of type t at the point (rays_list[k][t - 1] at
        the point's position in derivative_locations[k][t - 1]; 1 where the point has none).
        None for 'degp' (partials: factor 1) and n_order = 0.
        """
        if self.submodel_type == 'degp' or self.n_order == 0:
            return None
        out = []
        for k in range(self.num_submodels):
            specs, locs_k = self.flattened_der_indices[k], self.derivative_locations[k]
            if self.submodel_type == 'ddegp':
                lengths = np.linalg.norm(np.asarray(self.rays, dtype=float), axis=0)
                ray_length = [dict.fromkeys(range(self.num_points), float(lengths[t]))
                              for t in range(len(lengths))]
            else:
                ray_length = []
                for t, rays in enumerate(self.rays_list[k]):
                    lengths = np.linalg.norm(np.asarray(rays, dtype=float), axis=0)
                    ray_length.append({int(p): float(lengths[j])
                                       for j, p in enumerate(locs_k[t])})
            parts = [np.ones(self.num_points)]
            for spec, locs in zip(specs, locs_k):
                scale = np.ones(len(locs))
                for t, order in spec:
                    lengths = ray_length[t - 1] if t - 1 < len(ray_length) else {}
                    scale *= np.array([lengths.get(int(p), 1.0) for p in locs]) ** (2 * order)
                parts.append(scale)
            out.append(np.concatenate(parts))
        return out

    def _check_derivative_locations_disjoint(self):
        """
        A training point's derivatives belong to at most one submodel. The prediction weights
        give each submodel the interpolation weights of its derivative points, so a point in two
        submodels would count twice (and 'gddegp' would add its ray twice). Points without
        derivatives are fine: their weight is shared by all submodels (see predict).
        """
        if self.n_order == 0 or self.num_submodels < 2:
            return
        owner = {}
        shared = {}
        for k, locs_k in enumerate(self.derivative_locations):
            for pt in sorted({int(p) for locs in locs_k for p in locs}):
                if pt in owner:
                    shared.setdefault(pt, [owner[pt]]).append(k)
                else:
                    owner[pt] = k
        if shared:
            examples = ", ".join(f"point {p} in submodels {ks}"
                                 for p, ks in list(shared.items())[:5])
            more = f" (and {len(shared) - 5} more points)" if len(shared) > 5 else ""
            raise ValueError(
                f"derivative_locations overlap across submodels: {examples}{more}. Each "
                f"training point's derivatives must belong to one submodel (points without "
                f"derivatives are fine).")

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
            # Function values
            total += self.num_points
            # Derivative values
            for locs in self.derivative_locations[submodel_idx]:
                total += len(locs)
        return total

    def _normalize_data(self):
        """Normalize input and output data."""
        self.y_train_normalized = []
        
        if self.submodel_type == 'degp':
            # Standard DEGP normalization
            for k, submodel_data in enumerate(self.y_train):
                y_norm, self.mu_y, self.sigma_y, self.sigmas_x, self.mus_x, _ = \
                    utils.normalize_y_data(
                        self.x_train, 
                        submodel_data,
                        None,  # noise is handled separately
                        self.flattened_der_indices[k]
                    )
                self.y_train_normalized.append(y_norm)
        
        elif self.submodel_type == 'ddegp':
            # DDEGP uses directional normalization
            for k, submodel_data in enumerate(self.y_train):
                y_norm, self.mu_y, self.sigma_y, self.sigmas_x, self.mus_x, _ = \
                    utils.normalize_y_data_directional(
                        self.x_train, 
                        submodel_data,
                        np.zeros(len(submodel_data)),  # placeholder
                        self.flattened_der_indices[k]
                    )
                
                self.y_train_normalized.append(y_norm)
            self.rays =  self.rays / self.sigmas_x.flatten()[:, None]
        elif self.submodel_type == 'gddegp':
            # GDDEGP uses directional normalization
            for k, submodel_data in enumerate(self.y_train):
                y_norm, self.mu_y, self.sigma_y, self.sigmas_x, self.mus_x, _ = \
                    utils.normalize_y_data_directional(
                        self.x_train, 
                        submodel_data,
                        np.zeros(len(submodel_data)),  # placeholder
                        self.flattened_der_indices[k]
                    )
                self.y_train_normalized.append(y_norm)
            # Normalize rays_list using normalize_directions_2
            self.rays_list = [
                utils.normalize_directions_2(self.sigmas_x, sm_rays)
                for sm_rays in self.rays_list
            ]
        
        self.x_train_normalized = utils.normalize_x_data_train(self.x_train)
        
    def _precompute_differences(self):
        """Precompute differences_by_dim based on submodel_type."""
        x = self.x_train_normalized if self.normalize else self.x_train
        
        if self.submodel_type == 'degp':
            from jetgp.wdegp import wdegp_utils
            self.differences_by_dim = wdegp_utils.differences_by_dim_func(
                x, x, self.n_order, self.oti
            )
        elif self.submodel_type == 'ddegp':
            from jetgp.full_ddegp import wddegp_utils
            # Use first submodel's derivative_locations as reference
            # (all submodels share same rays structure)
            self.differences_by_dim = wddegp_utils.differences_by_dim_func(
                x, x,
                self.rays,
                self.n_order,
                self.oti,
                return_deriv=True
            )
        elif self.submodel_type == 'gddegp':
            from jetgp.full_gddegp import wgddegp_utils
            
            # For GDDEGP, combine rays from all submodels into global structure
            # Each submodel may have a different number of direction types
            max_n_dirs = max(len(sm_rays) for sm_rays in self.rays_list)
            
            global_rays = []
            global_derivative_locations = []
            
            for dir_idx in range(max_n_dirs):
                # Concatenate rays and locations for this direction from all submodels
                rays_for_dir = []
                locs_for_dir = []
                for sm_idx in range(self.num_submodels):
                    sm_rays = self.rays_list[sm_idx]
                    sm_locs = self.derivative_locations[sm_idx]
                    # Only include if this submodel has this direction type
                    if dir_idx < len(sm_rays):
                        rays_for_dir.append(sm_rays[dir_idx])
                        locs_for_dir.extend(sm_locs[dir_idx])
                
                if rays_for_dir:  # Only add if at least one submodel has this direction
                    global_rays.append(np.hstack(rays_for_dir))
                    global_derivative_locations.append(locs_for_dir)
            
            # Store global structures for use in kernel computations
            self.global_rays = global_rays
            self.global_derivative_locations = global_derivative_locations
            
            self.differences_by_dim = wgddegp_utils.differences_by_dim_func(
                x, x,
                global_rays, global_rays,
                global_derivative_locations, global_derivative_locations,
                self.n_order,
                self.oti,
                return_deriv=True
            )

    def _precompute_kernel_plans(self):
        """Precompute structural kernel plans once per model.

        Plans depend only on (n_order, n_bases, derivative layout), not on
        hyperparameters, so they are built here and reused by the optimizer
        across every nll/nll_and_grad call.
        """
        self.kernel_plans = None
        gp_utils = self._get_utils_module()
        if gp_utils is None or not hasattr(gp_utils, 'precompute_kernel_plan'):
            return
        # GDDEGP builds its OTI module with 2*n_bases (even/odd tag doubling),
        # so the kernel plan — which is indexed against the actual OTI world
        # via coti.imdir — must also be built with 2*n_bases. DEGP and DDEGP
        # use n_bases directly.
        plan_n_bases = 2 * self.n_bases if self.submodel_type == 'gddegp' else self.n_bases
        plans = []
        for i in range(len(self.derivative_locations)):
            plan = gp_utils.precompute_kernel_plan(
                self.n_order, plan_n_bases,
                self.flattened_der_indices[i],
                self.powers[i],
                self.derivative_locations[i],
            )
            # Pre-bake everything the optimizer's hot path needs so it can
            # call _assemble_kernel_numba directly without any per-call dict
            # lookups on the plan.
            plan['row_offsets_abs'] = plan['row_offsets'] + self.num_points
            plan['col_offsets_abs'] = plan['col_offsets'] + self.num_points
            plan['_numba_args'] = (
                plan['fd_flat_indices'], plan['df_flat_indices'], plan['dd_flat_indices'],
                plan['idx_flat'], plan['idx_offsets'], plan['index_sizes'],
                plan['signs'], plan['n_deriv_types'],
                plan['row_offsets_abs'], plan['col_offsets_abs'],
            )
            plans.append(plan)
        self.kernel_plans = plans

    def _get_utils_module(self):
        """Get the appropriate utils module based on submodel_type."""
        if self.submodel_type == 'degp':
            from jetgp.wdegp import wdegp_utils
            return wdegp_utils
        elif self.submodel_type == 'ddegp':
            from jetgp.full_ddegp import wddegp_utils
            return wddegp_utils
        elif self.submodel_type == 'gddegp':
            from jetgp.full_gddegp import wgddegp_utils
            return wgddegp_utils

    def _check_full_predict_compat(self):
        """Enforce safe-transfer assumptions for ``predict(mode='full')``.

        Requires every submodel to share identical ``y_train[0]`` (so both the
        weighted and full models compute the same y-normalization statistics)
        and identical ``der_indices`` (so we can union observations per
        component without re-mapping derivative types).
        """
        y_func_ref = np.asarray(self.y_train_input[0][0])
        for k in range(1, self.num_submodels):
            if not np.allclose(np.asarray(self.y_train_input[k][0]), y_func_ref):
                raise ValueError(
                    "predict(mode='full') requires every submodel's y_train[0] "
                    f"to be identical; submodel {k} differs from submodel 0."
                )
            if self.der_indices[k] != self.der_indices[0]:
                raise ValueError(
                    "predict(mode='full') requires every submodel to share the "
                    "same der_indices."
                )
        return y_func_ref

    def _union_degp_derivs(self):
        """Union per-component (point -> value) observations across submodels.

        Returns
        -------
        full_locs : list of list of int
        full_y_derivs : list of ndarray (n_obs, 1)
        full_noise : list of ndarray (n_obs,)
            Known noise of each derivative (empty list without sigma_data).
        """
        n_components = len(self.flattened_der_indices[0])
        noise = None if self.sigma_data is None else self._noise_by_component(self.sigma_data)
        full_locs = []
        full_y_derivs = []
        full_noise = []
        for comp in range(n_components):
            merged = {}
            merged_noise = {}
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
                    if noise is not None:
                        merged_noise[pt] = noise[k][comp + 1][local_i]
            sorted_pts = sorted(merged.keys())
            full_locs.append(sorted_pts)
            full_y_derivs.append(
                np.array([merged[p] for p in sorted_pts], dtype=float).reshape(-1, 1)
            )
            if noise is not None:
                full_noise.append(np.array([merged_noise[p] for p in sorted_pts], dtype=float))
        return full_locs, full_y_derivs, full_noise

    def _build_full_predict_model(self):
        """Build a non-weighted full model over the union of submodel observations.

        Used by ``predict(mode='full')`` to run a single dense GP prediction
        using the WDEGP-optimized hyperparameters, bypassing the submatrix
        approximation at inference time. Supports DEGP, DDEGP, and GDDEGP
        submodel types.
        """
        smoothness_param = getattr(self.kernel_factory, 'alpha', None)
        y_func_ref = self._check_full_predict_compat()
        # Known noise in original units, in the full model's order: the values, then each derivative
        noise = None if self.sigma_data is None else self._noise_by_component(self.sigma_data)

        def known_noise(derivatives):
            return None if noise is None else np.concatenate([noise[0][0]] + derivatives)

        if self.submodel_type == 'degp':
            full_locs, full_y_derivs, full_noise = self._union_degp_derivs()
            y_train_full = [y_func_ref.reshape(-1, 1)] + full_y_derivs

            from jetgp.full_degp.degp import degp
            return degp(
                self.x_train_input,
                y_train_full,
                n_order=self.n_order,
                n_bases=self.n_bases,
                der_indices=self.der_indices[0],
                derivative_locations=full_locs,
                normalize=self.normalize,
                sigma_data=known_noise(full_noise),
                kernel=self.kernel,
                kernel_type=self.kernel_type,
                smoothness_parameter=smoothness_param,
            )

        if self.submodel_type == 'ddegp':
            full_locs, full_y_derivs, full_noise = self._union_degp_derivs()
            y_train_full = [y_func_ref.reshape(-1, 1)] + full_y_derivs

            # self.rays was normalized in place during _normalize_data; recover.
            if self.normalize:
                raw_rays = self.rays * self.sigmas_x.flatten()[:, None]
            else:
                raw_rays = self.rays

            from jetgp.full_ddegp.ddegp import ddegp
            return ddegp(
                self.x_train_input,
                y_train_full,
                n_order=self.n_order,
                der_indices=self.der_indices[0],
                rays=raw_rays,
                derivative_locations=full_locs,
                normalize=self.normalize,
                sigma_data=known_noise(full_noise),
                kernel=self.kernel,
                kernel_type=self.kernel_type,
                smoothness_parameter=smoothness_param,
            )

        if self.submodel_type == 'gddegp':
            # GDDEGP: concatenate per-direction (rays, locations, y) across submodels.
            # We require all submodels to have the same number of direction types.
            n_dirs_ref = len(self.rays_list[0])
            for k in range(1, self.num_submodels):
                if len(self.rays_list[k]) != n_dirs_ref:
                    raise ValueError(
                        "predict(mode='full') requires every GDDEGP submodel to "
                        "define the same number of direction types."
                    )

            sigmas_x_flat = self.sigmas_x.flatten()[:, None] if self.normalize else None

            full_rays_list = []
            full_locs = []
            full_y_per_dir = []
            full_noise = []
            for dir_idx in range(n_dirs_ref):
                rays_parts = []
                locs_parts = []
                y_parts = []
                for sm_idx in range(self.num_submodels):
                    sm_rays = self.rays_list[sm_idx][dir_idx]
                    if self.normalize:
                        sm_rays = sm_rays * sigmas_x_flat  # inverse of normalize_directions_2
                    rays_parts.append(sm_rays)
                    locs_parts.extend(self.derivative_locations[sm_idx][dir_idx])
                    y_parts.append(
                        np.asarray(self.y_train_input[sm_idx][dir_idx + 1]).reshape(-1, 1)
                    )
                full_rays_list.append(np.hstack(rays_parts))
                full_locs.append(locs_parts)
                full_y_per_dir.append(np.vstack(y_parts))
                if noise is not None:
                    full_noise.extend(parts[dir_idx + 1] for parts in noise)

            y_train_full = [y_func_ref.reshape(-1, 1)] + full_y_per_dir

            from jetgp.full_gddegp.gddegp import gddegp
            return gddegp(
                self.x_train_input,
                y_train_full,
                n_order=self.n_order,
                rays_list=full_rays_list,
                der_indices=self.der_indices[0],
                derivative_locations=full_locs,
                n_bases=2 * self.n_bases,
                normalize=self.normalize,
                sigma_data=known_noise(full_noise),
                kernel=self.kernel,
                kernel_type=self.kernel_type,
                smoothness_parameter=smoothness_param,
            )

        raise NotImplementedError(
            f"predict(mode='full') not implemented for submodel_type="
            f"'{self.submodel_type}'."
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
        return self.optimizer.optimize_hyperparameters(*args, **kwargs)
    
    @blas_limited
    def predict(
        self,
        X_test,
        length_scales,
        calc_cov=False,
        return_deriv=False,
        return_submodels=False,
        rays_predict=None,
        derivs_to_predict=None,
        mode="weighted",
    ):
        """
        Compute posterior predictive mean and (optionally) covariance at test points.
    
        Parameters
        ----------
        X_test : ndarray of shape (n_test, n_features)
            Test input points.
        length_scales : ndarray
            Log-scaled kernel hyperparameters including noise level.
        calc_cov : bool, default=False
            If True, also compute and return predictive covariance.
        return_deriv : bool, default=False
            If True, also predict derivatives (requires rays_predict for GDDEGP).
        return_submodels : bool, default=False
            If True, return submodel-specific contributions.
        rays_predict : list of ndarray, optional
            For 'gddegp' mode with return_deriv=True: rays at test points.
            rays_predict[dir_idx] has shape (d, n_test).
        derivs_to_predict : list, optional
            Specific derivatives to predict. Can include derivatives not present in the
            training set of any submodel — each submodel constructs K_* from kernel
            derivatives directly. If None, defaults to all derivatives up to
            n_order; required for 'gddegp' submodels.
        mode : str, default='weighted'
            - 'weighted': standard WDEGP inference via weighted sum of submodels.
            - 'full': build a dense full model on the union of all submodel
              observations and predict with the WDEGP-optimized hyperparameters.
              Bypasses the submatrix approximation at inference time. Requires
              every submodel to share the same ``y_train[0]`` and
              ``der_indices``. The full model is built once and cached.

        Returns
        -------
        y_val : ndarray
            Predicted mean values. Shape depends on return_deriv.
        y_var : ndarray, optional
            Predictive variances (only if calc_cov=True).
        submodel_vals : list of ndarrays, optional
            Submodel predictions (only if return_submodels=True).
        submodel_cov : list of ndarrays, optional
            Submodel variances (only if calc_cov and return_submodels are True).
        """
        import warnings

        if mode == "full":
            if self._full_predict_model is None:
                self._full_predict_model = self._build_full_predict_model()
            if return_submodels:
                warnings.warn(
                    "return_submodels is ignored when mode='full'.", UserWarning
                )
            full_kwargs = dict(
                calc_cov=calc_cov,
                return_deriv=return_deriv,
                derivs_to_predict=derivs_to_predict,
            )
            if self.submodel_type == 'gddegp':
                full_kwargs['rays_predict'] = rays_predict
            elif rays_predict is not None:
                warnings.warn(
                    f"rays_predict is ignored for submodel_type="
                    f"'{self.submodel_type}' when mode='full'.",
                    UserWarning,
                )
            return self._full_predict_model.predict(
                X_test, length_scales, **full_kwargs
            )
        elif mode != "weighted":
            raise ValueError(
                f"mode must be 'weighted' or 'full', got '{mode}'."
            )

        gp_utils = self._get_utils_module()

        ell = length_scales[:-1]
        sigma_n = length_scales[-1]
        n_test = X_test.shape[0]
        n_train = self.x_train.shape[0]
        
        # =========================================================================
        # Validation checks for rays_predict parameter
        # =========================================================================
        
        # Check 1: Warning when rays_predict provided but return_deriv=False
        if not return_deriv and rays_predict is not None:
            warnings.warn(
                "rays_predict provided but return_deriv=False. "
                "The rays will be ignored.",
                UserWarning
            )
        
        # Check 2: Handle missing rays_predict for GDDEGP/DDEGP with return_deriv=True
        if return_deriv and rays_predict is None:
            if self.submodel_type == 'gddegp':
                # Determine number of ray directions from training
                n_rays = len(self.global_rays)
                warnings.warn(
                    f"No rays_predict provided for GDDEGP with return_deriv=True. "
                    f"Using coordinate axes as default prediction rays ({n_rays} directions).",
                    UserWarning
                )
                # Build default coordinate axis rays
                rays_predict = []
                for i in range(n_rays):
                    axis_idx = i % self.n_bases
                    ray_array = np.zeros((self.n_bases, n_test))
                    ray_array[axis_idx, :] = 1.0
                    rays_predict.append(ray_array)
                    
            elif self.submodel_type == 'ddegp':
                # DDEGP uses global rays, no rays_predict needed
                pass
        
        # Check 3: Validate rays_predict structure when provided and return_deriv=True
        if return_deriv and rays_predict is not None:
            if self.submodel_type == 'gddegp':
                # Validate number of ray directions
                n_expected_rays = len(self.global_rays)
                if len(rays_predict) != n_expected_rays:
                    raise ValueError(
                        f"Number of prediction ray directions ({len(rays_predict)}) "
                        f"does not match training ray directions ({n_expected_rays})"
                    )
                
                # Validate each ray array
                for i, ray_array in enumerate(rays_predict):
                    if not isinstance(ray_array, np.ndarray):
                        raise TypeError(
                            f"rays_predict[{i}] must be a numpy ndarray, "
                            f"got {type(ray_array).__name__}"
                        )
                    if ray_array.ndim != 2:
                        raise ValueError(
                            f"rays_predict[{i}] must be 2-dimensional, "
                            f"got {ray_array.ndim} dimensions"
                        )
                    if ray_array.shape[0] != self.dim:
                        raise ValueError(
                            f"rays_predict[{i}] has {ray_array.shape[0]} rows, "
                            f"expected {self.dim} (number of input dimensions)"
                        )
                    if ray_array.shape[1] != n_test:
                        raise ValueError(
                            f"rays_predict[{i}] has {ray_array.shape[1]} columns, "
                            f"expected {n_test} (number of test points)"
                        )
                        
            elif self.submodel_type == 'ddegp':
                # For DDEGP, rays_predict should match global rays structure
                if not isinstance(rays_predict, np.ndarray):
                    raise TypeError(
                        f"rays_predict for DDEGP must be a numpy ndarray, "
                        f"got {type(rays_predict).__name__}"
                    )
                if rays_predict.shape[0] != self.dim:
                    raise ValueError(
                        f"rays_predict has {rays_predict.shape[0]} rows, "
                        f"expected {self.dim} (number of input dimensions)"
                    )
                    
            elif self.submodel_type == 'degp':
                # DEGP doesn't use rays, warn if provided
                warnings.warn(
                    "rays_predict provided but submodel_type='degp' does not use rays. "
                    "The rays will be ignored.",
                    UserWarning
                )
        
        # =========================================================================
        # End of validation checks
        # =========================================================================
        
        # Normalize test inputs
        if self.normalize:
            X_test_norm = utils.normalize_x_data_test(X_test, self.sigmas_x, self.mus_x)
            if rays_predict is not None and self.submodel_type == 'gddegp':
                rays_predict = utils.normalize_directions_2(
                    self.sigmas_x, rays_predict)
        else:
            X_test_norm = X_test
        
        x_train = self.x_train_normalized if self.normalize else self.x_train
    
        # Determine which derivatives to predict across submodels
        if return_deriv:
            if derivs_to_predict is not None:
                common_derivs = derivs_to_predict
            else:
                if self.submodel_type in ('gddegp', 'wgddegp'):
                    raise ValueError(
                        "derivs_to_predict and rays_predict must be provided explicitly "
                        "for WDEGP with GDDEGP submodels when return_deriv=True, "
                        "because the length of rays_predict must match derivs_to_predict."
                    )
                # Default: predict all derivatives within n_bases and n_order,
                # deterministically sorted by total derivative order
                common_derivs = utils.flatten_der_indices(
                    utils.gen_OTI_indices(self.n_bases, self.n_order)
                )

            # Determine prediction order from requested derivatives
            required_order = max(
                sum(pair[1] for pair in deriv_spec)
                for deriv_spec in common_derivs
            )
            predict_order = max(required_order, self.n_order)

            if predict_order > self.n_order:
                if self.submodel_type == 'degp' or self.submodel_type == 'ddegp':
                    predict_oti = get_oti_module(self.n_bases, predict_order)
                elif self.submodel_type == 'gddegp':
                    predict_oti = get_oti_module(2 * self.n_bases, predict_order)
                smoothness_param = getattr(self.kernel_factory, 'alpha', None)
                predict_kernel_factory = KernelFactory(
                    dim=self.dim,
                    normalize=self.normalize,
                    differences_by_dim=self.differences_by_dim,
                    n_order=predict_order,
                    smoothness_parameter=smoothness_param,
                    oti_module=predict_oti,
                    sparse_diffs=(self.submodel_type == 'degp')
                )
                predict_kernel_func = predict_kernel_factory.create_kernel(
                    kernel_name=self.kernel, kernel_type=self.kernel_type
                )
            else:
                predict_oti = self.oti
                predict_kernel_func = self.kernel_func

            self.powers_predict = utils.build_companion_array_predict(
                self.n_bases, predict_order, common_derivs)
        else:
            common_derivs = []
            self.powers_predict = None
            predict_order = self.n_order
            predict_oti = self.oti
            predict_kernel_func = self.kernel_func
    
        # Train-only quantities, computed once. OTI kernel_func reuses internal
        # buffers, so each phi is copied before the next kernel_func call.
        phi_train_train = self.kernel_func(self.differences_by_dim, ell).copy()
        if self.n_order == 0:
            self.n_bases_rays = 0
            phi_exp_train_train = phi_train_train.real
            phi_exp_train_train = phi_exp_train_train[np.newaxis, :, :]
        else:
            self.n_bases_rays = phi_train_train.get_active_bases()[-1]
            phi_exp_train_train = phi_train_train.get_all_derivs(self.n_bases_rays, 2 * self.n_order)

        # With n_order == 0 only the first submodel is used, unweighted.
        submodels = [0] if self.n_order == 0 else list(range(self.num_submodels))
        weighted = self.num_submodels > 1 and self.n_order > 0
        if self.num_submodels == 1 and return_submodels and (self.n_order > 0 or calc_cov):
            raise ValueError('Cannot return submodels for a single model')

        # Per-submodel factorization, once for all test points.
        alphas, explained = [], []
        for i in submodels:
            K = gp_utils.rbf_kernel(
                phi_train_train, phi_exp_train_train, self.n_order, self.n_bases,
                self.flattened_der_indices[i], self.powers[i],
                index=self.derivative_locations[i]
            )
            nugget.add(K)
            K.flat[::K.shape[0] + 1] += (10 ** sigma_n) ** 2 * (
                1.0 if self.submodel_noise_scale is None else self.submodel_noise_scale[i])
            if self.submodel_noise_sq is not None:
                K.flat[::K.shape[0] + 1] += self.submodel_noise_sq[i]  # known noise (sigma_data)
            try:
                L, low = cho_factor(K, lower=True)
                alphas.append(cho_solve((L, low), self.y_train_normalized[i]))
                explained.append(utils.explained_variance_fn(L, low) if calc_cov else None)
            except Exception:
                alphas.append(np.linalg.solve(K, self.y_train_normalized[i]))
                print('Warning: Cholesky decomposition failed, using standard solve.')
                explained.append(utils.explained_variance_fn(K=K) if calc_cov else None)

        # Training points whose weights add up to each submodel's weight: its derivative points.
        # Points without derivatives (in every submodel only through their value) share their
        # weight equally, so the submodel weights still sum to one.
        weight_points = []
        for i in submodels:
            unique_indices = set()
            for subindex in self.derivative_locations[i]:
                unique_indices.update(subindex)
            weight_points.append(sorted(unique_indices))
        owned = set().union(*weight_points)
        shared_points = [j for j in range(self.num_points) if j not in owned]

        n_outputs = 1 + len(common_derivs)
        directional = self.submodel_type in ('gddegp', 'ddegp')
        per_point_rays = self.submodel_type == 'gddegp' and rays_predict is not None

        def rays_at(rows):
            return [R[:, rows] for R in rays_predict] if per_point_rays else rays_predict

        def prior_diagonals(sub):
            """Prior variances at X_test[sub], one (n_outputs, n_sub) array per submodel."""
            n_sub = sub.stop - sub.start
            diffs_test_test = self._compute_test_test_differences(
                X_test_norm[sub], return_deriv, rays_at(sub),
                predict_order=predict_order, predict_oti=predict_oti
            )
            phi_test_test = predict_kernel_func(diffs_test_test, ell).copy()
            if predict_order == 0:
                phi_exp_test_test = phi_test_test.real[np.newaxis, :, :]
            else:
                phi_exp_test_test = phi_test_test.get_all_derivs(
                    self.n_bases_rays, 2 * predict_order)
            diagonals = []
            for i in submodels:
                locs = ([list(range(n_sub))] * len(self.derivative_locations[i])
                        if return_deriv else None)
                K_ss = gp_utils.rbf_kernel_predictions(
                    phi_test_test, phi_exp_test_test, predict_order, self.n_bases_rays,
                    self.flattened_der_indices[i], self.powers[i],
                    return_deriv=return_deriv,
                    index=locs,
                    common_derivs=common_derivs,
                    calc_cov=True,
                    powers_predict=self.powers_predict
                )
                diagonals.append(np.diag(K_ss).reshape(n_outputs, n_sub))
            return diagonals

        # The kernels see only differences of inputs, so the prior variances are the same at
        # every test point unless per-point rays differ: then compute them once.
        constant_prior = utils.rays_same_at_every_point(
            rays_predict if per_point_rays else None)
        prior_at_one_point = []

        def block_outputs(rows):
            """Weighted mean and standard deviation (and per-submodel ones) at X_test[rows]."""
            X_rows = X_test_norm[rows]
            n_rows = rows.stop - rows.start
            if weighted:
                weights_matrix = gp_utils.determine_weights(
                    self.differences_by_dim, self._compute_weight_differences(X_rows, x_train),
                    ell, self.kernel_func, sigma_n
                )
            diffs_train_test = self._compute_train_test_differences(
                x_train, X_rows, return_deriv, rays_at(rows),
                predict_order=predict_order, predict_oti=predict_oti
            )
            phi_train_test = predict_kernel_func(diffs_train_test, ell).copy()
            if predict_order > 0:
                phi_exp_train_test = phi_train_test.get_all_derivs(
                    self.n_bases_rays, 2 * predict_order if return_deriv else predict_order)
            else:
                phi_exp_train_test = phi_train_test.real[np.newaxis, :, :]

            # Prior variances: diagonal of the test covariance, at one point or in sub-blocks.
            priors = [[] for _ in submodels]
            if calc_cov and constant_prior:
                if not prior_at_one_point:
                    prior_at_one_point.extend(
                        prior_diagonals(slice(rows.start, rows.start + 1)))
                priors = [[np.repeat(p, n_rows, axis=1)] for p in prior_at_one_point]
            elif calc_cov:
                for start in range(rows.start, rows.stop, diag_block):
                    sub = slice(start, min(start + diag_block, rows.stop))
                    for k, diagonal in enumerate(prior_diagonals(sub)):
                        priors[k].append(diagonal)

            y_val, y_std, sub_vals, sub_stds = 0, 0, [], []
            for k, i in enumerate(submodels):
                K_s = gp_utils.rbf_kernel_predictions(
                    phi_train_test, phi_exp_train_test, predict_order, self.n_bases_rays,
                    self.flattened_der_indices[i], self.powers[i],
                    return_deriv=return_deriv,
                    index=self.derivative_locations[i],
                    common_derivs=common_derivs,
                    powers_predict=self.powers_predict
                )
                if self.submodel_type == 'gddegp':
                    K_s = K_s.T
                f_mean = (K_s.T @ alphas[k]).reshape(-1, 1)
                if self.normalize:
                    if return_deriv:
                        transform = (utils.transform_predictions_directional if directional
                                     else utils.transform_predictions)
                        f_mean = transform(f_mean, self.mu_y, self.sigma_y, self.sigmas_x,
                                           common_derivs, X_test[rows])
                    else:
                        f_mean = self.mu_y + f_mean * self.sigma_y
                mean_k = f_mean.reshape(n_outputs, n_rows)
                std_k = None
                if calc_cov:
                    f_var = np.concatenate(priors[k], axis=1).ravel() - explained[k](K_s)
                    if self.normalize and return_deriv and not directional:
                        # Partial derivatives: divide by the input scales, as the means do.
                        f_var = utils.transform_var(f_var, self.sigma_y, self.sigmas_x,
                                                    common_derivs, n_rows)
                    elif self.normalize:
                        f_var = utils.transform_var_directional(f_var, self.sigma_y)
                    else:
                        f_var = np.abs(f_var)
                    std_k = np.sqrt(f_var).reshape(n_outputs, n_rows)
                if weighted:
                    weight = np.zeros(weights_matrix.shape[0])
                    for idx in weight_points[k]:
                        weight += weights_matrix[:, idx]
                    if shared_points:
                        weight += weights_matrix[:, shared_points].sum(axis=1) / len(submodels)
                    sub_vals.append(mean_k)
                    sub_stds.append(std_k)
                    y_val += mean_k * weight
                    if calc_cov:
                        y_std += std_k * weight
                else:
                    y_val, y_std = mean_k, std_k
            return y_val, y_std, sub_vals, sub_stds

        # Test points in blocks, so memory stays within utils.PREDICT_MEMORY_BYTES
        # whatever the number of test points: the train-test differences, the weight
        # differences and the kernel all scale with the number of test points.
        oti_bases = 2 * self.n_bases if self.submodel_type == 'gddegp' else self.n_bases
        n_coef = utils.n_oti_coefficients(oti_bases, 2 * max(predict_order, self.n_order))
        n_obs = max(np.size(self.y_train_normalized[i]) for i in submodels)
        block = utils.predict_block_size(n_train, n_coef, 2 * self.dim, n_obs, n_outputs)
        diag_block = utils.diag_block_size(n_coef, self.dim, n_outputs)
        results = [block_outputs(slice(s, min(s + block, n_test)))
                   for s in range(0, n_test, block)]
        y_val = np.concatenate([r[0] for r in results], axis=1)
        y_std = np.concatenate([r[1] for r in results], axis=1) if calc_cov else None

        if self.n_order == 0:
            return (y_val, y_std ** 2) if calc_cov else y_val
        if self.num_submodels == 1:
            return (y_val, y_std ** 2) if calc_cov else y_val
        if return_submodels:
            submodel_vals = [np.concatenate([r[2][k] for r in results], axis=1)
                             for k in range(len(submodels))]
            if calc_cov:
                submodel_cov = [np.concatenate([r[3][k] for r in results], axis=1) ** 2
                                for k in range(len(submodels))]
                return (y_val, y_std ** 2, submodel_vals, submodel_cov)
            return (y_val, submodel_vals)
        return (y_val, y_std ** 2) if calc_cov else y_val

    def _compute_train_test_differences(self, x_train, X_test, return_deriv, rays_predict,
                                         submodel_idx=0, predict_order=None, predict_oti=None):
        """Compute train-test differences based on submodel_type."""
        p_order = predict_order if predict_order is not None else self.n_order
        p_oti = predict_oti if predict_oti is not None else self.oti
        if self.submodel_type == 'degp':
            from jetgp.wdegp import wdegp_utils
            return wdegp_utils.differences_by_dim_func(
                x_train, X_test, p_order, p_oti, return_deriv=return_deriv
            )
        elif self.submodel_type == 'ddegp':
            from jetgp.full_ddegp import wddegp_utils
            deriv_locs_test = [list(range(len(X_test)))] * self.rays.shape[1] if return_deriv else None
            return wddegp_utils.differences_by_dim_func(
                x_train, X_test,
                self.rays,
                p_order,
                p_oti,
                return_deriv=return_deriv
            )
        elif self.submodel_type == 'gddegp':
            from jetgp.full_gddegp import gddegp_utils
            n_dirs = len(self.global_rays)
            rays_test = rays_predict if return_deriv and rays_predict is not None else None
            deriv_locs_test = [list(range(len(X_test)))] * n_dirs if return_deriv else None
            return gddegp_utils.differences_by_dim_func(
                x_train, X_test,
                self.global_rays, rays_test,
                self.global_derivative_locations, deriv_locs_test,
                p_order,
                p_oti,
                return_deriv=return_deriv
            )

    def _compute_weight_differences(self, X_test, x_train):
        """Compute differences for weight calculation (always without derivatives)."""
        if self.submodel_type == 'degp':
            from jetgp.wdegp import wdegp_utils
            return wdegp_utils.differences_by_dim_func(X_test, x_train, 0,self.oti, return_deriv=False)
        elif self.submodel_type == 'ddegp':
            from jetgp.full_ddegp import wddegp_utils
            return wddegp_utils.differences_by_dim_func(
                X_test, x_train, self.rays, 0,self.oti, return_deriv=False
            )
        elif self.submodel_type == 'gddegp':
            from jetgp.full_gddegp import wgddegp_utils
            return wgddegp_utils.differences_by_dim_func(
                X_test, x_train, None, None, None, None, 0,self.oti, return_deriv=False
            )

    def _compute_test_test_differences(self, X_test, return_deriv, rays_predict,
                                        submodel_idx=0, predict_order=None, predict_oti=None):
        """Compute test-test differences for covariance."""
        p_order = predict_order if predict_order is not None else self.n_order
        p_oti = predict_oti if predict_oti is not None else self.oti
        if self.submodel_type == 'degp':
            from jetgp.wdegp import wdegp_utils
            return wdegp_utils.differences_by_dim_func(
                X_test, X_test, p_order, p_oti, return_deriv=return_deriv
            )
        elif self.submodel_type == 'ddegp':
            from jetgp.full_ddegp import wddegp_utils
            deriv_locs = [list(range(len(X_test)))] * self.rays.shape[1] if return_deriv else None
            return wddegp_utils.differences_by_dim_func(
                X_test, X_test,
                self.rays,
                p_order,
                p_oti,
                return_deriv=return_deriv
            )
        elif self.submodel_type == 'gddegp':
            from jetgp.full_gddegp import wgddegp_utils
            rays_test = rays_predict if return_deriv else None
            n_dirs = len(self.global_rays) if rays_test is None else len(rays_test)
            deriv_locs = [list(range(len(X_test)))] * n_dirs if return_deriv else None
            return wgddegp_utils.differences_by_dim_func(
                X_test, X_test,
                rays_test, rays_test,
                deriv_locs, deriv_locs,
                p_order,
                p_oti,
                return_deriv=return_deriv
            )