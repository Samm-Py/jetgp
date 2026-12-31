import numpy as np
from jetgp.threads import blas_limited
import jetgp.utils as utils
from jetgp.kernel_funcs.kernel_funcs import KernelFactory, get_oti_module
from jetgp.full_gddegp.optimizer import Optimizer
from jetgp.full_gddegp import gddegp_utils
from jetgp.full_gddegp.structured import TrainingStructure
from scipy.linalg import cho_solve, cho_factor, solve_triangular
from jetgp import nugget
import warnings

def check_ray_locations(flattened_der_indices, derivative_locations, n_ray_types, where=""):
    """
    Refuse derivatives listed at points where one of their ray types is not placed.

    GDDEGP places ray type t at the points of ``derivative_locations[t - 1]`` (with the columns of
    ``rays_list[t - 1]``). A derivative along ray type t listed at another point gets no ray
    there: its covariance row is (nearly) zero, the model cannot explain its value, and training
    contorts to absorb it (no error was raised before 2026-12-08).
    """
    for i, (spec, locs) in enumerate(zip(flattened_der_indices, derivative_locations)):
        for t, _ in spec:
            if t > n_ray_types or t > len(derivative_locations):
                raise ValueError(
                    f"{where}derivative {i} ({spec}) uses ray type {t}, but only {n_ray_types} "
                    f"ray arrays are given")
            placed = {int(p) for p in derivative_locations[t - 1]}
            missing = sorted({int(p) for p in locs} - placed)
            if missing:
                shown = ", ".join(map(str, missing[:8])) + (", ..." if len(missing) > 8 else "")
                raise ValueError(
                    f"{where}derivative {i} ({spec}) is listed at points [{shown}] where ray type "
                    f"{t} is not placed. Ray type {t} sits at the points of "
                    f"derivative_locations[{t - 1}] (with the columns of the ray array {t - 1}), so a "
                    f"derivative along it must be at a subset of those points.")


class gddegp:
    """
    Global Directional Derivative-Enhanced Gaussian Process (GDDEGP) model.

    Supports point-wise directional derivatives with unique rays per point,
    hypercomplex representation, and automatic normalization. Includes methods
    for training, prediction, and uncertainty quantification using kernel methods.

    Parameters
    ----------
    x_train : ndarray
        Training input data of shape (n_samples, n_features).
    y_train : list or ndarray
        Training targets or list of directional derivatives.
    n_order : int
        Maximum derivative order.
    rays_list : list of ndarray
        List of ray arrays. rays_list[i] has shape (d, len(derivative_locations[i])): ray
        type t (``rays_list[t - 1]``) is placed at the points of ``derivative_locations[t - 1]``,
        so every derivative along ray type t must be listed at a subset of those points (else
        ValueError). The usual layout, derivative t along ray type t, satisfies this.
    der_indices : list of lists
        Derivative multi-indices corresponding to each derivative term.
    derivative_locations : list of lists
        Which training points have which derivatives.
    n_bases : int, optional
        Override the OTI space size used in training. By default ``2 * n_ray_types`` (two
        bases per ray type, whatever the orders: higher-order and mixed derivatives along the
        same types need no more). ``predict`` grows the space when a call needs more ray
        slots. Pass explicitly when training on function values only (``der_indices=[]``)
        and you want a ray slot reserved, e.g. ``n_bases=2`` for active learning.
    normalize : bool, default=True
        Whether to normalize inputs and outputs.
    sigma_data : array-like, optional
        Known observation noise: one standard deviation per observation, in original units and in the
        order of ``y_train`` (the function values, then each derivative at its locations).
    kernel : str, default='SE'
        Kernel type ('SE', 'RQ', 'Matern', etc.).
    kernel_type : str, default='anisotropic'
        Kernel anisotropy ('anisotropic' or 'isotropic').
    smoothness_parameter : int, optional
        Smoothness p of the Matern kernel (nu = p + 1/2); default 1. Must be at least
        ``n_order``: the process has derivatives up to order p only (``ValueError``
        otherwise).
    normalization : dict, optional
        Fixed normalization statistics ``{"mu_x": (d,), "sigma_x": (d,), "mu_y": float,
        "sigma_y": float}`` to use instead of the training data's (``normalize=True`` only), as
        in DEGP: ``gddegp(..., normalization=old.normalization)`` keeps the units of ``old``.

    Notes
    -----
    The noise hyperparameter (last entry of ``params``) is the noise of a value, and of a
    derivative along unit directions in the model's inputs (divided by their training spread
    when ``normalize=True``). An observation of order a_t along rays r_t, as stored, gets noise
    ``sigma_n^2 * prod_t |r_t|^(2 a_t)`` (``noise_scale``), so the model does not depend on the
    units of the inputs and equals a DEGP on coordinate-axis rays.
    """

    def __init__(self, x_train, y_train, n_order, rays_list, der_indices,
                 derivative_locations=None, n_bases=None, normalize=True,
                 sigma_data=None, kernel="SE", kernel_type="anisotropic",
                 smoothness_parameter=None, normalization=None):

        if n_order > 0 and derivative_locations is None:
            import warnings
            # Count total number of derivative components across all orders
            n_derivs = sum(len(order_derivs) for order_derivs in der_indices)
            n_train = len(x_train)
            derivative_locations = [[i for i in range(n_train)] for _ in range(n_derivs)]
            warnings.warn(
                f"derivative_locations not provided. Assuming all {n_derivs} derivative(s) "
                f"are available at all {n_train} training point(s).",
                UserWarning
        )
            
        elif n_order == 0:
            # function values only: der_indices and derivative_locations may each be None or empty
            der_indices = [] if der_indices is None else der_indices
            derivative_locations = [] if derivative_locations is None else derivative_locations

        if normalization is not None and not normalize:
            raise ValueError("normalization needs normalize=True")
        if rays_list is None:
            # no ray types (a values-only model): the same as an empty list. Normalizing None
            # crashed, which also broke Posterior.add of new values to a values-only GDDEGP.
            rays_list = []
        # the inputs as given (original units); the attributes below are normalized copies
        self.x_train_input = np.asarray(x_train, dtype=float).copy()
        self.y_train_input = [np.asarray(y, dtype=float).copy() for y in y_train]
        self.rays_list_input = (None if rays_list is None
                                else [np.asarray(r, dtype=float).copy() for r in rays_list])
        self.sigma_data_input = (None if sigma_data is None
                                 else np.asarray(sigma_data, dtype=float).ravel().copy())
        self.normalization_input = normalization
        self.smoothness_parameter_input = smoothness_parameter
        self.x_train = x_train
        self.y_train = y_train
        self.sigma_data = sigma_data
        self.n_order = n_order
        self.max_order = n_order
        self.rays_list = rays_list
        self.dim = x_train.shape[1]
        self.num_points = x_train.shape[0]
        self.kernel = kernel
        self.kernel_type = kernel_type
        self.normalize = normalize
        self.derivative_locations = derivative_locations
        self.der_indices = der_indices

        # Flatten derivative indices first so we can size the OTI module correctly.
        # GDDEGP needs 2 OTI bases per direction type (one odd tag for X1, one even
        # tag for X2), so n_bases = 2 * n_direction_types by default.
        # An explicit n_bases can be passed to support function-only training
        # (der_indices=[]) while still reserving OTI space for derivative predictions.
        self.flattened_der_indices = utils.flatten_der_indices(der_indices)
        utils.check_training_data(y_train, derivative_locations, len(self.flattened_der_indices), len(x_train))
        if n_order > 0:
            check_ray_locations(self.flattened_der_indices, self.derivative_locations,
                                len(rays_list) if rays_list is not None else 0)
        if n_bases is not None:
            self.n_bases = n_bases
        else:
            # two OTI bases per ray type (tags 2t - 1 and 2t): higher-order and mixed entries
            # along the same types need no more (before 2026-12-08: 2 per derivative entry, up
            # to 18x slower training with second-order data)
            n_types = max([len(rays_list) if rays_list is not None else 0]
                          + [int(t) for spec in self.flattened_der_indices for t, _ in spec])
            self.n_bases = 2 * n_types
        self.oti = get_oti_module(self.n_bases, n_order)

        if normalize:
            stats = (None if normalization is None
                     else utils.normalization_arrays(normalization, x_train.shape[1]))
            self.y_train, self.mu_y, self.sigma_y, self.sigmas_x, self.mus_x, sigma_data = \
                utils.normalize_y_data_directional(
                    x_train, y_train, sigma_data, self.flattened_der_indices, stats=stats)
            self.rays_list = utils.normalize_directions_2(self.sigmas_x, self.rays_list)
            self.x_train = (utils.normalize_x_data_train(x_train) if stats is None else
                            utils.normalize_x_data_test(x_train, self.sigmas_x, self.mus_x))
        else:
            self.x_train = x_train
            self.y_train = utils.reshape_y_train(y_train)

        self.differences_by_dim = gddegp_utils.differences_by_dim_func(
            self.x_train, self.x_train, 
            self.rays_list, self.rays_list,
            self.derivative_locations, self.derivative_locations,
            n_order, self.oti, return_deriv=True
        )
        # Lets the kernel build the training squared distance from x_train and the rays
        # directly (jetgp.full_gddegp.structured) instead of from the difference arrays.
        self.difference_structure = (
            TrainingStructure(self.x_train, self.rays_list, self.derivative_locations,
                              self.n_bases)
            if n_order > 0 and self.rays_list else None)

        # Noise hyperparameter: the noise of a value, and of a derivative along unit
        # directions in the model's inputs (scaled by the training spread when normalize=True).
        # A derivative along rays r_t of orders a_t has noise sigma_n^2 * prod_t |r_t|^(2 a_t),
        # so it scales like the derivative: as DEGP's coordinate partials, and independent of
        # the input units.
        self.noise_scale = self._derivative_noise_scale()

        self.sigma_data = (
            np.zeros((self.y_train.shape[0], self.y_train.shape[0]))
            if sigma_data is None else np.diag(sigma_data)
        )
        self.sigma_data_sq_diag = (
            np.zeros(self.y_train.shape[0])
            if sigma_data is None
            else np.asarray(sigma_data) ** 2
        )

        self.kernel_factory = KernelFactory(
            dim=self.dim,
            normalize=self.normalize,
            n_order=self.max_order,
            differences_by_dim=self.differences_by_dim,
            smoothness_parameter=smoothness_parameter,
            oti_module=self.oti,
            sparse_diffs=False,
            difference_structure=self.difference_structure
        )
        self.kernel_func = self.kernel_factory.create_kernel(
            kernel_name=self.kernel,
            kernel_type=self.kernel_type
        )
        self.bounds = self.kernel_factory.bounds
        self.optimizer = Optimizer(self)

    def _derivative_noise_scale(self):
        """
        Factor on the noise hyperparameter for each training observation, in the order of
        y_train: 1 for values; prod_t |r_t(p)|^(2 a_t) for a derivative of order a_t along ray
        type t (rays as the model stores them: divided by sigmas_x when normalize=True).

        The ray of type t at point p is rays_list[t - 1] at p's position in
        derivative_locations[t - 1] (as the OTI tagging reads it). A point without that ray
        keeps the factor 1.
        """
        n = self.x_train.shape[0]
        parts = [np.ones(n)]
        if self.n_order > 0 and self.flattened_der_indices:
            norms = []
            for t, rays in enumerate(self.rays_list):
                locs = self.derivative_locations[t]
                lengths = np.linalg.norm(np.asarray(rays, dtype=float), axis=0)
                norms.append({int(p): float(lengths[j]) for j, p in enumerate(locs)})
            for spec, locs in zip(self.flattened_der_indices, self.derivative_locations):
                scale = np.ones(len(locs))
                for t, order in spec:
                    lengths = norms[t - 1] if t - 1 < len(norms) else {}
                    scale *= np.array([lengths.get(int(p), 1.0) for p in locs]) ** (2 * order)
                parts.append(scale)
        return np.concatenate(parts)

    @property
    def normalization(self):
        """The normalization statistics ``{"mu_x", "sigma_x", "mu_y", "sigma_y"}`` (None
        unless ``normalize=True``), the input form of the ``normalization`` argument."""
        if not self.normalize:
            return None
        return {"mu_x": np.ravel(self.mus_x).copy(), "sigma_x": np.ravel(self.sigmas_x).copy(),
                "mu_y": float(np.ravel(self.mu_y)[0]), "sigma_y": float(np.ravel(self.sigma_y)[0])}

    @blas_limited
    def optimize_hyperparameters(self, *args, **kwargs):
        """
        Run the optimizer to find the best kernel hyperparameters.
        Returns optimized hyperparameter vector.
        """
        self.params = self.optimizer.optimize_hyperparameters(*args, **kwargs)
        return self.params

    @blas_limited
    def predict(self, X_test, params, rays_predict=None, calc_cov=False,
                return_deriv=False, derivs_to_predict=None,
                return_full_cov=False):
        """
        Predict posterior mean and optional variance at test points.

        Parameters
        ----------
        X_test : ndarray
            Test input points of shape (n_test, n_features).
        params : ndarray
            Log-scaled kernel hyperparameters.
        rays_predict : list of ndarray, optional
            Rays at test points for derivative predictions.
        calc_cov : bool, default=False
            Whether to compute predictive variance.
        return_deriv : bool, default=False
            Whether to return derivative predictions.
        derivs_to_predict : list, optional
            Specific derivatives to predict. Can include derivatives not present in the
            training set — the cross-covariance K_* is constructed from kernel derivatives
            and does not require the requested derivative to have been observed during
            training. Each entry must be a valid derivative spec for the directions in
            rays_predict. Its order may be higher than n_order if the kernel has derivatives
            of that order.
            If None, defaults to all derivatives used in training.
        return_full_cov : bool, default=False
            If True, return the full posterior covariance matrix in addition to the
            reshaped marginal variances. Requires calc_cov=True. This is opt-in to
            preserve the existing predict return contract.

        Returns
        -------
        f_mean : ndarray
            Predictive mean vector.
        f_var : ndarray, optional
            Predictive variance vector (only if calc_cov=True).

        Notes
        -----
        Test points are processed in blocks sized by ``jetgp.utils.PREDICT_MEMORY_BYTES``
        (256 MB by default), so memory does not grow with the number of test points, and
        variances need only the diagonal of the test covariance: computed once when every
        test point has the same rays (or none), else in small blocks.
        ``return_full_cov=True`` needs every pair of test points at once and is not split.
        """

        n_predict = X_test.shape[0]

        # Handle missing rays_predict when derivatives are requested
        if return_deriv and rays_predict is None:
            n_rays = len(self.flattened_der_indices)

            warnings.warn(
                f"No rays_predict provided for derivative predictions. "
                f"Predictions will be made along coordinate axes: "
                f"[1,0,0,...], [0,1,0,...], etc. for {n_rays} directional derivative(s).",
                UserWarning
            )

            # Construct coordinate axis rays for each entry in flattened_der_indices
            # Each ray array has shape (n_bases, n_predict)
            rays_predict = []
            for i in range(n_rays):
                # Cycle through coordinate axes if more rays than dimensions
                axis_idx = i % self.dim
                ray_array = np.zeros((self.dim, n_predict))
                ray_array[axis_idx, :] = 1.0
                rays_predict.append(ray_array)

        # Warn if rays provided but not needed
        if not return_deriv and rays_predict is not None:
            warnings.warn(
                "rays_predict was provided but return_deriv=False. "
                "The provided rays will be ignored.",
                UserWarning
            )

        # Validate rays_predict structure when predicting derivatives
        if return_deriv and rays_predict is not None:
            # More prediction rays than the training space holds: predict grows the OTI
            # space below (two bases per ray slot), as it does for higher orders.

            # Check shape of each ray array
            for i, ray_array in enumerate(rays_predict):
                if not isinstance(ray_array, np.ndarray):
                    raise TypeError(
                        f"Ray array {i} must be a numpy ndarray, got {type(ray_array).__name__}."
                    )

                if ray_array.ndim != 2:
                    raise ValueError(
                        f"Ray array {i} must be 2-dimensional, got {ray_array.ndim} dimensions."
                    )

                if ray_array.shape[0] != self.dim:
                    raise ValueError(
                        f"Ray array {i} has {ray_array.shape[0]} rows, expected {self.n_bases} "
                        f"(one per spatial dimension)."
                    )

                if ray_array.shape[1] != n_predict:
                    raise ValueError(
                        f"Ray array {i} has {ray_array.shape[1]} columns, expected {n_predict} "
                        f"(one per test point)."
                    )

        length_scales = params[:-1]
        sigma_n = params[-1]

        # Set up derivative prediction configuration
        if return_deriv:
            if derivs_to_predict is not None:
                common_derivs = derivs_to_predict
            else:
                common_derivs = self.flattened_der_indices

            # Every requested derivative needs the ray array of its direction
            highest = max(int(t) for spec in common_derivs for t, _ in spec)
            if highest > len(rays_predict):
                raise ValueError(
                    f"A derivative along ray type {highest} was requested, but rays_predict has "
                    f"{len(rays_predict)} ray array(s): it needs one per ray type, up to the highest "
                    f"type in derivs_to_predict."
                )

            # Determine prediction order from requested derivatives
            required_order = max(
                sum(pair[1] for pair in deriv_spec)
                for deriv_spec in common_derivs
            )
            predict_order = max(required_order, self.n_order)
            # two OTI bases per prediction ray slot; the training space may hold fewer
            predict_bases = max([self.n_bases, 2 * len(rays_predict)]
                                + [2 * int(t) for spec in common_derivs for t, _ in spec])

            if predict_order > self.n_order or predict_bases > self.n_bases:
                predict_oti = get_oti_module(predict_bases, predict_order)
                smoothness_param = getattr(self.kernel_factory, 'alpha', None)
                predict_kernel_factory = KernelFactory(
                    dim=self.dim,
                    normalize=self.normalize,
                    differences_by_dim=self.differences_by_dim,
                    n_order=predict_order,
                    smoothness_parameter=smoothness_param,
                    oti_module=predict_oti,
                    sparse_diffs=False
                )
                predict_kernel_func = predict_kernel_factory.create_kernel(
                    kernel_name=self.kernel, kernel_type=self.kernel_type
                )
            else:
                predict_oti = self.oti
                predict_kernel_func = self.kernel_func
        else:
            common_derivs = []
            predict_order = self.n_order
            predict_bases = self.n_bases
            predict_oti = self.oti
            predict_kernel_func = self.kernel_func

        # Check for cached Cholesky from optimizer
        _cache_hit = (
            hasattr(self, '_cached_params')
            and self._cached_params is not None
            and np.array_equal(self._cached_params, params)
        )

        if _cache_hit:
            L = self._cached_L
            low = self._cached_low
            alpha = self._cached_alpha
            cho_solve_failed = False
        else:
            # Build training kernel matrix
            phi_train = self.kernel_func(self.differences_by_dim, length_scales)
            if self.n_order == 0:
                # Use a local variable so self.n_bases (which may have been set
                # explicitly for derivative *prediction*) is never overwritten.
                train_n_bases = 0
                phi_exp_train = phi_train.real
                phi_exp_train = phi_exp_train[np.newaxis,:,:]
            else:
                # Respect the configured GDDEGP directional slot count. The OTI
                # kernel algebra may report many active scalar basis tags when a
                # direction is dense in the ambient coordinates, but that should
                # not expand the model beyond the number of trained directional
                # slots.
                train_n_bases = self.n_bases
                phi_exp_train = phi_train.get_all_derivs(train_n_bases, 2 * self.n_order)

            # Placeholder for powers (GDDEGP doesn't use sign powers like DEGP/DDEGP)
            powers = [0] * (len(self.flattened_der_indices) + 1)

            K = gddegp_utils.rbf_kernel(
                phi_train, phi_exp_train, self.n_order, train_n_bases,
                self.flattened_der_indices,
                index=self.derivative_locations
            )
            nugget.add(K)
            K.flat[::K.shape[0] + 1] += (10 ** sigma_n) ** 2 * self.noise_scale
            K += self.sigma_data ** 2
            self.K_train = K
            # Solve linear system
            try:
                cho_solve_failed = False
                L, low = cho_factor(K, lower=True)
                alpha = cho_solve((L, low), self.y_train)
            except:
                cho_solve_failed = True
                alpha = np.linalg.solve(K, self.y_train)
                print('Warning: Cholesky decomposition failed via scipy, using standard np solve instead.')

        # Normalize test inputs and rays
        rays_test = rays_predict
        if return_full_cov and not calc_cov:
            raise ValueError("return_full_cov=True requires calc_cov=True.")
        if self.normalize:
            X_test = utils.normalize_x_data_test(X_test, self.sigmas_x, self.mus_x)

        if not return_deriv:
            rays_test = None
        elif self.normalize:
            rays_test = utils.normalize_directions_2(self.sigmas_x, rays_test)

        n = X_test.shape[0]
        num_derivs = 1 + len(common_derivs)

        def rays_at(rows):
            return None if rays_test is None else [R[:, rows] for R in rays_test]

        def locations_at(rows):
            n_rows = rows.stop - rows.start
            return ([list(range(n_rows)) for _ in common_derivs]
                    if return_deriv else None)

        def ray_locations_at(rows):
            """Where each prediction ray type is placed: every row. One list per ray array, however many
            derivatives are requested (``locations_at`` has one per derivative)."""
            n_rows = rows.stop - rows.start
            return [list(range(n_rows)) for _ in rays_test] if return_deriv else None

        def train_test_cov(rows):
            """Covariance (n_obs x outputs) between the training data and the outputs at rows."""
            diff = gddegp_utils.differences_by_dim_func(
                self.x_train, X_test[rows],
                self.rays_list, rays_at(rows),
                self.derivative_locations, ray_locations_at(rows),
                predict_order, predict_oti, return_deriv=return_deriv
            )
            phi = predict_kernel_func(diff, length_scales)
            if predict_order > 0:
                phi_exp = phi.get_all_derivs(
                    predict_bases, 2 * predict_order if return_deriv else predict_order)
            else:
                phi_exp = phi.real[np.newaxis, :, :]
            return gddegp_utils.rbf_kernel_predictions(
                phi, phi_exp, predict_order, predict_bases,
                self.flattened_der_indices,
                return_deriv=return_deriv,
                index=self.derivative_locations,
                common_derivs=common_derivs
            ).T

        def test_test_cov(rows):
            """Prior covariance among the outputs at rows."""
            diff = gddegp_utils.differences_by_dim_func(
                X_test[rows], X_test[rows],
                rays_at(rows), rays_at(rows),
                ray_locations_at(rows), ray_locations_at(rows),
                predict_order, predict_oti, return_deriv=return_deriv
            )
            phi = predict_kernel_func(diff, length_scales)
            if predict_order > 0:
                phi_exp = phi.get_all_derivs(predict_bases, 2 * predict_order)
            else:
                phi_exp = phi.real[np.newaxis, :, :]
            return gddegp_utils.rbf_kernel_predictions(
                phi, phi_exp, predict_order, predict_bases,
                self.flattened_der_indices,
                return_deriv=return_deriv,
                index=locations_at(rows),
                common_derivs=common_derivs,
                calc_cov=True,
            )

        def mean_of(K_s_T, rows):
            f_mean = K_s_T.T @ alpha
            if self.normalize:
                if return_deriv:
                    f_mean = utils.transform_predictions_directional(
                        f_mean, self.mu_y, self.sigma_y, self.sigmas_x,
                        common_derivs, X_test[rows])
                else:
                    f_mean = self.mu_y + f_mean * self.sigma_y
            return np.reshape(f_mean, (num_derivs, rows.stop - rows.start))

        if return_full_cov:
            # The full covariance needs every pair of test points at once.
            everything = slice(0, n)
            K_s = train_test_cov(everything).T
            reshaped_mean = mean_of(K_s.T, everything)
            K_ss = test_test_cov(everything)
            if cho_solve_failed:
                v_fallback = np.linalg.solve(K, K_s.T)
                f_cov = K_ss - K_s @ v_fallback
            else:
                v = solve_triangular(L, K_s.T, lower=low)
                f_cov = K_ss - v.T @ v

            if self.normalize:
                if return_deriv:
                    f_var = utils.transform_cov_directional(
                        f_cov, self.sigma_y, self.sigmas_x,
                        common_derivs, X_test)
                else:
                    f_var = self.sigma_y ** 2 * np.diag(np.abs(f_cov))
                f_cov_full = f_cov * self.sigma_y**2
            else:
                f_var = np.diag(np.abs(f_cov))
                f_cov_full = f_cov
            return reshaped_mean, f_var.reshape(num_derivs, n), f_cov_full
        # Test points in blocks, so memory stays within utils.PREDICT_MEMORY_BYTES
        # whatever the number of test points. Variances use the diagonal of the test
        # covariance only: the same at every test point unless their rays differ.
        n_coef = utils.n_oti_coefficients(predict_bases, 2 * predict_order)
        block = utils.predict_block_size(
            self.x_train.shape[0], n_coef, self.dim, np.size(self.y_train), num_derivs)
        variance_args = {}
        if calc_cov:
            # Directional derivatives: every output scales by sigma_y**2.
            def scale_var(f_var, rows):
                if self.normalize:
                    return self.sigma_y ** 2 * np.abs(f_var)
                return np.abs(f_var)

            variance_args = dict(
                self_cov=test_test_cov,
                explained=(utils.explained_variance_fn(K=K) if cho_solve_failed
                           else utils.explained_variance_fn(L, low)),
                scale_var=scale_var,
                diag_block=utils.diag_block_size(n_coef, self.dim, num_derivs),
                constant_prior=utils.rays_same_at_every_point(rays_test))
        return utils.predict_in_blocks(
            n, block, cross_cov=train_test_cov, mean_of=mean_of,
            num_outputs=num_derivs, **variance_args)
