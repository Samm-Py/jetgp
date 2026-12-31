import numpy as np
from jetgp.threads import blas_limited
from numpy.linalg import cholesky, solve
import jetgp.utils as utils
from jetgp import nugget
from jetgp.kernel_funcs.kernel_funcs import KernelFactory, get_oti_module
from jetgp.full_ddegp.optimizer import Optimizer
from jetgp.full_ddegp import ddegp_utils
from jetgp.full_gddegp.structured import TrainingStructure
from scipy.linalg import cho_solve, cho_factor, solve_triangular


class ddegp:
    """
    Directional Derivative-Enhanced Gaussian Process (dDEGP) model.

    Supports multiple directional derivatives, hypercomplex representation,
    and automatic normalization. Includes methods for training, prediction,
    and uncertainty quantification using kernel methods.

    Parameters
    ----------
    x_train : ndarray
        Training input data of shape (n_samples, n_features).
    y_train : list or ndarray
        Training targets or list of directional derivatives.
    n_order : int
        Maximum derivative order.
    der_indices : list of lists
        Derivative multi-indices corresponding to each derivative term.
    rays : ndarray
        Array of shape (d, n_rays), where each column is a direction vector.
        **Important:** ``rays`` defines the OTI space dimension used internally
        (``n_rays = rays.shape[1]``).  Every direction you may ever want to
        predict — including directions for which no training data exists — must
        appear as a column here.  A direction absent from ``rays`` cannot be
        requested via ``derivs_to_predict`` at prediction time.
    derivative_locations : list of lists
        Which training points have which derivatives.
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

    Notes
    -----
    The noise hyperparameter (last entry of ``params``) is the noise of a value, and of a
    derivative along unit directions in the model's inputs (divided by their training spread
    when ``normalize=True``). An observation of order a_t along rays r_t, as stored, gets noise
    ``sigma_n^2 * prod_t |r_t|^(2 a_t)`` (``noise_scale``), so the model does not depend on the
    units of the inputs and equals a DEGP on coordinate-axis rays.
    """

    def __init__(self, x_train, y_train, n_order, der_indices, rays, 
                 derivative_locations=None, normalize=True, sigma_data=None, 
                 kernel="SE", kernel_type="anisotropic", smoothness_parameter=None):
        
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
        
        # the inputs as given (original units); the attributes below are normalized copies
        self.x_train_input = np.asarray(x_train, dtype=float).copy()
        self.y_train_input = [np.asarray(y, dtype=float).copy() for y in y_train]
        self.rays_input = np.asarray(rays, dtype=float).copy()
        self.sigma_data_input = (None if sigma_data is None
                                 else np.asarray(sigma_data, dtype=float).ravel().copy())
        self.smoothness_parameter_input = smoothness_parameter
        self.x_train = x_train
        self.y_train = y_train
        self.sigma_data = sigma_data
        self.n_order = n_order
        self.rays = rays
        self.n_rays = rays.shape[1]
        self.dim = x_train.shape[1]
        self.kernel = kernel
        self.kernel_type = kernel_type
        self.der_indices = der_indices
        self.normalize = normalize
        self.derivative_locations = derivative_locations
        self.oti = get_oti_module(self.n_rays, n_order)

        self.flattened_der_indices = utils.flatten_der_indices(der_indices)
        utils.check_training_data(y_train, derivative_locations, len(self.flattened_der_indices), len(x_train))

        if normalize:
            self.y_train, self.mu_y, self.sigma_y, self.sigmas_x, self.mus_x, sigma_data = \
                utils.normalize_y_data_directional(
                    x_train, y_train, sigma_data, self.flattened_der_indices)
            self.rays = utils.normalize_directions(self.sigmas_x, self.rays)
            self.x_train = utils.normalize_x_data_train(x_train)
        else:
            self.x_train = x_train
            self.y_train = utils.reshape_y_train(y_train)

        self.powers = utils.build_companion_array(self.n_rays, n_order, der_indices)
        self.differences_by_dim = ddegp_utils.differences_by_dim_func(
            self.x_train, self.x_train, self.rays, n_order, self.oti)
        # Lets the kernel build the training squared distance from x_train and the rays
        # directly (jetgp.full_gddegp.structured, global rays) instead of from the differences.
        self.difference_structure = (TrainingStructure.for_global_rays(self.x_train, self.rays)
                                     if n_order > 0 else None)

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
            n_order=self.n_order,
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
        y_train: 1 for values; prod_t |r_t|^(2 a_t) for a derivative of order a_t along ray t
        (rays as the model stores them: divided by sigmas_x when normalize=True).
        """
        parts = [np.ones(self.x_train.shape[0])]
        if self.n_order > 0 and self.flattened_der_indices:
            lengths = np.linalg.norm(np.asarray(self.rays, dtype=float), axis=0)
            for spec, locs in zip(self.flattened_der_indices, self.derivative_locations):
                factor = float(np.prod([lengths[t - 1] ** (2 * a) for t, a in spec]))
                parts.append(np.full(len(locs), factor))
        return np.concatenate(parts)

    @blas_limited
    def optimize_hyperparameters(self, *args, **kwargs):
        """
        Run the optimizer to find the best kernel hyperparameters.
        Returns optimized hyperparameter vector.
        """
        return self.optimizer.optimize_hyperparameters(*args, **kwargs)

    @blas_limited
    def predict(self, X_test, params, calc_cov=False, return_deriv=False, derivs_to_predict=None):
        """
        Predict posterior mean and optional variance at test points.

        Parameters
        ----------
        X_test : ndarray
            Test input points of shape (n_test, n_features).
        params : ndarray
            Log-scaled kernel hyperparameters.
        calc_cov : bool, default=False
            Whether to compute predictive variance.
        return_deriv : bool, default=False
            Whether to return derivative predictions.
        derivs_to_predict : list, optional
            Specific derivatives to predict. Can include derivatives not present in the
            training set — the cross-covariance K_* is constructed from kernel derivatives
            and does not require the requested derivative to have been observed during
            training. Each entry must be a valid derivative spec within n_rays. Its order may
            be higher than n_order if the kernel has derivatives of that order.
            If None, defaults to all derivatives used in training.

            **DDEGP-specific constraint:** each index must reference a ray that exists
            in the ``rays`` array passed at construction.  For example, ``[[4, 1]]``
            requires ``rays`` to have at least 4 columns.  Unlike DEGP — where the OTI
            space always spans the fixed coordinate axes — the DDEGP OTI space is
            spanned by the columns of ``rays``, so any direction not included there is
            inaccessible at prediction time.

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
        variances need only the prior variance of each output, the same at every test
        point (the kernels see only differences of inputs), computed once.
        """
        length_scales = params[:-1]
        sigma_n = params[-1]

        # Set up derivative prediction configuration
        if return_deriv:
            if derivs_to_predict is not None:
                common_derivs = derivs_to_predict
            else:
                common_derivs = self.flattened_der_indices

            # Determine prediction order from requested derivatives
            required_order = max(
                sum(pair[1] for pair in deriv_spec)
                for deriv_spec in common_derivs
            )
            predict_order = max(required_order, self.n_order)

            if predict_order > self.n_order:
                predict_oti = get_oti_module(self.n_rays, predict_order)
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

            self.powers_predict = utils.build_companion_array_predict(
                self.n_rays, predict_order, common_derivs)
        else:
            common_derivs = []
            self.powers_predict = None
            predict_order = self.n_order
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
            self.n_bases_rays = self._cached_n_bases_rays
            cho_solve_failed = False
        else:
            # Build training kernel matrix
            phi_train = self.kernel_func(self.differences_by_dim, length_scales)
            if self.n_order > 0:
                self.n_bases_rays = phi_train.get_active_bases()[-1]
                phi_exp_train = phi_train.get_all_derivs(self.n_bases_rays, 2 * self.n_order)
            else:
                self.n_bases_rays = 0
                phi_exp_train = phi_train.real
                phi_exp_train = phi_exp_train[np.newaxis, :, :]

            K = ddegp_utils.rbf_kernel(
                phi_train, phi_exp_train, self.n_order, self.n_bases_rays,
                self.flattened_der_indices, self.powers,
                index=self.derivative_locations
            )
            nugget.add(K)
            K.flat[::K.shape[0] + 1] += (10 ** sigma_n) ** 2 * self.noise_scale
            K += self.sigma_data ** 2

            # Solve linear system
            try:
                cho_solve_failed = False
                L, low = cho_factor(K, lower=True)
                alpha = cho_solve((L, low), self.y_train)
            except:
                cho_solve_failed = True
                alpha = np.linalg.solve(K, self.y_train)
                print('Warning: Cholesky decomposition failed via scipy, using standard np solve instead.')

        if self.n_order == 0 and predict_order > 0:
            # The training kernel of a values-only model has no bases; the predicted derivatives
            # have one per ray.
            self.n_bases_rays = self.n_rays

        # Normalize test inputs
        if self.normalize:
            X_test = utils.normalize_x_data_test(X_test, self.sigmas_x, self.mus_x)

        n = X_test.shape[0]
        num_derivs = 1 + len(common_derivs)

        def train_test_cov(rows):
            """Covariance between the training data and the outputs at X_test[rows]."""
            diff = ddegp_utils.differences_by_dim_func(
                self.x_train, X_test[rows], self.rays, predict_order, predict_oti,
                return_deriv=return_deriv)
            phi = predict_kernel_func(diff, length_scales)
            if predict_order > 0:
                phi_exp = phi.get_all_derivs(
                    self.n_bases_rays, 2 * predict_order if return_deriv else predict_order)
            else:
                phi_exp = phi.real[np.newaxis, :, :]
            return ddegp_utils.rbf_kernel_predictions(
                phi, phi_exp, predict_order, self.n_bases_rays,
                self.flattened_der_indices, self.powers,
                return_deriv=return_deriv,
                index=self.derivative_locations,
                common_derivs=common_derivs,
                powers_predict=self.powers_predict
            )

        def test_test_cov(rows):
            """Prior covariance among the outputs at X_test[rows]."""
            X_rows = X_test[rows]
            diff = ddegp_utils.differences_by_dim_func(
                X_rows, X_rows, self.rays, predict_order, predict_oti,
                return_deriv=return_deriv)
            phi = predict_kernel_func(diff, length_scales)
            if predict_order > 0:
                bases = phi.get_active_bases()
                n_bases = bases[-1] if len(bases) > 0 else 0
                phi_exp = phi.get_all_derivs(n_bases, 2 * predict_order)
            else:
                n_bases = 0
                phi_exp = phi.real[np.newaxis, :, :]
            locations = ([list(range(X_rows.shape[0])) for _ in common_derivs]
                         if return_deriv else None)
            return ddegp_utils.rbf_kernel_predictions(
                phi, phi_exp, predict_order, n_bases,
                self.flattened_der_indices, self.powers,
                return_deriv=return_deriv,
                index=locations,
                common_derivs=common_derivs,
                calc_cov=True,
                powers_predict=self.powers_predict
            )

        def mean_of(K_s, rows):
            f_mean = K_s.T @ alpha
            if self.normalize:
                if return_deriv:
                    f_mean = utils.transform_predictions_directional(
                        f_mean, self.mu_y, self.sigma_y, self.sigmas_x,
                        common_derivs, X_test[rows])
                else:
                    f_mean = self.mu_y + f_mean * self.sigma_y
            return np.reshape(f_mean, (num_derivs, rows.stop - rows.start))

        # Test points in blocks, so memory stays within utils.PREDICT_MEMORY_BYTES
        # whatever the number of test points.
        n_coef = utils.n_oti_coefficients(self.n_rays, 2 * predict_order)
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
                scale_var=scale_var, constant_prior=True)
        return utils.predict_in_blocks(
            n, block, cross_cov=train_test_cov, mean_of=mean_of,
            num_outputs=num_derivs, **variance_args)
