import numpy as np
from jetgp.threads import blas_limited
from numpy.linalg import cholesky, solve
from scipy.linalg import cho_solve, cho_factor, solve_triangular
from jetgp.full_degp import degp_utils
from jetgp import nugget
import jetgp.utils as utils
from jetgp.kernel_funcs.kernel_funcs import KernelFactory, get_oti_module
from jetgp.full_degp.optimizer import Optimizer


class degp:
    """
    Derivative-Enhanced Gaussian Process (DEGP) model.

    Supports coordinate-aligned partial derivatives, hypercomplex representation,
    and automatic normalization. Includes methods for training, prediction,
    and uncertainty quantification using kernel methods.

    Parameters
    ----------
    x_train : ndarray
        Training input data of shape (n_samples, n_features).
    y_train : list or ndarray
        Training targets or list of partial derivatives.
    n_order : int
        Maximum derivative order.
    n_bases : int
        Number of input dimensions.
    der_indices : list of lists
        Derivative multi-indices corresponding to each derivative term.
    derivative_locations : list of lists
        Which training points have which derivatives.
    normalize : bool, default=True
        Whether to normalize inputs and outputs.
    sigma_data : array-like, optional
        Known observation noise: one standard deviation per observation, in original units and in the
        order of ``y_train`` (the function values, then each derivative at its locations).
    kernel : str, default='SE'
        Kernel type ('SE', 'RQ', 'Matern', 'SI', etc.).
    kernel_type : str, default='anisotropic'
        Kernel anisotropy ('anisotropic' or 'isotropic').
    smoothness_parameter : int, optional
        Smoothness p of the Matern kernel (nu = p + 1/2); default 1. Must be at least
        ``n_order``: the process has derivatives up to order p only (``ValueError``
        otherwise).
    normalization : dict, optional
        Fixed normalization statistics ``{"mu_x": (d,), "sigma_x": (d,), "mu_y": float,
        "sigma_y": float}`` to use instead of the training data's (``normalize=True`` only).
        ``degp(..., normalization=old.normalization)`` builds a model on more data in the
        units of ``old``, so ``old``'s hyperparameters mean the same (``Posterior.add``).
    """

    def __init__(
        self,
        x_train,
        y_train,
        n_order,
        n_bases,
        der_indices,
        derivative_locations=None,
        normalize=True,
        sigma_data=None,
        kernel="SE",
        kernel_type="anisotropic",
        smoothness_parameter=None,
        normalization=None
    ):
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
        self.n_order = n_order
        self.n_bases = n_bases
        self.dim = x_train.shape[1]
        self.num_points = x_train.shape[0]
        self.kernel = kernel
        self.kernel_type = kernel_type
        self.der_indices = der_indices
        self.normalize = normalize
        self.derivative_locations = derivative_locations
        self.oti = get_oti_module(n_bases, n_order)
        self.y_train_input = y_train
        self.x_train_input = x_train
        self.normalization_input = normalization
        self.smoothness_parameter_input = smoothness_parameter
        # known noise as given (original units); sigma_data below is normalized with the data
        self.sigma_data_input = (None if sigma_data is None
                                 else np.asarray(sigma_data, dtype=float).ravel().copy())

        # Prepare indices and powers
        self.flattened_der_indices = utils.flatten_der_indices(der_indices)
        utils.check_training_data(y_train, derivative_locations, len(self.flattened_der_indices), len(x_train))
        self.powers = utils.build_companion_array(n_bases, n_order, der_indices)

        # Normalize data if required
        if normalization is not None and not normalize:
            raise ValueError("normalization needs normalize=True")
        if normalize:
            stats = (None if normalization is None
                     else utils.normalization_arrays(normalization, x_train.shape[1]))
            (
                self.y_train,
                self.mu_y,
                self.sigma_y,
                self.sigmas_x,
                self.mus_x,
                sigma_data,
            ) = utils.normalize_y_data(
                x_train, y_train, sigma_data, self.flattened_der_indices, stats=stats
            )
            self.x_train = (utils.normalize_x_data_train(x_train) if stats is None else
                            utils.normalize_x_data_test(x_train, self.sigmas_x, self.mus_x))
        else:
            self.x_train = x_train
            self.y_train = utils.reshape_y_train(y_train)

        # Compute differences for the kernel
        # if kernel == 'SI':
        #     self.differences_by_dim = degp_utils.differences_by_dim_func_SI(
        #         self.x_train, self.x_train, n_order
        #     )
        # else:
        self.differences_by_dim = degp_utils.differences_by_dim_func(
            self.x_train, self.x_train, n_order, self.oti
        )

        # Initialize noise matrix
        self.sigma_data = (
            np.zeros((self.y_train.shape[0], self.y_train.shape[0]))
            if sigma_data is None
            else np.diag(sigma_data)
        )
        self.sigma_data_sq_diag = (
            np.zeros(self.y_train.shape[0])
            if sigma_data is None
            else np.asarray(sigma_data) ** 2
        )

        # Initialize kernel factory and optimizer
        self.kernel_factory = KernelFactory(
            dim=n_bases,
            normalize=normalize,
            differences_by_dim=self.differences_by_dim,
            n_order=n_order,
            smoothness_parameter=smoothness_parameter,
            oti_module=self.oti
        )
        self.kernel_func = self.kernel_factory.create_kernel(
            kernel_name=self.kernel, kernel_type=self.kernel_type
        )
        self.bounds = self.kernel_factory.bounds
        self.optimizer = Optimizer(self)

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
        Optimize model hyperparameters using the optimizer.
        Returns optimized hyperparameter vector.
        """
        self.params = self.optimizer.optimize_hyperparameters(*args, **kwargs)
        return self.params

    @blas_limited
    def predict(self, X_test, params, calc_cov=False, return_deriv=False,
                derivs_to_predict=None, return_full_cov=False):
        """
        Compute posterior predictive mean and (optionally) covariance at X_test.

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
            training. Each entry must be a valid derivative spec within n_bases
            (e.g. ``[[3, 1]]`` for df/dx3). Its order may be higher than n_order if the kernel has
            derivatives of that order.
            If None, defaults to all derivatives used in training.

        Returns
        -------
        f_mean : ndarray
            Predictive mean vector.
        f_var : ndarray, optional
            Predictive variance vector (only if calc_cov=True).
        f_cov_full : ndarray, optional
            Full predictive covariance matrix (only if calc_cov=True and
            return_full_cov=True).

        Notes
        -----
        Test points are processed in blocks sized by ``jetgp.utils.PREDICT_MEMORY_BYTES``
        (256 MB by default), so memory does not grow with the number of test points, and
        variances need only the prior variance of each output, the same at every test
        point (the kernels see only differences of inputs), computed once.
        ``return_full_cov=True`` needs every pair of test points at once and is not split.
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
                predict_oti = get_oti_module(self.n_bases, predict_order)
                smoothness_param = getattr(self.kernel_factory, 'alpha', None)
                predict_kernel_factory = KernelFactory(
                    dim=self.n_bases,
                    normalize=self.normalize,
                    differences_by_dim=self.differences_by_dim,
                    n_order=predict_order,
                    smoothness_parameter=smoothness_param,
                    oti_module=predict_oti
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

        # Reuse cached Cholesky + alpha from optimizer if available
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
            # Build training kernel matrix (no cache available)
            phi_train = self.kernel_func(self.differences_by_dim, length_scales)

            if self.n_order > 0:
                phi_exp_train = phi_train.get_all_derivs(self.n_bases, 2 * self.n_order)
            else:
                phi_exp_train = phi_train.real
                phi_exp_train = phi_exp_train[np.newaxis, :, :]

            K = degp_utils.rbf_kernel(
                phi_train, phi_exp_train, self.n_order, self.n_bases,
                self.flattened_der_indices, self.powers,
                index=self.derivative_locations
            )
            nugget.add(K)
            K.flat[::K.shape[0] + 1] += (10 ** sigma_n) ** 2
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

        if return_full_cov and not calc_cov:
            raise ValueError("return_full_cov=True requires calc_cov=True.")

        # Normalize test inputs
        if self.normalize:
            X_test = utils.normalize_x_data_test(X_test, self.sigmas_x, self.mus_x)

        n = X_test.shape[0]
        num_derivs = 1 + len(common_derivs)

        def train_test_cov(X_block):
            """Covariance between the training data and the outputs at X_block."""
            diff = degp_utils.differences_by_dim_func(
                self.x_train, X_block, predict_order, predict_oti, return_deriv=return_deriv
            )
            phi = predict_kernel_func(diff, length_scales)
            if predict_order > 0:
                phi_exp = phi.get_all_derivs(
                    self.n_bases, 2 * predict_order if return_deriv else predict_order)
            else:
                phi_exp = phi.real[np.newaxis, :, :]
            return degp_utils.rbf_kernel_predictions(
                phi, phi_exp, predict_order, self.n_bases,
                self.flattened_der_indices, self.powers,
                return_deriv=return_deriv,
                index=self.derivative_locations,
                common_derivs=common_derivs,
                powers_predict=self.powers_predict
            )

        def test_test_cov(X_block):
            """Prior covariance among the outputs at X_block."""
            diff = degp_utils.differences_by_dim_func(
                X_block, X_block, predict_order, predict_oti, return_deriv=return_deriv
            )
            phi = predict_kernel_func(diff, length_scales)
            if predict_order > 0:
                phi_exp = phi.get_all_derivs(self.n_bases, 2 * predict_order)
            else:
                phi_exp = phi.real[np.newaxis, :, :]
            locations = ([list(range(X_block.shape[0])) for _ in common_derivs]
                         if return_deriv else None)
            return degp_utils.rbf_kernel_predictions(
                phi, phi_exp, predict_order, self.n_bases,
                self.flattened_der_indices, self.powers,
                return_deriv=return_deriv,
                index=locations,
                common_derivs=common_derivs,
                calc_cov=True,
                powers_predict=self.powers_predict
            )

        def posterior_mean(K_s, X_block):
            f_mean = K_s.T @ alpha
            if self.normalize:
                if return_deriv:
                    f_mean = utils.transform_predictions(
                        f_mean, self.mu_y, self.sigma_y, self.sigmas_x,
                        common_derivs, X_block)
                else:
                    f_mean = self.mu_y + f_mean * self.sigma_y
            return np.reshape(f_mean, (num_derivs, X_block.shape[0]))

        if return_full_cov:
            # The full covariance needs every pair of test points at once.
            K_s = train_test_cov(X_test)
            reshaped_mean = posterior_mean(K_s, X_test)
            K_ss = test_test_cov(X_test)
            if cho_solve_failed:
                f_cov = K_ss - K_s.T @ np.linalg.inv(K) @ K_s
            else:
                v = solve_triangular(L, K_s, lower=low)
                f_cov = K_ss - v.T @ v

            if self.normalize:
                if return_deriv:
                    f_var = utils.transform_cov(
                        f_cov, self.sigma_y, self.sigmas_x,
                        common_derivs, X_test)
                    scale_vec = np.full(f_cov.shape[0], self.sigma_y, dtype=float)
                    for i, deriv_spec in enumerate(common_derivs):
                        factor = self.sigma_y
                        for pair in deriv_spec:
                            factor = factor / (
                                self.sigmas_x[0][pair[0] - 1] ** pair[1]
                            )
                        scale_vec[(i + 1) * n:(i + 2) * n] = factor
                    f_cov_full = f_cov * np.outer(scale_vec, scale_vec)
                else:
                    f_var = self.sigma_y ** 2 * np.diag(np.abs(f_cov))
                    f_cov_full = f_cov * self.sigma_y ** 2
            else:
                f_var = np.diag(np.abs(f_cov))
                f_cov_full = f_cov
            return reshaped_mean, f_var.reshape(num_derivs, n), f_cov_full

        # Mean and variances: test points in blocks, so memory stays within
        # utils.PREDICT_MEMORY_BYTES whatever the number of test points.
        n_coef = utils.n_oti_coefficients(self.n_bases, 2 * predict_order)
        block = utils.predict_block_size(
            self.x_train.shape[0], n_coef, self.n_bases, np.size(self.y_train), num_derivs)
        variance_args = {}
        if calc_cov:
            explained = (utils.explained_variance_fn(K=K) if cho_solve_failed
                         else utils.explained_variance_fn(L, low))

            def scale_var(f_var, rows):
                if self.normalize and return_deriv:
                    return utils.transform_var(f_var, self.sigma_y, self.sigmas_x,
                                               common_derivs, rows.stop - rows.start)
                if self.normalize:
                    return self.sigma_y ** 2 * np.abs(f_var)
                return np.abs(f_var)

            variance_args = dict(
                self_cov=lambda rows: test_test_cov(X_test[rows]),
                explained=explained, scale_var=scale_var, constant_prior=True)
        return utils.predict_in_blocks(
            n, block,
            cross_cov=lambda rows: train_test_cov(X_test[rows]),
            mean_of=lambda K_s, rows: posterior_mean(K_s, X_test[rows]),
            num_outputs=num_derivs, **variance_args)
