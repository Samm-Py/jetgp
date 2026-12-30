The Paper's Examples, Up to Date
================================

Overview
--------
The four listings of the JetGP paper (`Roberts et al., SoftwareX, 2026
<https://doi.org/10.1016/j.softx.2026.102734>`_, Sections 3.1 to 3.4), running on the current version
of JetGP. The data and the models are the paper's. One thing changed: the paper trains some models with
``optimizer='pso'`` or ``optimizer='jade'``, which have since been removed, and every example here
trains with the default optimizer. **To run code from the paper, call** ``optimize_hyperparameters()``
**without arguments**; the same goes for the snippets of Section 3.5.
:doc:`/getting_started/hyperparameter_optimization` says what the default does.

The errors printed here can differ from the paper's figures, which came from the earlier version.

---

Listing 1: DEGP with second-order derivatives
---------------------------------------------
Function values, both first derivatives and both pure second derivatives of
:math:`f(x_1, x_2) = \sin(x_1)\cos(x_2)` on a 3 × 3 grid.

.. jupyter-execute::

   import numpy as np
   from jetgp.full_degp.degp import degp

   # Generate 3x3 training grid
   X1 = np.array([0.0, 0.5, 1.0])
   X2 = np.array([0.0, 0.5, 1.0])
   X1_grid, X2_grid = np.meshgrid(X1, X2)
   X_train = np.column_stack([X1_grid.flatten(), X2_grid.flatten()])

   # Compute function values and derivatives for f(x,y) = sin(x)cos(y)
   y_func = np.sin(X_train[:,0]) * np.cos(X_train[:,1])
   y_deriv_x = np.cos(X_train[:,0]) * np.cos(X_train[:,1])
   y_deriv_y = -np.sin(X_train[:,0]) * np.sin(X_train[:,1])
   y_deriv_xx = -np.sin(X_train[:,0]) * np.cos(X_train[:,1])
   y_deriv_yy = -np.sin(X_train[:,0]) * np.cos(X_train[:,1])

   # Organize training data
   y_train = [y_func.reshape(-1,1), y_deriv_x.reshape(-1,1),
              y_deriv_y.reshape(-1,1), y_deriv_xx.reshape(-1,1),
              y_deriv_yy.reshape(-1,1)]

   # Specify derivative structure
   der_indices = [[[[1,1]], [[2,1]]],  # First-order: df/dx1, df/dx2
                  [[[1,2]], [[2,2]]]]  # Second-order: d²f/dx1², d²f/dx2²

   # Specify derivative locations: all derivatives at all training points
   derivative_locations = []
   for i in range(len(der_indices)):
       for j in range(len(der_indices[i])):
           derivative_locations.append([k for k in range(len(X_train))])

   # Initialize and optimize
   model = degp(X_train, y_train, n_order=2, n_bases=2,
                der_indices=der_indices,
                derivative_locations=derivative_locations,
                normalize=True,
                kernel="SE", kernel_type="anisotropic")

   params = model.optimize_hyperparameters()

   # Predict on test grid
   x_test = np.linspace(0, 1, 50)
   X1_test, X2_test = np.meshgrid(x_test, x_test)
   X_test = np.column_stack([X1_test.flatten(), X2_test.flatten()])
   y_pred = model.predict(X_test, params, return_deriv=False)

   # Compute error
   y_true = np.sin(X_test[:,0]) * np.cos(X_test[:,1])
   abs_error = np.abs(y_true - y_pred.flatten())

   print(f"Mean absolute error: {np.mean(abs_error):.1e}")
   print(f"Max absolute error: {np.max(abs_error):.1e}")

.. jupyter-execute::
   :hide-code:

   import matplotlib.pyplot as plt

   def show_panels(X_train, y_true, y_pred, title, arrows=()):
       """Prediction, true function and absolute error on the 50 x 50 test grid."""
       shape = (50, 50)
       gx, gy = X_test[:, 0].reshape(shape), X_test[:, 1].reshape(shape)
       panels = [("GP prediction", y_pred, "viridis"), (title, y_true, "viridis"),
                 ("Absolute error", np.abs(y_pred - y_true), "Reds")]
       fig, axs = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
       for ax, (name, z, cmap) in zip(axs, panels):
           filled = ax.contourf(gx, gy, np.reshape(z, shape), levels=30, cmap=cmap)
           fig.colorbar(filled, ax=ax).formatter.set_powerlimits((-2, 3))
           ax.plot(X_train[:, 0], X_train[:, 1], "o", color="red", mec="black", ms=6)
           ax.set(title=name, xlabel="$x_1$", ylabel="$x_2$")
       for rays, colour, name in arrows:
           axs[0].quiver(X_train[:, 0], X_train[:, 1], rays[0], rays[1], color=colour, label=name,
                         angles="xy", scale=9, width=0.008)
       if arrows:
           fig.legend(loc="outside lower center", ncol=2)
       plt.show()

   show_panels(X_train, y_true, y_pred.flatten(), "True function: $\\sin(x_1)\\cos(x_2)$")

More on this model: :doc:`degp_getting_started`.

---

Listing 2: DDEGP with global directional derivatives
----------------------------------------------------
:math:`f(x_1, x_2) = x_1^2 + x_2^2` at ten random points, with derivatives along the same two directions
at every point.

.. jupyter-execute::

   import numpy as np
   from jetgp.full_ddegp.ddegp import ddegp

   # Generate 2D training data: f(x,y) = x^2 + y^2
   np.random.seed(42)
   X_train = np.random.rand(10, 2) * 2 - 1  # [-1, 1]^2
   y_vals = np.sum(X_train**2, axis=1)

   # Define two GLOBAL directional derivative directions
   rays = np.array([
       [1.0, 0.5],   # x-components
       [0.0, 0.5]    # y-components
   ])

   # Normalize direction vectors to unit length
   for i in range(rays.shape[1]):
       rays[:, i] = rays[:, i] / np.linalg.norm(rays[:, i])

   # derivative_locations: which points have which directions
   # Here both directions at all 10 training points
   num_pts = len(X_train)
   derivative_locations = [
       list(range(num_pts)),  # Direction 1 at all points
       list(range(num_pts))   # Direction 2 at all points
   ]

   # Compute directional derivatives: grad(f) · ray = 2*X · ray
   dy_dray1 = np.sum(2*X_train * rays[:,0].reshape(1,-1), axis=1)
   dy_dray2 = np.sum(2*X_train * rays[:,1].reshape(1,-1), axis=1)

   Y_train = [y_vals.reshape(-1,1),
              dy_dray1.reshape(-1,1),
              dy_dray2.reshape(-1,1)]

   # Specify directional derivative structure
   der_indices = [[[[1,1]], [[2,1]]]]  # Two directions, first-order

   # Initialize and optimize
   model = ddegp(X_train, Y_train, n_order=1,
                 der_indices=der_indices,
                 derivative_locations=derivative_locations,
                 rays=rays,
                 normalize=True, kernel="SE",
                 kernel_type="anisotropic")

   params = model.optimize_hyperparameters()

   # Predict on grid
   x_test = np.linspace(-1, 1, 50)
   X1, X2 = np.meshgrid(x_test, x_test)
   X_test = np.column_stack([X1.flatten(), X2.flatten()])

   y_pred_full = model.predict(X_test, params, calc_cov=False, return_deriv=False)
   y_pred = y_pred_full[0, :]  # Row 0: function values

   # Compute error
   y_true = np.sum(X_test**2, axis=1)
   abs_error = np.abs(y_true - y_pred)

   print(f"Mean absolute error: {np.mean(abs_error):.1e}")
   print(f"Max absolute error: {np.max(abs_error):.1e}")

.. jupyter-execute::
   :hide-code:

   one = np.ones(len(X_train))
   show_panels(X_train, y_true, y_pred, "True function: $x_1^2 + x_2^2$",
               arrows=[(np.outer(rays[:, 0], one), "red", "Direction 1"),
                       (np.outer(rays[:, 1], one), "blue", "Direction 2")])

More on this model: :doc:`ddegp_getting_started`.

---

Listing 3: GDDEGP with directions that change from point to point
-----------------------------------------------------------------
The same function at twelve points, each with a derivative along its own gradient and one perpendicular
to it.

.. jupyter-execute::

   import numpy as np
   from jetgp.full_gddegp.gddegp import gddegp

   # Generate 2D training data: f(x,y) = x^2 + y^2
   np.random.seed(42)
   X_train = np.random.rand(12, 2) * 2 - 1  # [-1, 1]^2
   y_vals = np.sum(X_train**2, axis=1)

   # Create POINT-WISE gradient and perpendicular directions
   n_points = len(X_train)

   # derivative_locations: all points have both directions
   derivative_locations = [
       list(range(n_points)),  # Direction 1 at all points
       list(range(n_points))   # Direction 2 at all points
   ]

   # Build rays_list: one array per direction
   # rays_list[i][:, j] is the ray for point derivative_locations[i][j]
   rays_dir1_list = []
   rays_dir2_list = []

   for i in range(n_points):
       # Gradient direction: [2x, 2y]
       gradient = 2 * X_train[i]
       grad_norm = np.linalg.norm(gradient)

       if grad_norm < 1e-10:
           ray1 = np.array([1.0, 0.0])
           ray2 = np.array([0.0, 1.0])
       else:
           # Direction 1: normalized gradient
           ray1 = gradient / grad_norm
           # Direction 2: perpendicular (rotate 90 degrees)
           ray2 = np.array([-ray1[1], ray1[0]])

       rays_dir1_list.append(ray1)
       rays_dir2_list.append(ray2)

   rays_list = [
       np.column_stack(rays_dir1_list),  # Shape: (2, n_points)
       np.column_stack(rays_dir2_list)   # Shape: (2, n_points)
   ]

   # Compute directional derivatives
   dy_dray1 = np.array([np.dot(2*X_train[i], rays_list[0][:,i])
                        for i in range(n_points)])
   dy_dray2 = np.array([np.dot(2*X_train[i], rays_list[1][:,i])
                        for i in range(n_points)])

   y_train = [y_vals.reshape(-1,1),
              dy_dray1.reshape(-1,1),
              dy_dray2.reshape(-1,1)]

   # der_indices: two first-order directional derivatives
   der_indices = [[[[1,1]], [[2,1]]]]

   # Initialize and optimize
   model = gddegp(X_train, y_train, n_order=1,
                  rays_list=rays_list,
                  derivative_locations=derivative_locations,
                  der_indices=der_indices,
                  normalize=True, kernel="SE",
                  kernel_type="anisotropic")

   params = model.optimize_hyperparameters()

   # Predict on grid (no rays needed for function-only prediction)
   x_test = np.linspace(-1, 1, 50)
   X1, X2 = np.meshgrid(x_test, x_test)
   X_test = np.column_stack([X1.flatten(), X2.flatten()])

   y_pred_full = model.predict(X_test, params, calc_cov=False, return_deriv=False)
   y_pred = y_pred_full[0, :]

   # Compute error
   y_true = np.sum(X_test**2, axis=1)
   abs_error = np.abs(y_true - y_pred)

   print(f"Mean absolute error: {np.mean(abs_error):.1e}")
   print(f"Max absolute error: {np.max(abs_error):.1e}")

.. jupyter-execute::
   :hide-code:

   show_panels(X_train, y_true, y_pred, "True function: $x_1^2 + x_2^2$",
               arrows=[(rays_list[0], "red", "Gradient"), (rays_list[1], "blue", "Perpendicular")])

More on this model: :doc:`gddegp_getting_started`.

---

Listing 4: WDEGP with two submodels
-----------------------------------
A 1D function at ten points. Both submodels see every function value; each has the first and second
derivatives at every other point. The weighted model combines the two.

.. jupyter-execute::

   import numpy as np
   from jetgp.wdegp.wdegp import wdegp

   # Define test function: f(x) = sin(10*pi*x)/(2*x) + (x-1)^4
   def f_fun(x):
       return np.sin(10*np.pi*x)/(2*x) + (x-1)**4

   def f1_fun(x):  # First derivative
       return (10*np.pi*np.cos(10*np.pi*x))/(2*x) - \
              np.sin(10*np.pi*x)/(2*x**2) + 4*(x-1)**3

   def f2_fun(x):  # Second derivative
       return -(100*np.pi**2*np.sin(10*np.pi*x))/(2*x) - \
              (20*np.pi*np.cos(10*np.pi*x))/(2*x**2) + \
              np.sin(10*np.pi*x)/(x**3) + 12*(x-1)**2

   # Generate training points
   X_train = np.linspace(0.5, 2.5, 10).reshape(-1, 1)

   # Partition into DISJOINT submodels with alternating indices
   submodel1_indices = [0, 2, 4, 6, 8]
   submodel2_indices = [1, 3, 5, 7, 9]

   # Function values at ALL training points
   y_vals = f_fun(X_train.flatten()).reshape(-1, 1)

   # Compute derivatives for each submodel at their specific indices
   d1_sm1 = np.array([[f1_fun(X_train[i, 0])] for i in submodel1_indices])
   d2_sm1 = np.array([[f2_fun(X_train[i, 0])] for i in submodel1_indices])
   d1_sm2 = np.array([[f1_fun(X_train[i, 0])] for i in submodel2_indices])
   d2_sm2 = np.array([[f2_fun(X_train[i, 0])] for i in submodel2_indices])

   # Package submodel data
   y_train = [
       [y_vals, d1_sm1, d2_sm1],  # Submodel 1
       [y_vals, d1_sm2, d2_sm2]   # Submodel 2
   ]

   # Derivative locations: MUST be disjoint across submodels
   derivative_locations = [
       [submodel1_indices, submodel1_indices],  # Submodel 1
       [submodel2_indices, submodel2_indices]   # Submodel 2
   ]

   # Derivative specifications for each submodel
   der_indices = [
       [[[[1, 1]]], [[[1, 2]]]],  # Submodel 1: 1st and 2nd order in dim 1
       [[[[1, 1]]], [[[1, 2]]]]   # Submodel 2: 1st and 2nd order in dim 1
   ]

   # Initialize with submodel_type='degp' (default)
   model = wdegp(X_train, y_train, n_order=2, n_bases=1,
                 derivative_locations=derivative_locations,
                 der_indices=der_indices,
                 submodel_type='degp',
                 normalize=True, kernel="SE",
                 kernel_type="anisotropic")

   params = model.optimize_hyperparameters()

   # Predict with submodel outputs
   X_test = np.linspace(0.5, 2.5, 250).reshape(-1, 1)
   y_pred, y_cov, submodel_preds, submodel_covs = model.predict(
       X_test, params, calc_cov=True, return_submodels=True
   )

   # Compute error
   y_true = f_fun(X_test.flatten())
   abs_error = np.abs(y_true.flatten() - y_pred.flatten())

   print(f"Mean absolute error: {np.mean(abs_error):.1e}")

.. jupyter-execute::
   :hide-code:

   fig, axs = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True, constrained_layout=True)
   xt = X_test.flatten()
   curves = [("Submodel 1", submodel_preds[0], submodel_covs[0], submodel1_indices),
             ("Submodel 2", submodel_preds[1], submodel_covs[1], submodel2_indices),
             ("Weighted model", y_pred, y_cov, submodel1_indices + submodel2_indices)]
   for ax, (name, mean, var, with_derivs) in zip(axs, curves):
       mean, sd = np.ravel(mean), np.sqrt(np.clip(np.ravel(var), 0, None))
       values_only = [i for i in range(len(X_train)) if i not in with_derivs]
       ax.fill_between(xt, mean - 2 * sd, mean + 2 * sd, color="0.85", label="± 2 standard deviations")
       ax.plot(xt, y_true, color="black", lw=2, label="True function")
       ax.plot(xt, mean, color="blue", lw=1.5, ls="--", label="Prediction")
       ax.plot(X_train[with_derivs], y_vals[with_derivs], "^", color="red", ms=8, label="Value and derivatives")
       ax.plot(X_train[values_only], y_vals[values_only], "o", color="black", ms=6, label="Value only")
       ax.set(title=name, xlabel="$x$")
   axs[0].set_ylabel("$f(x)$")
   fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncol=5)
   plt.show()

More on this model, with directional submodels too (its Examples 6 and 7): :doc:`wdegp_getting_started`.
