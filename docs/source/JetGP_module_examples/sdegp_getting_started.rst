Sliced Derivative-Enhanced Gaussian Process (SDEGP)
====================================================

Overview
--------
The **Sliced Derivative-Enhanced Gaussian Process (SDEGP)** speeds up hyperparameter optimization for derivative-enhanced GPs by replacing the full joint log-likelihood with a signed sum of smaller block log-likelihoods. It builds on the Sliced GE-Kriging (SGE-Kriging) method of `Cheng & Zimmermann (2024) <https://doi.org/10.1007/s00158-024-03804-9>`_, generalizing their chain of slices to any tree of point groups.

**Key idea:** Training points are split into :math:`m` groups of nearly equal size, and nearby groups are linked by a tree: :math:`m - 1` links that connect every group without forming a loop. The log-likelihood is then approximated as a signed sum of smaller submodel log-likelihoods, one for each linked pair of groups, minus a correction for each group shared by several pairs:

.. math::
   \ln \hat{f}(\tilde{\mathbf{y}}) = \sum_{(i,j) \in E} \ln f(\tilde{\mathbf{y}}_i, \tilde{\mathbf{y}}_j)
   \;-\; \sum_{i=1}^{m} (d_i - 1) \ln f(\tilde{\mathbf{y}}_i)

where :math:`E` is the set of links and :math:`d_i` is the number of links at group :math:`i`.

By default (``partition="balanced_kmeans"``), the groups come from k-means clustering with equal group sizes, after scaling each input by its derivative-based sensitivity (the root-mean-square of the derivative along that input), so groups are compact along the inputs where the function changes fastest. The tree links the groups whose centres are closest (a minimum spanning tree). With ``partition="slice"``, the groups are instead Cheng & Zimmermann's slices along the single most sensitive input, linked as a chain; the formula above then reduces to their 2-appendant likelihood with :math:`2m - 3` submodels. Because each submodel involves only a subset of the training points, its Cholesky decomposition is smaller and faster.

**Prediction** is always exact: after optimizing hyperparameters with the sliced likelihood, a full DEGP model is built for inference.

This tutorial demonstrates SDEGP on the 2D **Branin-Hoo** function, comparing it against standard DEGP for first-order and second-order derivative models (Examples 1 and 2) and for derivatives observed at only some of the training points (Example 3).

---

Example 1: First-Order SDEGP on 2D Branin-Hoo
----------------------------------------------

Step 1: Import required packages
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. jupyter-execute::

   import numpy as np
   import sympy as sp
   import matplotlib.pyplot as plt
   from matplotlib.patches import Patch
   from scipy.stats import qmc

   from jetgp.full_degp.degp import degp
   from jetgp.sdegp.sdegp import sdegp
   from jetgp.sdegp.sliced_partition import balanced_kmeans_indices, partition_indices
   import jetgp.utils as utils

   print("Modules imported successfully.")

**Explanation:**
We import the ``degp`` module for the baseline, ``sdegp`` for the sliced model, and two partition helpers, ``balanced_kmeans_indices`` (the default) and ``partition_indices`` (the slicing option), to compare the two partitions in Step 4.

---

Step 2: Define the Branin-Hoo function and its derivatives
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. jupyter-execute::

   x1_sym, x2_sym = sp.symbols("x1 x2", real=True)

   # Branin-Hoo parameters
   a, b, c, r, s, t = (
       1.0,
       5.1 / (4 * sp.pi**2),
       5.0 / sp.pi,
       6.0,
       10.0,
       1.0 / (8 * sp.pi),
   )

   f_sym = a * (x2_sym - b * x1_sym**2 + c * x1_sym - r)**2 + \
           s * (1 - t) * sp.cos(x1_sym) + s

   # First derivatives
   df_dx1_sym = sp.diff(f_sym, x1_sym)
   df_dx2_sym = sp.diff(f_sym, x2_sym)

   # Lambdify for fast evaluation
   f_np = sp.lambdify([x1_sym, x2_sym], f_sym, "numpy")
   df_dx1_np = sp.lambdify([x1_sym, x2_sym], df_dx1_sym, "numpy")
   df_dx2_np = sp.lambdify([x1_sym, x2_sym], df_dx2_sym, "numpy")

   print("Branin-Hoo function defined.")
   print(f"f(x1, x2) = {f_sym}")

**Explanation:**
The Branin-Hoo function is a standard 2D benchmark with three global minima. We use SymPy to compute exact symbolic derivatives, then convert to NumPy functions for fast evaluation.

---

Step 3: Generate training data with Latin Hypercube Sampling
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. jupyter-execute::

   N_TRAIN = 15
   DIM = 2
   BOUNDS_LO = np.array([-5.0, 0.0])
   BOUNDS_HI = np.array([10.0, 15.0])

   sampler = qmc.LatinHypercube(d=DIM, seed=42)
   X_train = qmc.scale(sampler.random(n=N_TRAIN), BOUNDS_LO, BOUNDS_HI)

   y_train_vals = np.atleast_1d(f_np(X_train[:, 0], X_train[:, 1])).reshape(-1, 1)
   g1 = np.atleast_1d(df_dx1_np(X_train[:, 0], X_train[:, 1])).reshape(-1, 1)
   g2 = np.atleast_1d(df_dx2_np(X_train[:, 0], X_train[:, 1])).reshape(-1, 1)
   grads = np.hstack([g1, g2])

   print(f"X_train shape: {X_train.shape}")
   print(f"y_train shape: {y_train_vals.shape}")
   print(f"grads shape:   {grads.shape}")

**Explanation:**
We generate 15 training points via Latin Hypercube Sampling over the Branin domain :math:`x_1 \in [-5, 10]`, :math:`x_2 \in [0, 15]`. Function values and both partial derivatives are computed at every training point.

---

Step 4: Visualize the partitioning strategy
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. jupyter-execute::

   M = 5  # number of groups
   groups, edges = balanced_kmeans_indices(X_train, grads, M)   # default partition
   slices, slice_dim = partition_indices(X_train, grads, M)     # partition="slice"
   chain = [(i, i + 1) for i in range(M - 1)]

   S = np.mean(grads**2, axis=0)  # sensitivity indices
   dim_labels = [r'$x_1$', r'$x_2$']
   colors = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac']

   def draw_partition(ax, parts, links, title):
       centres = np.array([X_train[p].mean(axis=0) for p in parts])
       for i, j in links:  # tree links between group centres
           ax.plot(centres[[i, j], 0], centres[[i, j], 1], color='#6b6b6b', lw=1.5, zorder=1)
       for k, p in enumerate(parts):
           ax.scatter(X_train[p, 0], X_train[p, 1], s=80, color=colors[k],
                      edgecolors='white', linewidths=1.5, zorder=3)
           ax.annotate(str(k + 1), centres[k], ha='center', va='center', fontsize=9,
                       color='#222222', zorder=4,
                       bbox=dict(boxstyle='circle,pad=0.25', fc='white', ec='#6b6b6b', lw=1))
       pad = 0.04 * (BOUNDS_HI - BOUNDS_LO)  # keep edge points whole
       ax.set_xlim(BOUNDS_LO[0] - pad[0], BOUNDS_HI[0] + pad[0])
       ax.set_ylim(BOUNDS_LO[1] - pad[1], BOUNDS_HI[1] + pad[1])
       ax.set_aspect('equal')
       ax.set_xlabel(r'$x_1$'); ax.set_ylabel(r'$x_2$')
       ax.set_title(title, fontsize=12)
       for side in ('top', 'right'):
           ax.spines[side].set_visible(False)

   fig, axes = plt.subplots(1, 3, figsize=(15, 5), gridspec_kw={'width_ratios': [0.7, 1, 1]})

   # (a) sensitivity indices
   ax = axes[0]
   ax.bar(dim_labels, S, color='#257de0', width=0.5)
   for i, v in enumerate(S):
       ax.text(i, v, f'{v:.0f}', ha='center', va='bottom', fontsize=10, color='#222222')
   ax.set_ylabel(r'$S_k = \mathrm{mean}\,(\partial f / \partial x_k)^2$')
   ax.set_title('Sensitivity indices', fontsize=12)
   for side in ('top', 'right'):
       ax.spines[side].set_visible(False)

   # (b) slicing: slabs along the most sensitive input, linked as a chain
   draw_partition(axes[1], slices, chain,
                  f'partition="slice": chain of slabs along {dim_labels[slice_dim]}')
   for i in range(M - 1):
       edge = (X_train[slices[i], slice_dim].max() + X_train[slices[i + 1], slice_dim].min()) / 2
       (axes[1].axvline if slice_dim == 0 else axes[1].axhline)(edge, color='#b0b0b0', ls='--', lw=1, zorder=0)

   # (c) balanced k-means (default): compact equal-size groups, linked by a tree
   draw_partition(axes[2], groups, edges, 'partition="balanced_kmeans" (default): tree of groups')

   handles = [plt.Line2D([], [], marker='o', ls='', markersize=8, markerfacecolor=col,
                         markeredgecolor='white', label=f'Group {k + 1}') for k, col in enumerate(colors)]
   handles.append(plt.Line2D([], [], color='#6b6b6b', lw=1.5, label='Link (pair block)'))
   fig.legend(handles=handles, loc='lower center', ncol=6, frameon=False, fontsize=10)
   plt.tight_layout(rect=(0, 0.07, 1, 1))
   plt.show()

   deg = np.bincount(np.ravel(edges), minlength=M)
   print(f"Slicing:          sizes {[len(s) for s in slices]}, {2 * M - 3} submodels")
   print(f"Balanced k-means: sizes {[len(g) for g in groups]}, {len(edges) + int((deg > 1).sum())} submodels")

**Explanation:**
The left panel shows the sensitivity indices :math:`S_k = \mathrm{mean}((\partial f / \partial x_k)^2)` for each input; here :math:`x_1` is about three times as sensitive as :math:`x_2`. The middle panel shows the paper's slicing: five slabs along :math:`x_1`, linked as a chain, so points in one slab can be far apart in :math:`x_2` (slab 3 spans most of its range). The right panel shows the default balanced k-means: the same group sizes, but each group is compact once each input is scaled by :math:`\sqrt{S_k}`, which stretches :math:`x_1` by about 1.7 relative to :math:`x_2`. The groups are linked by a minimum spanning tree between their centres, and each link is one pair block. Here the tree happens to be a path; in general it can branch. Both partitions give 4 pair blocks and 3 correction blocks, 7 submodels in all.

---

Step 5: Build SDEGP and DEGP models
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. jupyter-execute::

   # --- SDEGP (sliced training, exact prediction) ---
   sdegp_model = sdegp(
       X_train, y_train_vals, grads,
       n_order=1, m=M,
       kernel="SE", kernel_type="anisotropic",
   )

   print(f"SDEGP model built: {sdegp_model.num_submodels} submodels, "
         f"weights = {sdegp_model.submodel_weights}")

   # --- Full DEGP baseline ---
   der_specs = utils.gen_OTI_indices(DIM, 1)
   all_pts = list(range(N_TRAIN))
   degp_model = degp(
       X_train,
       [y_train_vals, g1, g2],
       n_order=1,
       n_bases=DIM,
       der_indices=der_specs,
       derivative_locations=[all_pts, all_pts],
       normalize=True,
       kernel="SE",
       kernel_type="anisotropic",
   )

   print("DEGP model built.")

**Explanation:**
The SDEGP constructor takes raw ``(X, y, grads)``, partitions the points (balanced k-means unless you pass ``partition="slice"`` or your own function), and builds the submodels internally. By default it assumes every derivative up to ``n_order`` at every training point, so unlike DEGP it needs no ``der_indices``, ``derivative_locations`` or structured ``y_train`` list here. When only some derivatives are observed, SDEGP takes the same ``der_indices`` and ``derivative_locations`` as DEGP (Example 3).

---

Step 6: Visualize covariance matrices
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. jupyter-execute::

   # Evaluate at a fixed hyperparameter for illustration
   x0 = np.array([0.3, 0.3, 0.0, -4.0])  # [log10(theta1), log10(theta2), log10(sigma_f), log10(sigma_n)]

   from jetgp.sdegp import sdegp_utils
   from scipy.linalg import cho_factor

   ell = x0[:-1]
   sigma_n = x0[-1]

   # Compute full DEGP kernel matrix
   diffs = degp_model.differences_by_dim
   phi = degp_model.kernel_func(diffs, ell).copy()
   n_bases_rays = phi.get_active_bases()[-1]
   phi_exp = phi.get_all_derivs(n_bases_rays, 2 * degp_model.n_order)

   from jetgp.full_degp import degp_utils
   K_full = degp_utils.rbf_kernel(
       phi, phi_exp, degp_model.n_order, degp_model.n_bases,
       degp_model.flattened_der_indices, degp_model.powers,
       index=degp_model.derivative_locations
   )
   K_full.flat[::K_full.shape[0] + 1] += (10**sigma_n)**2

   # Compute one SDEGP pair-block and one correction-block kernel matrix
   diffs_s = sdegp_model.differences_by_dim
   phi_s = sdegp_model.kernel_func(diffs_s, ell).copy()
   n_bases_s = phi_s.get_active_bases()[-1]
   phi_exp_s = phi_s.get_all_derivs(n_bases_s, 2 * sdegp_model.n_order)

   # Pair block 0: the first linked pair of groups (weight +1)
   K_pair = sdegp_utils.rbf_kernel(
       phi_s, phi_exp_s, sdegp_model.n_order, sdegp_model.n_bases,
       sdegp_model.flattened_der_indices[0], sdegp_model.powers[0],
       index=sdegp_model.derivative_locations[0],
       function_locations=sdegp_model.function_locations[0],
   )
   K_pair.flat[::K_pair.shape[0] + 1] += (10**sigma_n)**2

   # First correction block: a single group (weight -(deg - 1))
   corr_idx = M - 1  # pair blocks come first, one per link: M - 1 of them
   K_corr = sdegp_utils.rbf_kernel(
       phi_s, phi_exp_s, sdegp_model.n_order, sdegp_model.n_bases,
       sdegp_model.flattened_der_indices[corr_idx], sdegp_model.powers[corr_idx],
       index=sdegp_model.derivative_locations[corr_idx],
       function_locations=sdegp_model.function_locations[corr_idx],
   )
   K_corr.flat[::K_corr.shape[0] + 1] += (10**sigma_n)**2

   fig, axes = plt.subplots(1, 3, figsize=(18, 5))

   im0 = axes[0].imshow(np.log10(np.abs(K_full) + 1e-15), cmap='viridis', aspect='auto')
   axes[0].set_title(f'Full DEGP Kernel ({K_full.shape[0]}x{K_full.shape[0]})', fontsize=12)
   fig.colorbar(im0, ax=axes[0], shrink=0.8, label=r'$\log_{10}|K|$')

   im1 = axes[1].imshow(np.log10(np.abs(K_pair) + 1e-15), cmap='viridis', aspect='auto')
   axes[1].set_title(f'Pair Block (w={sdegp_model.submodel_weights[0]:+g}, {K_pair.shape[0]}x{K_pair.shape[0]})', fontsize=12)
   fig.colorbar(im1, ax=axes[1], shrink=0.8, label=r'$\log_{10}|K|$')

   im2 = axes[2].imshow(np.log10(np.abs(K_corr) + 1e-15), cmap='viridis', aspect='auto')
   axes[2].set_title(f'Correction Block (w={sdegp_model.submodel_weights[corr_idx]:+g}, {K_corr.shape[0]}x{K_corr.shape[0]})', fontsize=12)
   fig.colorbar(im2, ax=axes[2], shrink=0.8, label=r'$\log_{10}|K|$')

   for ax in axes:
       ax.set_xlabel('Constraint index')
       ax.set_ylabel('Constraint index')

   plt.tight_layout()
   plt.show()

   print(f"Full DEGP matrix size:     {K_full.shape[0]} x {K_full.shape[0]}")
   print(f"Pair block matrix size:    {K_pair.shape[0]} x {K_pair.shape[0]}")
   print(f"Correction block matrix:   {K_corr.shape[0]} x {K_corr.shape[0]}")

**Explanation:**
The full DEGP kernel matrix has size :math:`N(1+d) \times N(1+d)` — for 15 points and 2 derivatives that is :math:`45 \times 45`. Each SDEGP submodel operates on a subset of these constraints: a pair block covers two linked groups (6 points, :math:`18 \times 18` here) and a correction block a single group (3 points, :math:`9 \times 9`), so their kernel matrices are much smaller. This is the source of the computational speedup.

---

Step 7: Optimize hyperparameters
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. jupyter-execute::

   import time

   # --- SDEGP optimization ---
   t0 = time.perf_counter()
   params_sdegp = sdegp_model.optimize_hyperparameters(
       optimizer='jade',
       pop_size=30,
       n_generations=20,
       local_opt_every=20,
       debug=False,
   )
   t_sdegp = time.perf_counter() - t0

   # --- DEGP optimization ---
   t0 = time.perf_counter()
   params_degp = degp_model.optimize_hyperparameters(
       optimizer='jade',
       pop_size=30,
       n_generations=20,
       local_opt_every=20,
       debug=False,
   )
   t_degp = time.perf_counter() - t0

   print(f"SDEGP optimized params: {params_sdegp}  ({t_sdegp:.2f}s)")
   print(f"DEGP  optimized params: {params_degp}   ({t_degp:.2f}s)")
   print(f"Speedup: {t_degp / t_sdegp:.2f}x")

**Explanation:**
Both models use the same optimizer settings for a fair comparison. On a problem this small, SDEGP is slower (the printed speedup is below 1): with only 45 constraints, the savings from smaller matrices are outweighed by the extra work of handling seven submodels. The advantage appears as the number of training points and dimensions grows, because the cost of factorizing the full kernel matrix grows with the cube of its size while each submodel stays small. On the 20-dimensional Morris function with 100 training points, for example, SDEGP with :math:`m = 9` trained about three times faster than DEGP (7 s against 21 s on a laptop) and about five times faster with :math:`m = 20`; in both cases its prediction error was somewhat larger, by 15–25%.

---

Step 8: Compare predictions
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. jupyter-execute::

   # Dense test grid
   n_grid = 50
   x1_test = np.linspace(BOUNDS_LO[0], BOUNDS_HI[0], n_grid)
   x2_test = np.linspace(BOUNDS_LO[1], BOUNDS_HI[1], n_grid)
   X1_test, X2_test = np.meshgrid(x1_test, x2_test)
   X_test = np.column_stack([X1_test.flatten(), X2_test.flatten()])

   y_true = np.atleast_1d(f_np(X_test[:, 0], X_test[:, 1])).reshape(n_grid, n_grid)

   # SDEGP predictions
   y_pred_sdegp = sdegp_model.predict(X_test, params_sdegp, calc_cov=False, return_deriv=False)
   if isinstance(y_pred_sdegp, tuple):
       y_pred_sdegp = y_pred_sdegp[0]
   y_pred_sdegp = np.asarray(y_pred_sdegp).flatten().reshape(n_grid, n_grid)

   # DEGP predictions
   y_pred_degp = degp_model.predict(X_test, params_degp, calc_cov=False, return_deriv=False)
   if isinstance(y_pred_degp, tuple):
       y_pred_degp = y_pred_degp[0]
   y_pred_degp = np.asarray(y_pred_degp).flatten().reshape(n_grid, n_grid)

   # Errors
   err_sdegp = np.abs(y_true - y_pred_sdegp)
   err_degp = np.abs(y_true - y_pred_degp)

   # NRMSE
   nrmse_sdegp = np.sqrt(np.mean((y_true - y_pred_sdegp)**2)) / np.std(y_true)
   nrmse_degp = np.sqrt(np.mean((y_true - y_pred_degp)**2)) / np.std(y_true)

   fig, axes = plt.subplots(2, 3, figsize=(18, 10))

   # Top row: predictions
   levels = np.linspace(y_true.min(), y_true.max(), 30)
   cs0 = axes[0, 0].contourf(X1_test, X2_test, y_true, levels=levels, cmap='RdYlBu_r')
   axes[0, 0].scatter(X_train[:, 0], X_train[:, 1], c='k', s=30, zorder=3)
   axes[0, 0].set_title('True Branin-Hoo', fontsize=13)
   fig.colorbar(cs0, ax=axes[0, 0])

   cs1 = axes[0, 1].contourf(X1_test, X2_test, y_pred_degp, levels=levels, cmap='RdYlBu_r')
   axes[0, 1].scatter(X_train[:, 0], X_train[:, 1], c='k', s=30, zorder=3)
   axes[0, 1].set_title(f'DEGP Prediction (NRMSE={nrmse_degp:.4f})', fontsize=13)
   fig.colorbar(cs1, ax=axes[0, 1])

   cs2 = axes[0, 2].contourf(X1_test, X2_test, y_pred_sdegp, levels=levels, cmap='RdYlBu_r')
   axes[0, 2].scatter(X_train[:, 0], X_train[:, 1], c='k', s=30, zorder=3)
   axes[0, 2].set_title(f'SDEGP Prediction (NRMSE={nrmse_sdegp:.4f})', fontsize=13)
   fig.colorbar(cs2, ax=axes[0, 2])

   # Bottom row: errors
   err_max = max(err_degp.max(), err_sdegp.max())
   err_levels = np.linspace(0, err_max, 30)

   axes[1, 0].axis('off')  # empty

   cs3 = axes[1, 1].contourf(X1_test, X2_test, err_degp, levels=err_levels, cmap='Reds')
   axes[1, 1].scatter(X_train[:, 0], X_train[:, 1], c='k', s=30, zorder=3)
   axes[1, 1].set_title('DEGP Absolute Error', fontsize=13)
   fig.colorbar(cs3, ax=axes[1, 1])

   cs4 = axes[1, 2].contourf(X1_test, X2_test, err_sdegp, levels=err_levels, cmap='Reds')
   axes[1, 2].scatter(X_train[:, 0], X_train[:, 1], c='k', s=30, zorder=3)
   axes[1, 2].set_title('SDEGP Absolute Error', fontsize=13)
   fig.colorbar(cs4, ax=axes[1, 2])

   for ax in axes.flat:
       if ax.get_visible() and ax.has_data():
           ax.set_xlabel(r'$x_1$')
           ax.set_ylabel(r'$x_2$')

   plt.tight_layout()
   plt.show()

   print(f"DEGP  NRMSE: {nrmse_degp:.6f}")
   print(f"SDEGP NRMSE: {nrmse_sdegp:.6f}")

**Explanation:**
Both models reproduce the function closely: the predictions are visually indistinguishable from the true surface, and both NRMSE values are well under 1% of the function's standard deviation. The errors follow the same pattern, concentrated in the top-left corner far from the training points, where SDEGP's error is somewhat larger. With only 15 points, the full likelihood usually gives slightly better hyperparameters: in our tests on Branin, SDEGP was more accurate than DEGP in 1 of 10 designs with 15 points and in 5 of 10 with 30.

---

Step 9: Likelihood surface comparison
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. jupyter-execute::

   # Sweep theta1 and theta2 with sigma_f fixed at the DEGP optimum. The noise is set to
   # sigma_n = sigma_f * 1e-4 instead of its optimum (about 1e-11 here), so the kernel
   # matrix stays well conditioned across the grid.
   from matplotlib.colors import LinearSegmentedColormap

   seq_cmap = LinearSegmentedColormap.from_list(
       'blues', ['#cce3fd', '#6aabf1', '#257de0', '#1757ac', '#0e3d7e'])
   div_cmap = LinearSegmentedColormap.from_list('blue_red', ['#257de0', '#efefef', '#ec4647'])

   def nll_surface(model, sigma_f, theta1_range, theta2_range):
       """NLL on a (theta1, theta2) grid with sigma_f fixed and sigma_n = sigma_f * 1e-4.
       Points where the optimizer reports a failed factorization are left blank (NaN)."""
       T1, T2 = np.meshgrid(theta1_range, theta2_range)
       grid = np.empty_like(T1)
       for i in range(T1.shape[0]):
           for j in range(T1.shape[1]):
               x0 = np.array([T1[i, j], T2[i, j], sigma_f, sigma_f - 4.0])
               grid[i, j] = model.optimizer.nll_wrapper(x0)
       grid[grid >= 1e6] = np.nan
       return T1, T2, grid

   def plot_nll_surfaces(T1, T2, nll_degp, nll_sdegp, title_suffix=''):
       top = 30.0  # show NLL up to 30 above each surface's own minimum
       d_degp = nll_degp - np.nanmin(nll_degp)
       d_sdegp = nll_sdegp - np.nanmin(nll_sdegp)
       # DEGP: open ring, SDEGP: filled triangle, so both stay visible when they coincide
       minima = {'DEGP minimum': (np.unravel_index(np.nanargmin(nll_degp), T1.shape),
                                  dict(marker='o', ms=15, mfc='none', mec='#222222', mew=2)),
                 'SDEGP minimum': (np.unravel_index(np.nanargmin(nll_sdegp), T1.shape),
                                   dict(marker='^', ms=9, mfc='#222222', mec='white', mew=1))}

       fig, axes = plt.subplots(1, 3, figsize=(18, 5.4))
       for ax, d, name in ((axes[0], d_degp, 'DEGP'), (axes[1], d_sdegp, 'SDEGP')):
           cs = ax.contourf(T1, T2, np.clip(d, None, top), levels=np.linspace(0, top, 31),
                            cmap=seq_cmap)
           ax.contour(T1, T2, d, levels=[1, 3, 10], colors='#222222', linewidths=0.8)
           ax.set_title(f'{name}: NLL above its minimum{title_suffix}', fontsize=12)
           fig.colorbar(cs, ax=ax, ticks=[0, 10, 20, 30], label=r'$\Delta$NLL')

       # Difference only where at least one surface is within `top` of its minimum
       near = (d_degp < top) | (d_sdegp < top)
       diff = np.where(near, np.clip(d_sdegp - d_degp, -top, top), np.nan)
       cs = axes[2].contourf(T1, T2, diff, levels=np.linspace(-top, top, 31), cmap=div_cmap)
       axes[2].set_title(f'Shape difference (SDEGP $-$ DEGP){title_suffix}', fontsize=12)
       fig.colorbar(cs, ax=axes[2], ticks=[-30, -15, 0, 15, 30], label=r'$\Delta$NLL difference')

       for ax in axes:
           for label, ((i, j), style) in minima.items():
               ax.plot(T1[i, j], T2[i, j], ls='none', label=label, **style)
           ax.set_xlim(T1.min(), T1.max())
           ax.set_ylim(T2.min(), T2.max())
           ax.set_xlabel(r'$\log_{10}(\theta_1)$')
           ax.set_ylabel(r'$\log_{10}(\theta_2)$')
       handles, labels = axes[0].get_legend_handles_labels()
       fig.legend(handles, labels, loc='lower center', ncol=2, frameon=False, fontsize=11)
       plt.tight_layout(rect=(0, 0.07, 1, 1))
       plt.show()
       for label, ((i, j), _) in minima.items():
           print(f"{label:14s} at (log10 theta1, log10 theta2) = ({T1[i, j]:.3f}, {T2[i, j]:.3f})")
       n_failed = int(np.isnan(nll_degp).sum() + np.isnan(nll_sdegp).sum())
       print(f"Failed grid points (blank): {n_failed}")

   theta1_range = np.linspace(-0.6, 0.4, 40)
   theta2_range = np.linspace(-1.9, -0.9, 40)
   T1, T2, nll_degp_grid = nll_surface(degp_model, params_degp[-2], theta1_range, theta2_range)
   _, _, nll_sdegp_grid = nll_surface(sdegp_model, params_degp[-2], theta1_range, theta2_range)
   plot_nll_surfaces(T1, T2, nll_degp_grid, nll_sdegp_grid)

**Explanation:**
Each panel sweeps the two length scales with :math:`\sigma_f` fixed at the DEGP optimum and the noise set to :math:`\sigma_n = 10^{-4}\sigma_f`, because the optimizer's own noise value (about :math:`10^{-11}`) makes the kernel matrix nearly singular. Each surface is drawn relative to its own minimum, with contours 1, 3 and 10 above it, so the panels compare shapes. The two valleys overlap, but not exactly: SDEGP's minimum sits at about 16% shorter :math:`\theta_1` and 13% longer :math:`\theta_2`, and because DEGP's valley is narrow in :math:`\theta_1`, that point lies 40 above DEGP's minimum on the full likelihood (off the colour scale in the left panel). With only 15 points the sliced likelihood is a coarse approximation; in the second-order example below, the two minima coincide. The shift costs some accuracy but not much, as Step 8 showed.

---

Summary
~~~~~~~
This example demonstrates first-order SDEGP on the 2D Branin-Hoo function:

- Balanced k-means splits the points into compact, equal-size groups linked by a tree (the paper's slicing is available with ``partition="slice"``)
- Each submodel's kernel matrix is much smaller than the full one (:math:`18 \times 18` and :math:`9 \times 9` against :math:`45 \times 45`)
- The likelihood valleys of SDEGP and DEGP overlap; with only 15 points, SDEGP's minimum is slightly shifted
- Predictions are nearly as accurate as DEGP's
- With only 15 points SDEGP trains more slowly than DEGP; its advantage appears on larger problems (about three times faster on a 20-dimensional problem with 100 points, see Step 7)

---

Example 2: Second-Order SDEGP on 2D Branin-Hoo
------------------------------------------------

Overview
~~~~~~~~
Extend the comparison to **second-order derivatives**. With second-order information, the kernel matrix grows to :math:`N(1 + d + d_2) \times N(1 + d + d_2)` where :math:`d_2` is the number of second-order derivative components. The computational savings from slicing become more pronounced.

---

Step 1: Compute second-order derivatives
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. jupyter-execute::

   # Second-order derivatives (main diagonal of Hessian)
   d2f_dx1x1_sym = sp.diff(f_sym, x1_sym, x1_sym)
   d2f_dx2x2_sym = sp.diff(f_sym, x2_sym, x2_sym)
   d2f_dx1x2_sym = sp.diff(f_sym, x1_sym, x2_sym)

   d2f_dx1x1_np = sp.lambdify([x1_sym, x2_sym], d2f_dx1x1_sym, "numpy")
   d2f_dx2x2_np = sp.lambdify([x1_sym, x2_sym], d2f_dx2x2_sym, "numpy")
   d2f_dx1x2_np = sp.lambdify([x1_sym, x2_sym], d2f_dx1x2_sym, "numpy")

   # np.broadcast_to ensures constant derivatives (e.g. d2f/dx2^2 = 2)
   # are expanded to the correct (N,1) shape
   h11 = np.broadcast_to(np.atleast_1d(d2f_dx1x1_np(X_train[:, 0], X_train[:, 1])),
                          (N_TRAIN,)).reshape(-1, 1).copy()
   h22 = np.broadcast_to(np.atleast_1d(d2f_dx2x2_np(X_train[:, 0], X_train[:, 1])),
                          (N_TRAIN,)).reshape(-1, 1).copy()
   h12 = np.broadcast_to(np.atleast_1d(d2f_dx1x2_np(X_train[:, 0], X_train[:, 1])),
                          (N_TRAIN,)).reshape(-1, 1).copy()

   print(f"d2f/dx1^2 shape: {h11.shape}")
   print(f"d2f/dx2^2 shape: {h22.shape}")
   print(f"d2f/dx1dx2 shape: {h12.shape}")

**Explanation:**
For the second-order model we compute the three independent second derivatives: :math:`\partial^2 f/\partial x_1^2`, :math:`\partial^2 f/\partial x_2^2`, and the mixed partial :math:`\partial^2 f/\partial x_1 \partial x_2`.

---

Step 2: Build second-order DEGP model
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. jupyter-execute::

   # Second-order derivative indices
   der_specs_2 = utils.gen_OTI_indices(DIM, 2)
   all_pts = list(range(N_TRAIN))

   # Number of derivative types: 2 first-order + 3 second-order = 5
   n_deriv_types = sum(len(group) for group in der_specs_2)
   print(f"Derivative types (n_order=2): {n_deriv_types}")
   print(f"der_indices structure: {der_specs_2}")

   y_train_2 = [
       y_train_vals,  # function values
       g1, g2,        # first derivatives
       h11, h12, h22  # second derivatives (d2f/dx1^2, d2f/dx1dx2, d2f/dx2^2)
   ]

   degp_model_2 = degp(
       X_train,
       y_train_2,
       n_order=2,
       n_bases=DIM,
       der_indices=der_specs_2,
       derivative_locations=[all_pts] * n_deriv_types,
       normalize=True,
       kernel="SE",
       kernel_type="anisotropic",
   )

   print(f"Second-order DEGP built.")
   print(f"Total constraints: {N_TRAIN * (1 + n_deriv_types)} "
         f"({N_TRAIN} function + {N_TRAIN * n_deriv_types} derivatives)")

**Explanation:**
With second-order derivatives in 2D, each training point contributes 6 constraints (1 function value + 2 first derivatives + 3 second derivatives), making the full kernel matrix :math:`90 \times 90` for 15 training points, while SDEGP's largest block covers 6 points, :math:`36 \times 36`.

---

Step 3: Build second-order SDEGP model
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. jupyter-execute::

   # For SDEGP, we need to stack all derivatives: first-order + second-order
   grads_2 = np.hstack([g1, g2, h11, h12, h22])

   sdegp_model_2 = sdegp(
       X_train, y_train_vals, grads_2,
       n_order=2, m=M,
       kernel="SE", kernel_type="anisotropic",
   )

   print(f"Second-order SDEGP built: {sdegp_model_2.num_submodels} submodels")
   print(f"Partition: {sdegp_model_2.partition}, group sizes "
         f"{[len(g) for g in sdegp_model_2.slices]}")

**Explanation:**
The SDEGP constructor accepts all derivative observations stacked column-wise: first the :math:`d` first-order gradients, then the second-order derivatives in the same order as ``gen_OTI_indices(DIM, 2)``. The constructor handles the partition and submodel construction automatically. The partition uses only the first-order gradients, so the groups and links are the same as in Example 1.

---

Step 4: Optimize and compare
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. jupyter-execute::

   # --- SDEGP optimization ---
   t0 = time.perf_counter()
   params_sdegp_2 = sdegp_model_2.optimize_hyperparameters(
       optimizer='jade',
       pop_size=30,
       n_generations=20,
       local_opt_every=20,
       debug=False,
   )
   t_sdegp_2 = time.perf_counter() - t0

   # --- DEGP optimization ---
   t0 = time.perf_counter()
   params_degp_2 = degp_model_2.optimize_hyperparameters(
       optimizer='jade',
       pop_size=30,
       n_generations=20,
       local_opt_every=20,
       debug=False,
   )
   t_degp_2 = time.perf_counter() - t0

   print(f"SDEGP optimized: {params_sdegp_2}  ({t_sdegp_2:.2f}s)")
   print(f"DEGP  optimized: {params_degp_2}   ({t_degp_2:.2f}s)")
   print(f"Speedup: {t_degp_2 / t_sdegp_2:.2f}x")

---

Step 5: Compare second-order predictions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. jupyter-execute::

   # SDEGP predictions
   y_pred_sdegp_2 = sdegp_model_2.predict(
       X_test, params_sdegp_2, calc_cov=False, return_deriv=False
   )
   if isinstance(y_pred_sdegp_2, tuple):
       y_pred_sdegp_2 = y_pred_sdegp_2[0]
   y_pred_sdegp_2 = np.asarray(y_pred_sdegp_2).flatten().reshape(n_grid, n_grid)

   # DEGP predictions
   y_pred_degp_2 = degp_model_2.predict(
       X_test, params_degp_2, calc_cov=False, return_deriv=False
   )
   if isinstance(y_pred_degp_2, tuple):
       y_pred_degp_2 = y_pred_degp_2[0]
   y_pred_degp_2 = np.asarray(y_pred_degp_2).flatten().reshape(n_grid, n_grid)

   # Errors
   err_sdegp_2 = np.abs(y_true - y_pred_sdegp_2)
   err_degp_2 = np.abs(y_true - y_pred_degp_2)
   nrmse_sdegp_2 = np.sqrt(np.mean((y_true - y_pred_sdegp_2)**2)) / np.std(y_true)
   nrmse_degp_2 = np.sqrt(np.mean((y_true - y_pred_degp_2)**2)) / np.std(y_true)

   fig, axes = plt.subplots(2, 3, figsize=(18, 10))

   levels = np.linspace(y_true.min(), y_true.max(), 30)

   cs0 = axes[0, 0].contourf(X1_test, X2_test, y_true, levels=levels, cmap='RdYlBu_r')
   axes[0, 0].scatter(X_train[:, 0], X_train[:, 1], c='k', s=30, zorder=3)
   axes[0, 0].set_title('True Branin-Hoo', fontsize=13)
   fig.colorbar(cs0, ax=axes[0, 0])

   cs1 = axes[0, 1].contourf(X1_test, X2_test, y_pred_degp_2, levels=levels, cmap='RdYlBu_r')
   axes[0, 1].scatter(X_train[:, 0], X_train[:, 1], c='k', s=30, zorder=3)
   axes[0, 1].set_title(f'DEGP 2nd-Order (NRMSE={nrmse_degp_2:.4f})', fontsize=13)
   fig.colorbar(cs1, ax=axes[0, 1])

   cs2 = axes[0, 2].contourf(X1_test, X2_test, y_pred_sdegp_2, levels=levels, cmap='RdYlBu_r')
   axes[0, 2].scatter(X_train[:, 0], X_train[:, 1], c='k', s=30, zorder=3)
   axes[0, 2].set_title(f'SDEGP 2nd-Order (NRMSE={nrmse_sdegp_2:.4f})', fontsize=13)
   fig.colorbar(cs2, ax=axes[0, 2])

   err_max_2 = max(err_degp_2.max(), err_sdegp_2.max())
   err_levels_2 = np.linspace(0, err_max_2, 30)

   axes[1, 0].axis('off')

   cs3 = axes[1, 1].contourf(X1_test, X2_test, err_degp_2, levels=err_levels_2, cmap='Reds')
   axes[1, 1].scatter(X_train[:, 0], X_train[:, 1], c='k', s=30, zorder=3)
   axes[1, 1].set_title('DEGP 2nd-Order Error', fontsize=13)
   fig.colorbar(cs3, ax=axes[1, 1])

   cs4 = axes[1, 2].contourf(X1_test, X2_test, err_sdegp_2, levels=err_levels_2, cmap='Reds')
   axes[1, 2].scatter(X_train[:, 0], X_train[:, 1], c='k', s=30, zorder=3)
   axes[1, 2].set_title('SDEGP 2nd-Order Error', fontsize=13)
   fig.colorbar(cs4, ax=axes[1, 2])

   for ax in axes.flat:
       if ax.get_visible() and ax.has_data():
           ax.set_xlabel(r'$x_1$')
           ax.set_ylabel(r'$x_2$')

   plt.tight_layout()
   plt.show()

   print(f"\nSecond-order results:")
   print(f"  DEGP  NRMSE: {nrmse_degp_2:.6f}")
   print(f"  SDEGP NRMSE: {nrmse_sdegp_2:.6f}")

**Explanation:**
Second-order derivatives add curvature information, and both models become much more accurate: NRMSE drops by more than an order of magnitude from Example 1. As in Example 1, SDEGP's error is somewhat larger than DEGP's at this sample size.

---

Step 6: Second-order likelihood surface
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. jupyter-execute::

   # Same sweep and plots as Step 9 of Example 1, at the second-order DEGP's sigma_f.
   # The second-order valley is narrower, so the window is smaller.
   theta1_range_2 = np.linspace(-0.25, 0.25, 40)
   theta2_range_2 = np.linspace(-1.25, -0.55, 40)
   T1_2, T2_2, nll_degp_2_grid = nll_surface(degp_model_2, params_degp_2[-2],
                                             theta1_range_2, theta2_range_2)
   _, _, nll_sdegp_2_grid = nll_surface(sdegp_model_2, params_degp_2[-2],
                                        theta1_range_2, theta2_range_2)
   plot_nll_surfaces(T1_2, T2_2, nll_degp_2_grid, nll_sdegp_2_grid, title_suffix=' (2nd order)')

**Explanation:**
With second-order data the two likelihoods agree much more closely than in Example 1: the minima coincide to within one grid step (3–4% in each length scale), and near the minimum the valleys have nearly the same shape; the differences grow away from it (right panel). The window is narrower than in Example 1 because the curvature data pin the length scales down more tightly.

---

Summary
~~~~~~~
This tutorial demonstrated the SDEGP module on the 2D Branin-Hoo function:

- **Partitioning:** By default, balanced k-means splits the training points into compact, equal-size groups linked by a tree; ``partition="slice"`` gives Cheng & Zimmermann's slicing
- **Covariance structure:** Each submodel's kernel matrix is much smaller than the full matrix, so each Cholesky factorization is cheaper
- **Likelihood approximation:** The sliced and full likelihoods have overlapping valleys; with 15 points the first-order minimum is slightly shifted, and with second-order data the minima coincide
- **Prediction quality:** SDEGP's predictions are nearly as accurate as full DEGP's, for both first- and second-order models
- **Computational savings:** SDEGP pays off as problems grow: in this tutorial, with 15 points, it trains about 4 times more slowly than DEGP with first-order data and about 2 times more slowly with second-order data, while on a 20-dimensional problem with 100 points it trains three to five times faster, depending on :math:`m`

---

Example 3: Incomplete Derivative Data
-------------------------------------

Overview
~~~~~~~~
Derivatives are not always available at every training point: an adjoint solver may provide only some of them, or a measurement may cover only part of the design space. SDEGP takes the same derivative specification as DEGP: ``der_indices`` lists which derivatives are observed, and ``derivative_locations`` lists the training points where each one is. Here we keep :math:`\partial f/\partial x_1` at all 15 points of Example 1, but :math:`\partial f/\partial x_2` only where :math:`x_1 < 2.5`.

Step 1: Mark which derivatives are observed
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. jupyter-execute::

   der_indices_3 = [[[[1, 1]], [[2, 1]]]]                  # df/dx1, df/dx2
   locs_dx1 = list(range(N_TRAIN))                         # df/dx1 at every point
   locs_dx2 = [i for i in range(N_TRAIN) if X_train[i, 0] < 2.5]  # df/dx2 on the left only
   derivative_locations_3 = [locs_dx1, locs_dx2]

   # SDEGP: one array, one column per derivative; entries at unlisted points are ignored
   grads_3 = grads.copy()
   grads_3[[i for i in range(N_TRAIN) if i not in locs_dx2], 1] = np.nan

   print(f"df/dx1 observed at {len(locs_dx1)} points, df/dx2 at {len(locs_dx2)} points")

**Explanation:**
``der_indices`` uses DEGP's format: each derivative is a list of ``[input, order]`` pairs, so ``[[1, 1]]`` is :math:`\partial f/\partial x_1`. SDEGP keeps a single ``grads`` array with one column per derivative in ``der_indices``; the values at points not listed in ``derivative_locations`` are ignored, so ``NaN`` is a natural filler. DEGP instead takes one array per derivative, holding only the observed values.

---

Step 2: Build SDEGP and DEGP with the same derivative specification
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. jupyter-execute::

   M3 = 3  # groups of 5 points (see below)

   sdegp_model_3 = sdegp(
       X_train, y_train_vals, grads_3,
       n_order=1, m=M3,
       der_indices=der_indices_3,
       derivative_locations=derivative_locations_3,
       kernel="SE", kernel_type="anisotropic",
   )

   degp_model_3 = degp(
       X_train,
       [y_train_vals, g1, g2[locs_dx2]],
       n_order=1,
       n_bases=DIM,
       der_indices=der_indices_3,
       derivative_locations=derivative_locations_3,
       normalize=True,
       kernel="SE",
       kernel_type="anisotropic",
   )

   print(f"SDEGP: {sdegp_model_3.num_submodels} submodels")
   for k in range(sdegp_model_3.num_submodels):
       n_pts = len(sdegp_model_3.function_locations[k])
       n_dx2 = len(sdegp_model_3.derivative_locations[k][1])
       print(f"  submodel {k + 1}: {n_pts} points, df/dx2 at {n_dx2} of them")

**Explanation:**
Both models receive the same ``der_indices`` and ``derivative_locations``. Each SDEGP submodel keeps, for each derivative, the observations at those of its points where that derivative was observed, so the submodels hold :math:`\partial f/\partial x_2` at different fractions of their points.

We use :math:`m = 3` here rather than 5: with 15 points, :math:`m = 5` leaves only 3 points per group, which makes the sliced likelihood a noisy guide to the hyperparameters. Across 10 other Branin designs with 15 points, with every derivative observed or with :math:`\partial f/\partial x_2` on the left half only, SDEGP's median error was under twice DEGP's with :math:`m = 3`, but two to five times DEGP's with :math:`m = 5`.

The partition still ranks the inputs by their sensitivity :math:`S_k`, now averaging each first derivative over the points where it was observed (here :math:`S_2` comes from 7 points). An input with no first derivative at all counts as average importance (the mean of the known :math:`S_k`), and ``partition="slice"`` cuts along the most sensitive input that has first-order data. In tests on three benchmark functions with 100 points, with half of the first-derivative data removed in several patterns, these choices trained about as well as the true sensitivities: prediction errors within a few percent on average.

---

Step 3: Optimize and compare predictions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. jupyter-execute::

   params_sdegp_3 = sdegp_model_3.optimize_hyperparameters(
       optimizer='jade', pop_size=30, n_generations=20, local_opt_every=20, debug=False,
   )
   params_degp_3 = degp_model_3.optimize_hyperparameters(
       optimizer='jade', pop_size=30, n_generations=20, local_opt_every=20, debug=False,
   )

   y_pred_sdegp_3 = np.asarray(sdegp_model_3.predict(X_test, params_sdegp_3)).reshape(n_grid, n_grid)
   y_pred_degp_3 = np.asarray(degp_model_3.predict(X_test, params_degp_3)).reshape(n_grid, n_grid)
   nrmse_sdegp_3 = np.sqrt(np.mean((y_true - y_pred_sdegp_3)**2)) / np.std(y_true)
   nrmse_degp_3 = np.sqrt(np.mean((y_true - y_pred_degp_3)**2)) / np.std(y_true)

   err_degp_3 = np.abs(y_true - y_pred_degp_3)
   err_sdegp_3 = np.abs(y_true - y_pred_sdegp_3)
   err_levels_3 = np.linspace(0, max(err_degp_3.max(), err_sdegp_3.max()), 30)
   has_dx2 = np.isin(np.arange(N_TRAIN), locs_dx2)
   pad = 0.04 * (BOUNDS_HI - BOUNDS_LO)  # keep edge points whole
   from matplotlib.ticker import MaxNLocator

   fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
   for ax, err, name, nrmse in [(axes[0], err_degp_3, 'DEGP', nrmse_degp_3),
                                (axes[1], err_sdegp_3, 'SDEGP', nrmse_sdegp_3)]:
       cs = ax.contourf(X1_test, X2_test, err, levels=err_levels_3, cmap='Reds')
       ax.axvline(2.5, color='#6b6b6b', ls='--', lw=1)
       ax.scatter(X_train[has_dx2, 0], X_train[has_dx2, 1], s=70, c='k',
                  edgecolors='white', linewidths=1.2, zorder=3)
       ax.scatter(X_train[~has_dx2, 0], X_train[~has_dx2, 1], s=70, facecolors='white',
                  edgecolors='k', linewidths=1.5, zorder=3)
       ax.set_xlim(BOUNDS_LO[0] - pad[0], BOUNDS_HI[0] + pad[0])
       ax.set_ylim(BOUNDS_LO[1] - pad[1], BOUNDS_HI[1] + pad[1])
       ax.set_title(f'{name} absolute error (NRMSE = {nrmse:.4f})', fontsize=12)
       ax.set_xlabel(r'$x_1$'); ax.set_ylabel(r'$x_2$')
       ticks = MaxNLocator(5).tick_values(0, err_levels_3[-1])
       cbar = fig.colorbar(cs, ax=ax, ticks=ticks[ticks <= err_levels_3[-1]], format='%g')

   handles = [plt.Line2D([], [], marker='o', ls='', markersize=8, markerfacecolor='k',
                         markeredgecolor='white',
                         label=r'$f$, $\partial f/\partial x_1$, $\partial f/\partial x_2$'),
              plt.Line2D([], [], marker='o', ls='', markersize=8, markerfacecolor='white',
                         markeredgecolor='k', label=r'$f$, $\partial f/\partial x_1$ only'),
              plt.Line2D([], [], color='#6b6b6b', ls='--', lw=1, label=r'$x_1 = 2.5$')]
   fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, fontsize=10)
   plt.tight_layout(rect=(0, 0.07, 1, 1))
   plt.show()

   print(f"DEGP  NRMSE: {nrmse_degp_3:.6f}")
   print(f"SDEGP NRMSE: {nrmse_sdegp_3:.6f}")

**Explanation:**
Filled markers have both derivatives; open markers have only :math:`\partial f/\partial x_1`. SDEGP's error is about 30% larger than DEGP's. Both models' largest errors lie at the edges of the domain, far from the training points: along the right edge, where :math:`\partial f/\partial x_2` is missing, and for SDEGP also in the top-left corner, as in Example 1.

SDEGP also takes DEGP's other options: ``sigma_data`` for known observation noise (one standard deviation per observation, in DEGP's order: function values, then each derivative at its locations), ``n_order=0`` for function values only (pass ``grads=None``), and ``predict(..., return_full_cov=True)`` for the full predictive covariance.

Summary
~~~~~~~
- **Same derivative specification as DEGP:** ``der_indices`` and ``derivative_locations``, with ``grads`` as one array whose unobserved entries are ignored
- **Partition:** sensitivities come from the observed derivatives; an input with none counts as average importance
- **Group size matters:** with few points, keep enough points per group (here :math:`m = 3`, groups of 5)

The SDEGP API is intentionally simple: pass raw ``(X, y, grads)`` and the number of groups ``m`` (optionally ``partition``), and the module handles partitioning, submodel construction, and exact prediction internally. For incomplete derivative data, add ``der_indices`` and ``derivative_locations`` as in DEGP.
