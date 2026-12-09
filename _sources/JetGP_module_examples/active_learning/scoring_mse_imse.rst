Scoring Candidates with MSE and IMSE
====================================

Overview
--------
``jetgp.active_learning`` scores possible new observations of a trained model: function values,
partial derivatives of any order and directional derivatives, alone or combined into *bundles*
(what one model run returns). It provides the scores and leaves the loop to you: which
observations to consider, what they cost and when to retrain the hyperparameters.

This example trains a first-order DEGP in 2D, then

1. builds observations and bundles,
2. computes their posterior covariances,
3. maps two criteria over candidate points: **MSE** (the posterior variance left at the
   candidate) and **IMSE** reduction (how much the posterior variance of :math:`f`, integrated
   over the domain, would drop),
4. compares bundles with their own costs, and
5. weights the IMSE by an input density.

The model scores derivatives beyond its training order: a first-order DEGP scores bundles with
Hessian entries. The theory is in :doc:`/theory/variance_acquisition`; the API in
:doc:`/api/active_learning`.

---

Step 1: Train a DEGP
--------------------

.. jupyter-execute::

   import numpy as np
   import matplotlib.pyplot as plt
   from scipy.stats import qmc
   from jetgp.full_degp.degp import degp
   from jetgp.active_learning import Observations, Posterior

   def f(X):
       return np.sin(4 * X[:, 0]) * np.cos(3 * X[:, 1]) + 0.5 * X[:, 0]

   def grad(X):
       return np.c_[4 * np.cos(4 * X[:, 0]) * np.cos(3 * X[:, 1]) + 0.5,
                    -3 * np.sin(4 * X[:, 0]) * np.sin(3 * X[:, 1])]

   X_train = qmc.Sobol(d=2, scramble=True, seed=0).random(6)
   G = grad(X_train)
   y_train = [f(X_train).reshape(-1, 1), G[:, :1], G[:, 1:]]

   model = degp(X_train, y_train, n_order=1, n_bases=2, der_indices=[[[[1, 1]], [[2, 1]]]],
                normalize=True, kernel="SE", kernel_type="anisotropic")
   params = model.optimize_hyperparameters(optimizer='pso', pop_size=100, n_generations=15,
                                           local_opt_every=15, debug=False)
   print("Optimized hyperparameters:", params)

---

Step 2: Observations and bundles
--------------------------------
Each observation is a linear functional of :math:`f` at one point. Points are arrays of shape
``(n_points, d)`` in the model's original units. Lists combine with ``+``.

.. jupyter-execute::

   x = np.array([[0.5, 0.5]])
   bundle = Observations.value(x) + Observations.gradient(x)
   print(bundle)
   print(Observations.hessian(x))
   print(Observations.partial(x, [[1, 1], [2, 1]]))          # d2f/dx1dx2, JetGP's spec form
   print(Observations.directional(x, np.array([[0.6, 0.8]]), order=2))

What one run of an automatic-differentiation tool returns is a bundle too. ``jet`` holds every
mixed directional derivative up to an order along m directions at each point (directions of
shape ``(n, m, d)``); ``main_terms`` holds the pure partials along each input, without cross
terms. Neither includes the value: add ``Observations.value`` at a new point.

.. jupyter-execute::

   V = np.array([[[1.0, 0.0], [0.6, 0.8]]])                   # two directions at x
   print(Observations.jet(x, V, 2))
   print(Observations.main_terms(x, 2))

---

Step 3: Posterior covariances
-----------------------------
``Posterior`` wraps the trained model and its hyperparameters. Covariances are in original
units. A directional derivative is a combination of partial derivatives, so its variance equals
:math:`v^\top \mathrm{Cov}(\nabla f)\, v`.

.. jupyter-execute::

   post = Posterior(model, params)
   print(np.round(post.cov(bundle), 6))

   v = np.array([[0.6, 0.8]])
   print("Var(D_v f):          ", post.var(Observations.directional(x, v))[0])
   print("v^T Cov(grad f) v:   ", (v @ post.cov(Observations.gradient(x)) @ v.T)[0, 0])

---

Step 4: MSE and IMSE maps
-------------------------
IMSE needs reference points to integrate over: here 256 Sobol points of the unit square (for a
data pool, the pool itself is a natural choice). ``imse_reductions`` scores a list of candidate
bundles, each on its own against the current data. No values of the new observations are
needed: for fixed hyperparameters the posterior variance does not depend on them.

.. jupyter-execute::

   X_ref = qmc.Sobol(d=2, scramble=True, seed=1).random(256)
   ref = post.reference(X_ref)
   print("Integrated posterior variance now:", ref.imse())

   g = np.linspace(0, 1, 25)
   G1, G2 = np.meshgrid(g, g)
   C = np.c_[G1.ravel(), G2.ravel()]                      # candidate points

   bundles = {
       "value": lambda c: Observations.value(c),
       "value + gradient": lambda c: Observations.value(c) + Observations.gradient(c),
       "value + gradient + Hessian": lambda c: (Observations.value(c) + Observations.gradient(c)
                                                + Observations.hessian(c)),
   }
   maps = {name: ref.imse_reductions([make(c[None]) for c in C]).reshape(G1.shape)
           for name, make in bundles.items()}
   mse_map = post.mse(Observations.value(C)).reshape(G1.shape)

.. jupyter-execute::

   fig, axes = plt.subplots(2, 2, figsize=(10, 8.6), constrained_layout=True)
   panels = [("MSE: log10 of Var(f) / prior Var(f)", np.log10(mse_map), False)]
   panels += [(f"IMSE reduction: {name}", Z, True) for name, Z in maps.items()]
   for ax, (title, Z, mark) in zip(axes.ravel(), panels):
       cs = ax.contourf(G1, G2, Z, levels=20, cmap="viridis")
       ax.plot(X_train[:, 0], X_train[:, 1], "w^", ms=7, mec="k", label="training points")
       if mark:
           i = np.argmax(Z)
           ax.plot(C[i, 0], C[i, 1], "r*", ms=14, mec="k", label="best candidate")
       ax.set_title(title, fontsize=10)
       ax.set_xlabel("$x_1$")
       ax.set_ylabel("$x_2$")
       ax.set_aspect("equal")
       fig.colorbar(cs, ax=ax, shrink=0.9)
   axes[0, 1].legend(loc="upper left", fontsize=8, framealpha=0.9)
   plt.show()

**What the maps show:** MSE is largest in the corners, far from the data: maximum-variance
sampling tends to pick boundary points. IMSE rewards a candidate for what it tells about the
whole domain, so its best points are interior. Gradients and Hessian entries at a point add to
its reduction, by different amounts in different places, which moves the best candidate.

---

Step 5: Costs stay in your code
-------------------------------
The package does not know what a bundle costs. With your own costs (here, illustrative ones),
the comparison is a line of NumPy:

.. jupyter-execute::

   costs = {"value": 1.0, "value + gradient": 1.5, "value + gradient + Hessian": 3.0}
   for name, Z in maps.items():
       i = np.argmax(Z)
       print(f"{name:28s} best at {C[i]}, reduction {Z.ravel()[i]:.3e}, "
             f"per unit cost {Z.ravel()[i] / costs[name]:.3e}")

Single components can be scored too. At the best point of the full bundle, each Hessian entry
added to the value and gradient:

.. jupyter-execute::

   best = C[np.argmax(maps["value + gradient + Hessian"])][None]
   base = Observations.value(best) + Observations.gradient(best)
   print("value + gradient:", f"{ref.imse_reduction(base):.4e}")
   h = Observations.hessian(best)
   for label, component in zip(h.labels, h.components()):
       print(f"  + {label:10s}", f"{ref.imse_reduction(base + component):.4e}")

The same point as an AD tool would evaluate it at second order: the full jet along the axes
(with the cross term) against the main terms alone:

.. jupyter-execute::

   axes = np.broadcast_to(np.eye(2), (1, 2, 2))
   jet = Observations.value(best) + Observations.jet(best, axes, 2)
   main = Observations.value(best) + Observations.main_terms(best, 2)
   print("value + jet, order 2:       ", f"{ref.imse_reduction(jet):.4e}")
   print("value + main terms, order 2:", f"{ref.imse_reduction(main):.4e}")

Every component the GP trains on enlarges it. ``select_greedy`` picks components one at a time
by the IMSE reduction each adds after the earlier ones, until a share of the whole bundle's
reduction (99% by default) is reached. Here, from a value, gradient and Hessian at the five best
points of the map:

.. jupyter-execute::

   top5 = C[np.argsort(maps["value + gradient + Hessian"].ravel())[::-1][:5]]
   bundle5 = Observations.value(top5) + Observations.gradient(top5) + Observations.hessian(top5)
   sel = ref.select_greedy(bundle5)
   print(sel)
   print("picked:", [sel.observations.labels[i] for i in range(len(sel.indices))])
   print("with 90%:", len(ref.select_greedy(bundle5, fraction=0.9).indices), "of", len(bundle5))

---

Step 6: A weighted IMSE
-----------------------
Weights on the reference points give a weighted integral, for example by an input density.
Here a Gaussian density centred at :math:`(0.2, 0.8)` moves the best value candidate from the
lower right (unweighted, Step 4) to the upper left, where the density is:

.. jupyter-execute::

   w = np.exp(-0.5 * np.sum(((X_ref - [0.2, 0.8]) / 0.15) ** 2, axis=1))
   wref = post.reference(X_ref, weights=w)
   wmap = wref.imse_reductions([Observations.value(c[None]) for c in C]).reshape(G1.shape)

   fig, ax = plt.subplots(figsize=(5, 4.3), constrained_layout=True)
   cs = ax.contourf(G1, G2, wmap, levels=20, cmap="viridis")
   ax.plot(X_train[:, 0], X_train[:, 1], "w^", ms=7, mec="k", label="training points")
   i = np.argmax(wmap)
   ax.plot(C[i, 0], C[i, 1], "r*", ms=14, mec="k", label="best candidate")
   ax.set_title("Weighted IMSE reduction: value", fontsize=10)
   ax.set_xlabel("$x_1$")
   ax.set_ylabel("$x_2$")
   ax.set_aspect("equal")
   ax.legend(loc="lower right", fontsize=8, framealpha=0.9)
   fig.colorbar(cs, ax=ax, shrink=0.9)
   plt.show()

---

Summary
-------
- ``Observations`` builds values, partial derivatives (any order), gradients, Hessians,
  directional derivatives, jets and main terms; ``+`` makes bundles.
- ``Posterior(model, params)`` gives posterior covariances (``cov``, ``var``) and the MSE
  criterion (``mse``).
- ``post.reference(X_ref, weights)`` gives the IMSE criterion: ``imse`` and
  ``imse_reduction`` / ``imse_reductions`` for any bundles; ``select_greedy`` chooses which
  components to train on.
- Supported models so far: DEGP and GDDEGP, and SDEGP with ``submodel_type='degp'`` or
  ``'gddegp'``. Choosing directions, and actions with costs (``Action``,
  ``Reference.best_action``): :doc:`choosing_directions`. Greedy selection and batches follow in
  later releases.
