Choosing Directional Derivatives
================================

Overview
--------
A directional derivative :math:`D_{\mathbf{v}} f(\mathbf{x})` can be evaluated along any
direction :math:`\mathbf{v}`, and the direction matters: in the example below, the best
direction at a point is worth more than twice the worst. ``best_direction`` picks it:

- **IMSE** (``Reference.best_direction``): the direction whose derivative most reduces the
  integrated posterior variance of :math:`f`. At first order this is a closed form, the top
  generalized eigenvector of two :math:`d \times d` matrices; higher orders are maximized
  numerically on the unit sphere.
- **MSE** (``Posterior.best_direction``): the direction of largest posterior variance of the
  derivative, the top eigenvector of the posterior gradient covariance in the model's scaled
  inputs (so the choice does not depend on the inputs' units).

``given=`` conditions on observations made first (for example a new value at the same point),
and ``allowed=`` restricts the choice to a finite set of directions (for example the coordinate
axes). Theory: :doc:`/theory/variance_acquisition`; the previous example,
:doc:`scoring_mse_imse`, introduces observations and IMSE.

Steps 1-6 use a DEGP, which trains on partial derivatives: it can *score* any directional
derivative, and ``allowed=np.eye(d)`` gives the choices it can train on. Step 7 does the same
with a GDDEGP, which trains on a directional derivative along any ray, and trains on the chosen
direction.

---

Step 1: A model with gradients at half the points
-------------------------------------------------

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

   X_train = qmc.Sobol(d=2, scramble=True, seed=0).random(8)
   with_grad, value_only = [0, 2, 4, 6], [1, 3, 5, 7]
   G = grad(X_train)
   y_train = [f(X_train).reshape(-1, 1), G[with_grad, :1], G[with_grad, 1:]]

   model = degp(X_train, y_train, n_order=1, n_bases=2, der_indices=[[[[1, 1]], [[2, 1]]]],
                derivative_locations=[with_grad, with_grad], normalize=True,
                kernel="SE", kernel_type="anisotropic")
   params = model.optimize_hyperparameters(optimizer='pso', pop_size=100, n_generations=15,
                                           local_opt_every=15, debug=False)

   post = Posterior(model, params)
   ref = post.reference(qmc.Sobol(d=2, scramble=True, seed=1).random(256))

---

Step 2: The best direction at one point
---------------------------------------
At a point that has only a value, ``best_direction`` returns the unit direction and its IMSE
reduction (the *gain*). The gain is exactly the ``imse_reduction`` of that directional
derivative. The MSE direction, and the best coordinate axis, give less:

.. jupyter-execute::

   x = X_train[[3]]                                       # a value-only point
   v, gain = ref.best_direction(x)
   print("IMSE direction:", np.round(v, 3), " gain:", f"{gain:.4e}")
   print("same, via imse_reduction:", f"{ref.imse_reduction(Observations.directional(x, v[None])):.4e}")

   v_mse, _ = post.best_direction(x)
   print("MSE direction: ", np.round(v_mse, 3), " IMSE gain:",
         f"{ref.imse_reduction(Observations.directional(x, v_mse[None])):.4e}")

   v_axis, gain_axis = ref.best_direction(x, allowed=np.eye(2))
   print("best coordinate axis:", v_axis, " gain:", f"{gain_axis:.4e}")

   theta = np.linspace(0, np.pi, 181)
   U = np.c_[np.cos(theta), np.sin(theta)]
   scan = ref.imse_reductions([Observations.directional(x, u[None]) for u in U])
   print("over 181 directions: best", f"{scan.max():.4e}", " worst", f"{scan.min():.4e}")

---

Step 3: Directions at every value-only point, and a new value with its best direction
--------------------------------------------------------------------------------------
``best_directions`` scores many points at once. ``given`` takes a function of the point; here
it adds a value at the same point, so the gain is what the directional derivative adds on top
of that new value.

.. jupyter-execute::

   Xv = X_train[value_only]
   V_imse, gain_imse = ref.best_directions(Xv)
   V_mse, _ = post.best_directions(Xv)

   g = np.linspace(0, 1, 25)
   G1, G2 = np.meshgrid(g, g)
   C = np.c_[G1.ravel(), G2.ravel()]
   value_gain = ref.imse_reductions([Observations.value(c[None]) for c in C])
   V_new, extra_gain = ref.best_directions(C, given=lambda x: Observations.value(x))
   total = value_gain + extra_gain                         # value + its best derivative

.. jupyter-execute::

   fig, axs = plt.subplots(1, 2, figsize=(11, 5.6), constrained_layout=True)
   ax = axs[0]
   ax.plot(X_train[with_grad, 0], X_train[with_grad, 1], "w^", ms=8, mec="k",
           label="value + gradient")
   ax.plot(Xv[:, 0], Xv[:, 1], "wo", ms=8, mec="k", label="value only")
   s = 0.12
   for p, v1, v2 in zip(Xv, V_imse, V_mse):
       ax.plot([p[0] - s * v1[0], p[0] + s * v1[0]], [p[1] - s * v1[1], p[1] + s * v1[1]],
               "r-", lw=2.5)
       ax.plot([p[0] - s * v2[0], p[0] + s * v2[0]], [p[1] - s * v2[1], p[1] + s * v2[1]],
               "b--", lw=1.8)
   ax.plot([], [], "r-", lw=2.5, label="best IMSE direction")
   ax.plot([], [], "b--", lw=1.8, label="best MSE direction")
   ax.set_xlim(-0.1, 1.1)
   ax.set_ylim(-0.1, 1.1)
   ax.set_aspect("equal")
   ax.set_title("A directional derivative at each value-only point", fontsize=10)
   ax.set_xlabel("$x_1$")
   ax.set_ylabel("$x_2$")
   ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8)

   ax = axs[1]
   cs = ax.contourf(G1, G2, total.reshape(G1.shape), levels=20, cmap="viridis")
   every_other = ((np.arange(25)[:, None] % 2 == 0) & (np.arange(25)[None, :] % 2 == 0)).ravel()
   for c, v in zip(C[every_other], V_new[every_other]):
       ax.plot([c[0] - 0.03 * v[0], c[0] + 0.03 * v[0]], [c[1] - 0.03 * v[1], c[1] + 0.03 * v[1]],
               "w-", lw=1.2)
   ax.plot(X_train[:, 0], X_train[:, 1], "k^", ms=6, label="training points")
   i = np.argmax(total)
   ax.plot(C[i, 0], C[i, 1], "r*", ms=14, mec="k", label="best candidate")
   ax.set_xlim(0, 1)
   ax.set_ylim(0, 1)
   ax.set_aspect("equal")
   ax.set_title("New value + its best directional derivative: IMSE reduction", fontsize=10)
   ax.set_xlabel("$x_1$")
   ax.set_ylabel("$x_2$")
   ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8)
   fig.colorbar(cs, ax=ax, shrink=0.9)
   plt.show()

**Left:** at the value-only points, the IMSE direction (red) and the MSE direction (blue)
differ, by up to 77 degrees here. The MSE direction is where the derivative is most
uncertain; the IMSE direction is where knowing it tells most about :math:`f` over the domain.
**Right:** the IMSE reduction of a new value together with its best directional derivative,
with that direction drawn at every other grid point.

---

Step 4: Higher order
--------------------
A second-order directional derivative :math:`D_{\mathbf{v}}^2 f` is a quadratic form in
:math:`\mathbf{v}`, so there is no eigenvector answer; ``best_direction`` maximizes numerically
on the unit sphere, from the coordinate axes and random starts.

.. jupyter-execute::

   v2, gain2 = ref.best_direction(x, order=2)
   print("best second-order direction:", np.round(v2, 3), " gain:", f"{gain2:.4e}")
   print("check:", f"{ref.imse_reduction(Observations.directional(x, v2[None], order=2)):.4e}")

---

Step 5: Actions and costs
-------------------------
The package gives scores; the choice is yours. An ``Action`` is a kind of observation with its
cost and the points where it can be made. ``best_action`` scores every action at each of its
candidates by the IMSE reduction of its bundle (the gain), divides by the cost (or applies your
``objective``) and returns the best with the full table. Three actions with illustrative costs:
a new value on the grid, a directional derivative at any training point (another direction at a
point that has some is fine), and a new value with its best derivative:

.. jupyter-execute::

   from jetgp.active_learning import Action

   actions = [
       Action("new value", Observations.value, cost=1.0),
       Action("derivative at a training point", Action.best_directional(order=1),
              cost=0.4, candidates=X_train),
       Action("new value + its best derivative",
              Action.best_directional(order=1, base=Observations.value), cost=1.4),
   ]
   result = ref.best_action(actions, C)
   print(result)
   for name, row in result.table.items():
       i = np.argmax(row["scores"])
       print(f"{name:32s} gain {row['gains'][i]:.3e}   cost {row['costs'][i]:.1f}   "
             f"gain per cost {row['scores'][i]:.3e}")
   print("ignoring cost:", ref.best_action(actions, C, objective=lambda g, c: g).best["action"])

With these costs the cheap derivative at a training point wins per unit cost; ignoring cost, a
new value with its best derivative removes the most. ``result.table`` holds every score, so a loop
in your code can apply any rule, and repeats this after each new observation.

An action can also be made anywhere in a box: ``bounds`` (lower and upper per input) instead of
candidates. ``best_action`` then screens a scrambled Sobol set in the box and refines the best
points with L-BFGS-B, keeping the best of both:

.. jupyter-execute::

   in_box = [Action("new value", Observations.value, cost=1.0),
             Action("new value + its best derivative",
                    Action.best_directional(order=1, base=Observations.value), cost=1.4)]
   boxed = ref.best_action(in_box, bounds=[[0, 1], [0, 1]], n_screen=128, n_refine=2)
   for name, row in boxed.table.items():
       i = np.argmax(row["gains"])
       print(f"{name:32s} box: gain {row['gains'][i]:.4e} at {np.round(row['candidates'][i], 3)}"
             f"   25 x 25 grid: {result.table[name]['gains'].max():.4e}")

Both refined optima beat the best grid point. The derivative action's gain has several
near-equal peaks, and kinks where the best direction switches, so a refined optimum is the best
local peak found rather than a guaranteed global one (which of the near-equal peaks it reaches can
even depend on round-off): ``n_screen`` and ``n_refine`` trade time for coverage.

---

Step 6: Batches, and several directions at one point
----------------------------------------------------
``post.condition(obs)`` is the posterior as if ``obs`` were observed too: a rank-k update of every
covariance, with no values needed (the hyperparameters stay fixed). Picking, conditioning and
picking again builds a batch, and the gains fall as it fills. At one point, the best direction
after the first is the best direction of the conditioned posterior; without noise, past :math:`d`
directions at a point nothing is left to gain.

.. jupyter-execute::

   p, batch = post, []
   for _ in range(3):                                      # a greedy batch of three
       best = p.reference(ref.X_ref).best_action(actions[:2], C).best
       batch.append((best["action"], np.round(best["x"][0], 3), best["gain"]))
       p = p.condition(best["bundle"])
   for name, point, gain_b in batch:
       print(f"{name:32s} at {point}   gain {gain_b:.3e}")

   v1, g1 = ref.best_direction(x)                          # two directions at x
   after = post.condition(Observations.directional(x, v1[None])).reference(ref.X_ref)
   v2, g2 = after.best_direction(x)
   print("at x: first", np.round(v1, 3), f"gain {g1:.3e};  then", np.round(v2, 3),
         f"gain {g2:.3e};  |cos| {abs(v1 @ v2):.3f}")

---

Step 7: Training on the chosen direction (GDDEGP)
-------------------------------------------------
A GDDEGP observes a directional derivative along a ray given at each point, so the chosen
direction can be added to its training data. Built from the same data (the gradients as two
coordinate-axis rays), it is the same model as the DEGP above and picks the same direction with
the same gain. Rebuilt with :math:`D_{\mathbf{v}} f(\mathbf{x})` along that direction and the same
hyperparameters, its integrated variance drops by exactly that gain.

.. jupyter-execute::

   from jetgp.full_gddegp.gddegp import gddegp

   def gddegp_model(extra=None):
       """The data as a GDDEGP: the gradients as two coordinate-axis rays. extra = (i, v)
       adds the directional derivative along v at training point i (ray type 1 there)."""
       locs = [list(with_grad), list(with_grad)]
       rays = [np.tile([[1.0], [0.0]], (1, len(with_grad))),
               np.tile([[0.0], [1.0]], (1, len(with_grad)))]
       ys = [f(X_train).reshape(-1, 1), G[with_grad, :1], G[with_grad, 1:]]
       if extra is not None:
           i, u = extra
           locs[0] = locs[0] + [i]
           rays[0] = np.hstack([rays[0], u[:, None]])
           ys[1] = np.vstack([ys[1], grad(X_train[[i]]) @ u[:, None]])
       return gddegp(X_train, ys, 1, rays, [[[[1, 1]], [[2, 1]]]], derivative_locations=locs,
                     normalize=True, kernel="SE", kernel_type="anisotropic")

   v_d, gain_d = ref.best_direction(x)                    # the DEGP's choice (Step 2)
   ref_g = Posterior(gddegp_model(), params).reference(ref.X_ref)
   v_g, gain_g = ref_g.best_direction(x)
   print("DEGP:  ", np.round(v_d, 3), " gain", f"{gain_d:.4e}")
   print("GDDEGP:", np.round(v_g, 3), " gain", f"{gain_g:.4e}")

   trained = Posterior(gddegp_model((3, v_g)), params).reference(ref.X_ref)
   print("trained on D_v f(x): integrated variance", f"{ref_g.imse():.4e}", "->",
         f"{trained.imse():.4e}", " drop", f"{ref_g.imse() - trained.imse():.4e}")

---

Summary
-------
- ``ref.best_direction(x, order=1, given=None, allowed=None, noise=None)`` returns the unit
  direction with the largest IMSE reduction and that reduction; ``ref.best_directions(X, ...)``
  does many points, with ``given`` a function of the point.
- ``post.best_direction`` / ``post.best_directions`` do the same for the MSE criterion.
- First order: closed form. Higher orders: numerical on the unit sphere. ``allowed``: the best
  of a finite set.
- ``post.condition(obs)``: the posterior as if ``obs`` were observed (batches, lookahead,
  several directions at one point).
- A DEGP trains on the coordinate axes; a GDDEGP trains on the chosen direction itself.
- ``Action`` and ``ref.best_action(actions, candidates, objective)``: actions with costs, scored
  over their candidates; the best and the full table.
