An Active-Learning Loop: Score, Act, Add
========================================

Overview
--------
``jetgp.active_learning`` provides scores, not a loop. A loop is a few lines of user code
around three calls:

1. **Score** the actions you can take: ``ref.best_action(actions)`` returns the action and point
   with the largest IMSE reduction per unit cost.
2. **Act**: run the simulation for the chosen bundle of observations.
3. **Add** the results: ``post.add(bundle, values)`` returns the posterior of the model rebuilt
   with them. Retrain the hyperparameters when you choose.

``add`` keeps the model's normalization (``normalization=model.normalization``), so the
hyperparameters keep their meaning: the rebuilt model is the same GP with more data, and its
covariances equal ``post.condition(bundle)``'s, the ones the scores were computed from. It
supports DEGP, GDDEGP and SDEGP: function values at new points, and derivatives at training
points or new points (partial derivatives for DEGP; directional derivatives along any direction,
and jets, for GDDEGP). The kernel stays the same through a loop, so with a Matern kernel choose
``smoothness_parameter`` for the highest derivative order the loop may add, not only for the
initial data: scoring or adding an observation of higher order raises a ``ValueError``. Theory:
:doc:`/theory/variance_acquisition`; the earlier examples, :doc:`scoring_mse_imse` and
:doc:`choosing_directions`, introduce observations, IMSE and actions.

---

Step 1: A model and a simulation
--------------------------------
A DEGP on six points, with gradients at three of them. ``simulate`` stands in for the expensive
code: it returns each observation of a bundle (here from the exact function and gradient).

.. jupyter-execute::

   import numpy as np
   import matplotlib.pyplot as plt
   from scipy.stats import qmc
   from jetgp.full_degp.degp import degp
   from jetgp.active_learning import Action, Observations, Posterior

   def f(X):
       return np.sin(4 * X[:, 0]) * np.cos(3 * X[:, 1]) + 0.5 * X[:, 0]

   PARTIALS = {(0, 0): f,
               (1, 0): lambda X: 4 * np.cos(4 * X[:, 0]) * np.cos(3 * X[:, 1]) + 0.5,
               (0, 1): lambda X: -3 * np.sin(4 * X[:, 0]) * np.sin(3 * X[:, 1])}

   def simulate(obs):
       """The value of each observation in a bundle: sum of coefficient x partial derivative."""
       return np.array([sum(c * PARTIALS[a](x[None])[0] for a, c in fn.items() if c != 0)
                        for x, fn in zip(obs.points, obs.functionals)])

   X0 = qmc.Sobol(d=2, scramble=True, seed=0).random(6)
   with_grad = [0, 2, 4]
   y0 = [f(X0).reshape(-1, 1), PARTIALS[(1, 0)](X0[with_grad]).reshape(-1, 1),
         PARTIALS[(0, 1)](X0[with_grad]).reshape(-1, 1)]
   model = degp(X0, y0, n_order=1, n_bases=2, der_indices=[[[[1, 1]], [[2, 1]]]],
                derivative_locations=[with_grad, with_grad], normalize=True,
                kernel="SE", kernel_type="anisotropic")
   train = dict(optimizer='pso', pop_size=100, n_generations=15, local_opt_every=15, debug=False)
   params = model.optimize_hyperparameters(**train)

   post = Posterior(model, params)
   X_ref = qmc.Sobol(d=2, scramble=True, seed=1).random(256)      # where variance matters
   X_test = qmc.Sobol(d=2, scramble=True, seed=2).random(400)     # to measure the error
   box = np.array([[0.0, 1.0], [0.0, 1.0]])

   def rmse(post):
       pred = np.ravel(post.model.predict(X_test, post.params))
       return float(np.sqrt(np.mean((pred - f(X_test)) ** 2)))

   print(f"integrated variance {post.reference(X_ref).imse():.3e}, test RMSE {rmse(post):.3e}")

---

Step 2: One round by hand
-------------------------
Three actions, with costs in units of one simulation run: a new value anywhere in the box (1),
a new value with its gradient from an automatic-differentiation run (1.5), and the gradient at
a training point that has only its value (0.5). ``best_action`` searches the box for the first
two and scores the candidates of the third:

.. jupyter-execute::

   def actions_for(value_only):
       actions = [Action("value", Observations.value, cost=1.0, bounds=box),
                  Action("value + gradient",
                         lambda x: Observations.value(x) + Observations.gradient(x),
                         cost=1.5, bounds=box)]
       if len(value_only):
           actions.append(Action("gradient at a training point", Observations.gradient,
                                 cost=0.5, candidates=np.array(value_only)))
       return actions

   value_only = [x for i, x in enumerate(X0) if i not in with_grad]
   result = post.reference(X_ref).best_action(actions_for(value_only), n_screen=128, n_refine=1)
   for name, row in result.table.items():
       i = int(np.argmax(row["scores"]))
       print(f"{name:30s} best gain {row['gains'][i]:.3e}, cost {row['costs'][i]:.1f}, "
             f"gain / cost {row['scores'][i]:.3e}")
   print(result)

``add`` rebuilds the model with the bundle at its simulated values. The hyperparameters and the
normalization are unchanged, and the integrated variance after adding equals the one
``condition`` predicted when the action was scored:

.. jupyter-execute::

   z = result.best["bundle"]
   post2 = post.add(z, simulate(z))
   print("training points:", post.model.num_points, "->", post2.model.num_points,
         "  derivative locations:", post2.model.derivative_locations)
   print("same hyperparameters:", np.array_equal(post2.params, post.params),
         "  same normalization:", post2.model.normalization["sigma_y"] == model.normalization["sigma_y"])
   print(f"integrated variance: predicted {post.condition(z).reference(X_ref).imse():.6e}, "
         f"after add {post2.reference(X_ref).imse():.6e}")

---

Step 3: The loop
----------------
Repeat until the budget is spent, retraining the hyperparameters every third round. The loop,
the budget and the retraining schedule are user code: change any of them. ``best`` is None when
no candidate has a positive gain (the posterior already knows them all): the loop stops there.

.. jupyter-execute::

   post, value_only = Posterior(model, params), [x for i, x in enumerate(X0) if i not in with_grad]
   history = [dict(cost=0.0, imse=post.reference(X_ref).imse(), rmse=rmse(post))]
   chosen, spent, budget, rnd = [], 0.0, 6.0, 0
   while spent < budget:
       rnd += 1
       best = post.reference(X_ref).best_action(actions_for(value_only), n_screen=128,
                                                n_refine=1).best
       if best is None:                                  # nothing left to gain: stop
           break
       z = best["bundle"]
       post = post.add(z, simulate(z))                                    # act, add
       spent += best["cost"]
       x = best["x"][0]
       if best["action"] == "gradient at a training point":
           value_only = [p for p in value_only if not np.allclose(p, x)]
       elif best["action"] == "value":
           value_only.append(x)
       if rnd % 3 == 0:                                                   # retrain
           post = Posterior(post.model, post.model.optimize_hyperparameters(**train))
       chosen.append((best["action"], x))
       history.append(dict(cost=spent, imse=post.reference(X_ref).imse(), rmse=rmse(post)))
       print(f"round {rnd}: {best['action']:30s} at {np.round(x, 3)}  spent {spent:3.1f}  "
             f"variance {history[-1]['imse']:.2e}  RMSE {history[-1]['rmse']:.2e}"
             + ("  (retrained)" if rnd % 3 == 0 else ""))

Gradients at the value-only starting points are cheap and come early (rounds 1, 2 and 5). New
points are bought as a value first and often its gradient the next round (rounds 3-4 and 6-7),
never as "value + gradient": with these costs, a value and then its gradient cost the same 1.5 as
both at once, and buying them apart lets the next round reconsider. "Value + gradient" wins only
when the gradient adds more than half the value's gain (gain / 1.5 above the value's gain / 1).
The last action may overshoot the budget (6.5 of 6).

---

Step 4: Where the budget went
-----------------------------
The integrated variance falls at every round; the test error falls with it overall, not at every
round (rounds 2 and 5): the variance measures what the model knows, the error how good its
guess is.

.. jupyter-execute::

   g = np.linspace(0, 1, 101)
   G1, G2 = np.meshgrid(g, g)
   F = f(np.c_[G1.ravel(), G2.ravel()]).reshape(G1.shape)
   style = {"value": ("o", "tab:blue"), "value + gradient": ("s", "tab:green"),
            "gradient at a training point": ("^", "tab:orange")}

   fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
   cs = ax1.contourf(G1, G2, F, levels=20, cmap="Greys")
   fig.colorbar(cs, ax=ax1, label="f")
   ax1.scatter(*X0[with_grad].T, c="k", marker="D", s=40, label="start: value + gradient")
   ax1.scatter(*np.array([X0[i] for i in range(6) if i not in with_grad]).T, facecolors="none",
               edgecolors="k", linewidths=1.5, marker="D", s=150, zorder=5,
               label="start: value only")
   rounds_at = {}                                    # a point can be chosen twice
   for k, (name, x) in enumerate(chosen, start=1):
       marker, color = style[name]
       ax1.scatter(*x, marker=marker, c=color, s=60, edgecolors="k",
                   label=name if name not in [c[0] for c in chosen[:k - 1]] else None)
       rounds_at.setdefault(tuple(np.round(x, 9)), []).append(str(k))
   for x, ks in rounds_at.items():
       ax1.annotate(", ".join(ks), x, textcoords="offset points", xytext=(8, 6), fontsize=9,
                    color="tab:red", fontweight="bold")
   ax1.set(xlabel="$x_1$", ylabel="$x_2$", title="chosen observations (round numbers)")
   ax1.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0.0, -0.13), ncol=2)

   cost = [h["cost"] for h in history]
   ax2.semilogy(cost, [h["imse"] for h in history], "o-", label="integrated variance")
   ax2.semilogy(cost, [h["rmse"] for h in history], "s--", label="test RMSE")
   ax2.set(xlabel="budget spent (simulation runs)", title="accuracy against cost")
   ax2.legend()
   ax2.grid(alpha=0.3, which="both")
   plt.tight_layout()
   plt.show()

---

Notes
-----
- **What ``add`` accepts**: function values at new points, and derivatives at training points
  or at new points whose value is in the same bundle (``n_order`` grows as needed). A DEGP takes
  partial derivatives of any order (and directional derivatives along a coordinate axis, which
  are partials); a GDDEGP takes directional derivatives of any order along any direction, and
  jets, several directions per point (each new direction at a point takes the next ray type).
  An observation already in the data is refused.
- **Known noise**: ``Observations.value(x, noise=s**2)`` adds ``s**2`` to the model's noise,
  in scoring and in the rebuilt model (as ``sigma_data``).
- **Units**: the rebuilt model keeps the first model's normalization through the whole loop,
  retraining included. To renormalize to the current data, build a model on it yourself and
  retrain.
- **Retraining**: hyperparameters fitted to few points can be poor; retraining every few rounds,
  as here, or when the integrated variance stops falling, keeps the scores honest. Retraining
  can also drive the noise hyperparameter to its lower bound, and as points accumulate K can
  become nearly singular (JetGP then warns that the Cholesky decomposition failed).

Summary
-------
- A loop is user code: ``best_action`` (score), the simulation (act), ``post.add`` (add), and
  ``model.optimize_hyperparameters`` when you choose (retrain).
- ``post.add(bundle, values)`` returns a new ``Posterior``: ``.model`` is the rebuilt model,
  ``.params`` the same hyperparameters; its covariances equal ``post.condition(bundle)``'s.
- Costs shape the choices: with gain per cost, cheap derivatives at existing points come first,
  and new points are bought in pieces.
