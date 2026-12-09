Do the Choices Follow the Costs?
================================

Overview
--------
A sanity check of IMSE reduction per unit cost: when derivatives are cheap, a loop should buy
derivatives; when function values are cheap, it should buy values. On the 2D Branin function we
run the same loop in two cost regimes and compare it with a policy restricted to the other
observation type, under the same budget:

- **gradients cheap** (a value costs 10, a gradient 1): the cost-aware loop against one that buys
  only values;
- **values cheap** (a value costs 1, a gradient 10): the cost-aware loop against one that buys
  only gradients.

Every run starts from the same five function values (not counted against the budget of 20),
retrains the hyperparameters every third round, and is repeated over five starting designs. This
checks that the costs steer the choices; it does not show that the choices are optimal. The loop
itself (score, act, add) is introduced in :doc:`active_learning_loop`.

---

Step 1: The function and a simulation
-------------------------------------
Branin on :math:`x_1 \in [-5, 10]`, :math:`x_2 \in [0, 15]`, with its gradient. ``simulate``
returns each observation of a bundle from the exact partial derivatives.

.. jupyter-execute::

   import numpy as np
   import matplotlib.pyplot as plt
   from scipy.stats import qmc
   from jetgp.full_degp.degp import degp
   from jetgp.active_learning import Action, Observations, Posterior

   B, C, T = 5.1 / (4 * np.pi ** 2), 5 / np.pi, 1 / (8 * np.pi)
   LO, HI = np.array([-5.0, 0.0]), np.array([10.0, 15.0])
   box = np.column_stack([LO, HI])

   def inner(X):
       return X[:, 1] - B * X[:, 0] ** 2 + C * X[:, 0] - 6

   PARTIALS = {(0, 0): lambda X: inner(X) ** 2 + 10 * (1 - T) * np.cos(X[:, 0]) + 10,
               (1, 0): lambda X: 2 * inner(X) * (C - 2 * B * X[:, 0]) - 10 * (1 - T) * np.sin(X[:, 0]),
               (0, 1): lambda X: 2 * inner(X)}
   branin = PARTIALS[(0, 0)]

   def simulate(obs):
       """The value of each observation in a bundle: sum of coefficient x partial derivative."""
       return np.array([sum(c * PARTIALS[a](x[None])[0] for a, c in fn.items() if c != 0)
                        for x, fn in zip(obs.points, obs.functionals)])

---

Step 2: One loop, any policy
----------------------------
Two actions: a new value anywhere in the box, and the gradient at a training point that has
only its value. A policy is the set of actions it may take; the cost-aware loop may take both
and picks the larger IMSE reduction per unit cost. An action is offered only while the budget
left can pay for it.

.. jupyter-execute::

   train = dict(optimizer='pso', pop_size=100, n_generations=15, local_opt_every=15, debug=False)
   X_ref = LO + (HI - LO) * qmc.Sobol(d=2, scramble=True, seed=101).random(256)
   X_test = LO + (HI - LO) * qmc.Sobol(d=2, scramble=True, seed=102).random(400)

   def run(seed, c_value, c_grad, allowed, budget=20.0, retrain_every=3):
       """One loop from five Sobol values; returns the choices ('v' / 'g'), cost and test RMSE."""
       X0 = LO + (HI - LO) * qmc.Sobol(d=2, scramble=True, seed=seed).random(5)
       model = degp(X0, [branin(X0)[:, None], np.zeros((0, 1)), np.zeros((0, 1))], n_order=1,
                    n_bases=2, der_indices=[[[[1, 1]], [[2, 1]]]], derivative_locations=[[], []],
                    normalize=True, kernel="SE", kernel_type="anisotropic")
       post = Posterior(model, model.optimize_hyperparameters(**train))
       value_only, spent, choices = list(X0), 0.0, ""
       while True:
           actions = []
           if "value" in allowed and c_value <= budget - spent:
               actions.append(Action("value", Observations.value, cost=c_value, bounds=box))
           if "gradient" in allowed and value_only and c_grad <= budget - spent:
               actions.append(Action("gradient", Observations.gradient, cost=c_grad,
                                     candidates=np.array(value_only)))
           if not actions:
               break
           best = post.reference(X_ref).best_action(actions, n_screen=128, n_refine=1).best
           if best is None:                             # nothing left to gain: stop
               break
           z = best["bundle"]
           post = post.add(z, simulate(z))                                  # act, add
           spent += best["cost"]
           x = best["x"][0]
           if best["action"] == "gradient":
               value_only = [p for p in value_only if not np.allclose(p, x)]
           else:
               value_only.append(x)
           choices += best["action"][0]
           if len(choices) % retrain_every == 0:                            # retrain
               post = Posterior(post.model, post.model.optimize_hyperparameters(**train))
       if len(choices) % retrain_every:
           post = Posterior(post.model, post.model.optimize_hyperparameters(**train))
       pred = np.ravel(post.model.predict(X_test, post.params))
       return dict(choices=choices, spent=spent,
                   rmse=float(np.sqrt(np.mean((pred - branin(X_test)) ** 2))))

---

Step 3: Two regimes, five starting designs
------------------------------------------
Twenty loops (two regimes, two policies, five seeds; about a minute in all):

.. jupyter-execute::

   regimes = {"gradients cheap": (10.0, 1.0, "values only", {"value"}),
              "values cheap": (1.0, 10.0, "gradients only", {"gradient"})}
   seeds = range(5)
   results = {}
   for regime, (c_value, c_grad, baseline, allowed) in regimes.items():
       for policy, acts in (("cost-aware", {"value", "gradient"}), (baseline, allowed)):
           results[regime, policy] = [run(s, c_value, c_grad, acts) for s in seeds]

   for regime, (c_value, c_grad, baseline, _) in regimes.items():
       print(f"{regime} (value {c_value:g}, gradient {c_grad:g}, budget 20)")
       for policy in ("cost-aware", baseline):
           rows = results[regime, policy]
           rmse = [r["rmse"] for r in rows]
           choices = ", ".join(sorted({r["choices"] for r in rows}))
           spent = ", ".join(f"{s:g}" for s in sorted({r["spent"] for r in rows}))
           print(f"  {policy:15s} choices {choices:22s} spent {spent:6s} RMSE median "
                 f"{np.median(rmse):6.2f} (range {min(rmse):.2f}-{max(rmse):.2f})")
       wins = sum(a["rmse"] < b["rmse"] for a, b in zip(results[regime, "cost-aware"],
                                                         results[regime, baseline]))
       print(f"  cost-aware has the lower RMSE on {wins} of {len(seeds)} starting designs\n")

.. jupyter-execute::

   fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
   for ax, (regime, (_, _, baseline, _)) in zip(axes, regimes.items()):
       for a, b in zip(results[regime, baseline], results[regime, "cost-aware"]):
           worse = b["rmse"] > a["rmse"]
           ax.plot([0, 1], [a["rmse"], b["rmse"]], "--" if worse else "-",
                   color="tab:red" if worse else "tab:blue", marker="o", markersize=7,
                   linewidth=1.5, alpha=0.9)
       ax.set_xticks([0, 1], [baseline, "cost-aware"])
       ax.set_xlim(-0.4, 1.4)
       ax.set_yscale("log")
       ax.set_title(regime)
       ax.grid(alpha=0.3, which="both", axis="y")
   axes[0].set_ylabel("test RMSE (budget 20)")
   axes[0].plot([], [], "-", color="tab:blue", marker="o", label="cost-aware lower")
   axes[0].plot([], [], "--", color="tab:red", marker="o", label="cost-aware higher")
   axes[0].legend(loc="lower left", fontsize=9)
   fig.suptitle("Each line is one starting design", fontsize=10)
   plt.tight_layout()
   plt.show()

---

Step 4: Reading the results
---------------------------
- **The choices follow the costs.** With cheap gradients the loop buys mostly gradients: first at
  the starting points, then a new value and its gradient. With cheap values it buys only values.
  Both are what the costs ask for, on every starting design.
- **Better than the restricted policy, but not always.** With cheap values the gap is large: a
  gradients-only policy can afford two observations. With cheap gradients the cost-aware loop has
  the lower error on most starting designs, not all (the count above). Five points in a
  15 x 15 domain leave the hyperparameters poorly determined; IMSE measures the posterior variance
  under those hyperparameters, not the error, and two new values spread over the domain sometimes
  help more than gradients at the five points already there.
- **Budget can be left over.** With cheap gradients the loop can stop below the budget (the
  ``spent`` column): gradients are offered only at points that have a value and no gradient, and
  once each has one, what is left may not pay for a new value. A wider action set (gradients at
  new points, single partial derivatives) would spend it.
- **Known observations score nothing.** Retraining here often drives the noise hyperparameter
  to its lower bound. A value at a training point is then known exactly and its reduction is
  zero (:doc:`/theory/variance_acquisition`), so the loop never buys one twice.

Summary
-------
- With gain per cost, the costs decide which observation type a loop buys: here derivatives when
  they cost a tenth of a value, values when they cost ten times as much.
- Against a policy restricted to the other type, the cost-aware loop wins clearly when values are
  cheap and on most starting designs when gradients are cheap; with few points, variance is not
  error, and a check over several starting designs shows it where one design could mislead.
