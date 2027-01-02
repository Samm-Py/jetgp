:orphan:

Where Should I Run Next?
========================

You have a few runs, and money for a few more. A trained ``GP`` knows where it is unsure, so it can tell you how much each
possible run would teach it, before you pay for it.

Step 1: The best place
----------------------
Here is a function of two inputs with eight runs, values only. ``derivative`` gives any derivative of it: ``i``
times along the first input and ``j`` times along the second. It stands in for your simulation.

.. jupyter-execute::

   import numpy as np
   from scipy.stats.qmc import LatinHypercube, Sobol
   from jetgp.core import GP, Data
   from jetgp.active_learning import Action, Observations, Posterior

   def derivative(X, i, j):
       wave = 4**i * np.sin(4 * X[:, 0] + i * np.pi / 2) * 3**j * np.cos(3 * X[:, 1] + j * np.pi / 2)
       return wave + {(0, 0): 0.5 * X[:, 0], (1, 0): 0.5}.get((i, j), 0)

   def f(X):
       return derivative(X, 0, 0)

   X = LatinHypercube(2, seed=1).random(8)
   model = GP(X, [Data(f(X), noise=0)]).fit()

To compare places, we need one number for each. We take the uncertainty of the predictions, the variance, averaged over the whole
domain. The score of a run is the share of it that the run would remove:

.. jupyter-execute::

   everywhere = Sobol(2, seed=2).random(256)           # points spread over the domain
   now = Posterior(model).reference(everywhere)

   side = np.linspace(0, 1, 41)
   places = np.array([[a, b] for b in side for a in side])
   score = now.imse_reductions([Observations.value(x[None]) for x in places]) / now.imse()

   best = places[np.argmax(score)]
   print(f"best place {best.round(2)}: a value there removes {score.max():.0%} of the uncertainty")

.. jupyter-execute::
   :hide-code:

   import matplotlib.pyplot as plt

   ink, blue = "#191919", "#257de0"
   fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.3), constrained_layout=True)
   sd = model.predict(places, variance=True).sd
   for ax, (title, z) in zip(axes, (("How unsure the model is", sd / sd.max()), ("What a value there would teach it", score / score.max()))):
       ax.contourf(side, side, z.reshape(41, 41), levels=np.linspace(0, 1, 11), cmap="Blues")
       ax.plot(*X.T, "o", color=ink, ms=6, mec="white")
       ax.set_title(title, loc="left", color=ink)
       ax.set(xlabel="$x_1$", ylabel="$x_2$", aspect="equal", xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
       ax.spines[["top", "right"]].set_visible(False)
   axes[0].plot(*places[np.argmax(sd)], "X", color=ink, ms=11, mec="white", clip_on=False, zorder=5)
   axes[1].plot(*best, "*", color="#f0a30a", ms=18, mec=ink, clip_on=False, zorder=5)
   plt.show()

Darker means more. The model is most unsure in a corner (the cross), but the best run (the star) lies further inside. A corner has
neighbours on two sides only, so a run there says little about the rest. That is typical: in 24 such sets of eight runs, the model
was most unsure in a corner 23 times, and the best run was never in one.

**You need no result for this.** For a trained model, the uncertainty depends on where you run, not on what comes out.

Step 2: What should a run return?
---------------------------------
Some codes give you more than a value: the gradient, second derivatives, or only the *main terms*, the pure derivatives along each
input, such as :math:`\partial^2 f/\partial x_1^2` and :math:`\partial^3 f/\partial x_1^3`. List the sets your code can return in
``derivative_sets``: a name, and which derivatives it stands for at a place ``x``. **Keep only the lines your code can do.**

Here a plain run costs 1, and every derivative adds 0.05. That is a careful price: a solver that reuses its factorized matrix can
compute a derivative for a few percent of a run, or less.

.. jupyter-execute::

   value, slopes, main, hessian = (Observations.value, Observations.gradient,
                                   Observations.main_terms, Observations.hessian)

   def third(x):
       """The main terms of order 3 alone; main(x, 3) has those of orders 1 and 2 as well."""
       terms = main(x, 3)
       return terms[terms.orders == 3]

   derivative_sets = {
       "gradient":                                 slopes,
       "gradient, main terms of order 2":          lambda x: main(x, 2),
       "gradient, main terms of orders 2 and 3":   lambda x: main(x, 3),
       "gradient, Hessian":                        lambda x: slopes(x) + hessian(x),
       "gradient, Hessian, main terms of order 3": lambda x: slopes(x) + hessian(x) + third(x)}

   def new_runs(price):
       """A new run anywhere, with a value alone or with one of the sets."""
       anywhere = [[0, 1], [0, 1]]
       menu = [Action("new run: value", value, cost=1, bounds=anywhere)]
       for name, what in derivative_sets.items():
           menu.append(Action(f"new run: value, {name}", lambda x, what=what: value(x) + what(x),
                              cost=lambda x, what=what: 1 + price * len(what(x)), bounds=anywhere))
       return menu

   def choose(ref, menu):
       """The entry, at its best place, that halves the uncertainty most often for its cost."""
       left = lambda gains: np.maximum(1 - gains / ref.imse(), 1e-12)
       return ref.best_action(menu, objective=lambda gains, costs: -np.log2(left(gains)) / costs)

   def show(result):
       print(f"{'':56s}  left  cost  speed")
       for name, row in result.table.items():
           k = np.argmax(row["scores"])
           left, cost = 1 - row["gains"][k] / now.imse(), row["costs"][k]
           print(f"{name:56s}  {left:4.0%}  {cost:.2f}  {row['scores'][k]:5.1f}")
       print("best:", result.best["action"])

   show(choose(now, new_runs(price=0.05)))

With two inputs, the sets contain:

.. list-table::
   :header-rows: 1
   :widths: 40 45 15

   * - Set
     - Derivatives
     - A new run costs
   * - gradient
     - :math:`f_1, f_2`
     - 1.10
   * - gradient, main terms of order 2
     - :math:`f_1, f_2, f_{11}, f_{22}`
     - 1.20
   * - gradient, main terms of orders 2 and 3
     - :math:`f_1, f_2, f_{11}, f_{22}, f_{111}, f_{222}`
     - 1.30
   * - gradient, Hessian
     - :math:`f_1, f_2, f_{11}, f_{12}, f_{22}`
     - 1.25
   * - gradient, Hessian, main terms of order 3
     - :math:`f_1, f_2, f_{11}, f_{12}, f_{22}, f_{111}, f_{222}`
     - 1.35

Here :math:`f_1` is short for :math:`\partial f/\partial x_1`, and :math:`f_{12}` for
:math:`\partial^2 f/\partial x_1 \partial x_2`.

In the output, *left* is how much of the uncertainty is left after such a run, at its best place. How do you compare entries with
different costs? Uncertainty shrinks by factors: two runs that leave half each leave a quarter, not nothing. So we count how many
times an entry halves it, for the price of one run. That is its *speed*, and the highest speed wins.

Step 3: Go back to an old run?
------------------------------
Often the derivatives of an old run are cheap: a solver that kept its factorized matrix doesn't have to start again. So the menu
gets a second half: at every old run, it offers the sets that run hasn't given in full. The model gets only the numbers it doesn't
have yet, but you pay for everything your code computes:

.. jupyter-execute::

   has = {tuple(x): {"f"} for x in X}                  # what every run returned so far

   def missing(what, x):
       """What the run at x doesn't have yet."""
       asked = what(x)
       return asked[[label not in has[tuple(x[0])] for label in asked.labels]]

   def to_compute(what, x):
       """How many numbers your code computes: every order that isn't complete, in full."""
       asked = what(x)
       return np.isin(asked.orders, missing(what, x).orders).sum()

   def old_runs(price):
       menu = []
       for name, what in derivative_sets.items():
           runs = [x for x in has if len(missing(what, np.array([x])))]
           if runs:
               menu.append(Action(f"old run: {name}", lambda x, what=what: missing(what, x),
                                  cost=lambda x, what=what: price * to_compute(what, x),
                                  candidates=runs))
       return menu

   show(choose(now, new_runs(price=0.05) + old_runs(price=0.05)))

Going back is by far the fastest way down here: the gradient of an old run is about five times as fast as the best new run. It
doesn't stay that way. Every further derivative at an old run teaches the model less, so at some point a new run wins. And a run
that has given everything on your list drops off the menu.

**What does your code compute again?** Here, a run that has its gradient pays for the Hessian alone, but for all of it, even if some
of its numbers are there already. Change the cost if your code works differently:

- It computes the lower orders again as well: charge for the whole set, ``price * len(what(x))``.
- It can compute single derivatives: charge for the missing ones only, ``price * len(missing(what, x))``.
- It has to start again from the beginning: add the price of a run, ``1 + price * ...``. For about the same price, a new run gives
  you a value as well, so in our tests the loop then never went back.

Step 4: The loop
----------------
Choose, run, add, and choose again. ``simulate`` is the only part you have to replace: it runs your code at one place and returns
the numbers that were asked for, in the same order.

.. jupyter-execute::

   def simulate(asked):
       return [derivative(x[None], *along)[0] for x, [along] in zip(asked.points, asked.functionals)]

   X_new = np.random.default_rng(0).random((1000, 2))

   def error(model):
       return np.sqrt(np.mean((model.predict(X_new).mean - f(X_new))**2)) / f(X_new).std()

   budget, spent, known = 1, 0, Posterior(model)
   path = [("the first 8 values", None, spent, error(model))]
   while True:
       best = choose(known.reference(everywhere), new_runs(0.05) + old_runs(0.05)).best
       if best is None or spent + best["cost"] > budget:
           break                                            # nothing left to learn, or too dear
       asked = best["bundle"]
       known = known.add(asked, simulate(asked))
       known = Posterior(known.model.fit())                 # train again with the new numbers
       has.setdefault(tuple(best["x"][0]), set()).update(asked.labels)
       spent += best["cost"]
       bought = ", ".join("f" + "1" * i + "2" * j for [(i, j)] in asked.functionals)
       path.append((best["action"][:9] + bought, best["x"][0], spent, error(known.model)))

   for step, (what, place, cost, err) in enumerate(path):
       where = "" if place is None else f"({place[0]:.2f}, {place[1]:.2f})"
       print(f"{step}  spent {cost:.2f}  error {err:6.2%}  {where:12s}  {what}")

.. jupyter-execute::
   :hide-code:

   there = np.vstack([X, places[np.argmax(score)]])        # instead: one more value, at its best place
   instead = error(GP(there, [Data(f(there), noise=0)]).fit())
   cost, err = np.array([(c, 100 * e) for _, _, c, e in path]).T

   fig, (where, how) = plt.subplots(1, 2, figsize=(9.5, 4.3), width_ratios=(1, 1.25), constrained_layout=True)
   for x in X:
       steps = [str(k) for k, (_, place, _, _) in enumerate(path) if k and np.allclose(place, x)]
       where.plot(*x, "o", color=blue if steps else "white", mec=blue if steps else "#666666", ms=11, clip_on=False, zorder=3)
       where.annotate(", ".join(steps), x, (0, 9), textcoords="offset points", ha="center", color=ink)
   where.set_title("Where each step went", loc="left", color=ink)
   where.set(xlabel="$x_1$", ylabel="$x_2$", aspect="equal", xlim=(0, 1), ylim=(0, 1), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
   how.plot(cost, err, "-o", color=blue, lw=2, ms=8, mec="white", clip_on=False, zorder=3)
   how.plot(1, 100 * instead, "D", color=ink, ms=8, mec="white", clip_on=False, zorder=3)
   how.annotate("one more value", (1, 100 * instead), (-10, 0), textcoords="offset points", ha="right", va="center", color=ink)
   how.annotate("the loop", (cost[4], err[4]), (10, 4), textcoords="offset points", color=ink)
   how.set_title("Error (%) against money spent", loc="left", color=ink)
   how.set(xlabel="spent, in runs", yscale="log", xlim=(0, 1.03), ylim=(0.4, 60), xticks=[0, 0.25, 0.5, 0.75, 1], yticks=[1, 10, 50])
   how.set_yticklabels(["1", "10", "50"]); how.minorticks_off(); how.grid(axis="y", color="#ececec"); how.set_axisbelow(True)
   for ax in (where, how):
       ax.spines[["top", "right"]].set_visible(False)
   plt.show()

The blue circles are the old runs the loop went back to, with the numbers of its steps. It visited one of them three times: first
for the gradient, then for the main terms of order 2, then for those of order 3. For less than the price of one more run, the error
falls from 43% to below 1%. Spending that run on one more value only gets it to 36%.

The error doesn't fall at every step: the score measures how unsure the model is, not how wrong.

Step 5: What to expect
----------------------
All our tests used smooth functions of two to four inputs and exact numbers.

- **Going back helped most.** We repeated step 4 with 24 sets of eight first runs. For the price of one run, the loop took the
  error from typically 42% to 0.9%, every time at old runs only. One more value at its best place took it to 26%. With a second
  function, of three inputs, going back made the error 4 times smaller than new runs alone, and 1.7 times smaller when a derivative
  costs a quarter of a run.
- **Cheap derivatives help a lot.** With new runs only, and a price of 5% of a run, choosing from the menu cut the error by 47 to
  86%, compared with always taking the gradient. At a quarter of a run, it was on average no better.
- **The place helps too.** With a value and a gradient from every run, the error was 14 to 42% lower than with the same budget
  spread out evenly.

**If your first runs miss a region,** the loop finds it. In 20 tests we put all first runs into one half of the domain. After a few
steps at the old runs, the loop went on by itself, and every new run went to the other half.

**Keep training.** The scores are only as good as the model behind them. Loops that never trained again ended with 7 to 160 times the
error. While training takes seconds, do it after every run, as above. When it gets slow, let the model tell you: compare each new
value with what ``predict`` said before you add it. If it is more than two standard deviations away, the model was too sure of
itself, so train at once. Otherwise every fifth time is enough. In our tests that was about as accurate as training every time, with
a third of the work.
