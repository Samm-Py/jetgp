:orphan:

One Slope per Run: the Cycling Chain
====================================

Suppose each slope costs you extra, and you can afford only one per run. Which one should you take where? This page shows a simple
recipe, the cycling chain: go from run to run along a chain of neighbours, and take the slope along the first input, then along the
second, and so on in turn. Neighbouring runs then tell the model different things.

The recipe
----------
Here are 25 runs on a grid, for a function of two inputs. The chain always goes on to the nearest run it hasn't visited:

.. jupyter-execute::

   import numpy as np
   from jetgp.core import GP, Data, gradient

   def f(X):
       return np.sin(X[:, 0]) * np.cos(X[:, 1]) + 0.5 * X[:, 0] * X[:, 1]

   def gradients(X):
       return np.column_stack([np.cos(X[:, 0]) * np.cos(X[:, 1]) + 0.5 * X[:, 1],
                               -np.sin(X[:, 0]) * np.sin(X[:, 1]) + 0.5 * X[:, 0]])

   side = np.linspace(-3, 3, 5)
   X = np.array([[a, b] for b in side for a in side])
   y, G = f(X), gradients(X)

   chain, left = [0], list(range(1, 25))
   while left:
       distance = np.linalg.norm(X[left] - X[chain[-1]], axis=1)
       chain.append(left.pop(np.argmin(distance)))

   first, second = chain[0::2], chain[1::2]      # the runs with a slope along x1, and along x2

``at`` tells ``GP`` which runs have which slope. We compare the chain with no slopes at all and with every slope:

.. jupyter-execute::

   e1, e2 = np.eye(2)
   X_new = np.random.default_rng(0).uniform(-3, 3, (1000, 2))

   def error(slopes):
       model = GP(X, [Data(y, noise=0)] + slopes).fit()
       return np.sqrt(np.mean((model.predict(X_new).mean - f(X_new))**2)) / f(X_new).std()

   def one_each(first, second):
       return [Data(G[first, 0], along=[e1], at=first, noise=0),
               Data(G[second, 1], along=[e2], at=second, noise=0)]

   errors = {"values only": error([]),
             "chain, one slope per run": error(one_each(first, second)),
             "every slope": error(gradient(G, noise=0))}
   for name, value in errors.items():
       print(f"{name:26s} error {value:.4%}")

Does the chain matter?
----------------------
Perhaps any mix of slopes would do as well. To find out, we shuffle them: 40 times, 13 runs drawn at random get a slope along the
first input, and the other 12 along the second.

.. jupyter-execute::

   shuffled = []
   for seed in range(40):
       order = np.random.default_rng(seed).permutation(25)
       shuffled.append(error(one_each(order[:13], order[13:])))

   for name, value in (("typical", np.median(shuffled)), ("best", min(shuffled)), ("worst", max(shuffled))):
       print(f"{name:8s} shuffle   error {value:.4%}")

.. jupyter-execute::
   :hide-code:

   import matplotlib.pyplot as plt

   ink, muted, blue, orange = "#191919", "#666666", "#257de0", "#d9722e"
   fig, (left_ax, right_ax) = plt.subplots(1, 2, figsize=(9.5, 4), constrained_layout=True, width_ratios=[1, 1.25])
   left_ax.plot(*X[chain].T, color="#c9c9c9", lw=1.6, zorder=1)
   for runs, step, color, label in ((first, (0.42, 0), blue, "slope along $x_1$"),
                                    (second, (0, 0.42), orange, "slope along $x_2$")):
       for a, b in X[runs]:
           left_ax.plot([a - step[0], a + step[0]], [b - step[1], b + step[1]], color=color, lw=3, solid_capstyle="round", zorder=2)
       left_ax.plot([], [], color=color, lw=3, label=label)
   left_ax.plot(*X.T, "o", color=ink, ms=5, zorder=3)
   left_ax.set(xlabel="$x_1$", ylabel="$x_2$", aspect="equal")
   left_ax.set_title("The chain", loc="left", color=ink)
   left_ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)
   right_ax.plot(shuffled, np.random.default_rng(1).uniform(-0.18, 0.18, 40), "o", color="#9a9a9a", ms=6, mec="white", alpha=0.9)
   right_ax.text(np.median(shuffled), 0.3, "40 shuffles", color=muted, ha="center")
   for name, color, height in (("values only", ink, 0.3), ("chain, one slope per run", blue, -0.32), ("every slope", ink, 0.3)):
       right_ax.plot(errors[name], 0, "D", color=color, ms=9, mec="white", zorder=3)
       right_ax.text(errors[name], height, name, color=ink, ha="center", va="top" if height < 0 else "baseline")
   right_ax.set(xscale="log", xlim=(6e-5, 0.12), ylim=(-0.8, 0.8), yticks=[], xlabel="error, as a share of the function's spread")
   right_ax.set_xticks([1e-4, 1e-3, 1e-2, 1e-1], ["0.01%", "0.1%", "1%", "10%"])
   right_ax.set_title("Its error, against random placements", loc="left", color=ink)
   right_ax.grid(axis="x", color="#ececec", lw=0.8)
   right_ax.set_axisbelow(True)
   for ax in (left_ax, right_ax):
       ax.spines[["top", "right"]].set_visible(False)
   right_ax.spines["left"].set_visible(False)
   plt.show()

Any mix of slopes is far better than none. On this grid, the chain is better still: its error is a quarter of the typical shuffle's,
and it beats all 40 of them. Every slope would bring the error down to about a third of the chain's, with 75 numbers instead of 50.

What to expect
--------------
Don't count on such a clear win elsewhere. A grid suits the chain, because the two slopes end up in a regular pattern. We repeated
the comparison with runs scattered at random, for eight functions of two to four inputs with eight sets of runs each. The chain
beat the typical shuffle in 42 of these 64 cases, but typically by only a few percent.

So what counts most is to have a slope at every run. The chain is a simple way to choose them that needs no luck.

If you can choose any direction, not only the inputs, see :doc:`Choosing Directional Derivatives
</JetGP_module_examples/active_learning/choosing_directions>`.
