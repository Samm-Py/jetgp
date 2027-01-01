:orphan:

Your Data
=========

JetGP can learn from values, slopes and higher derivatives, along the inputs or along any other direction. You give them as a
list, with one ``Data`` line for each kind of measurement. A line holds the numbers and, where needed, says along which
direction they are derivatives, at which points you have them, and how noisy they are. This page starts with the smallest
example and adds one thing at a time.

Step 1: Values and slopes
-------------------------
Six runs of a model with one input. Each run returns a value and a slope:

.. jupyter-execute::

   import numpy as np
   from jetgp.core import GP, Data

   def f(x):
       return np.sin(3 * x) + 0.5 * x

   def slope(x):
       return 3 * np.cos(3 * x) + 0.5

   X = np.linspace(0, 4, 6).reshape(-1, 1)      # one row per run, one column per input
   values, slopes = f(X[:, 0]), slope(X[:, 0])
   e1 = np.array([1.0])                         # the direction of the slopes: along the only input

   model = GP(X, [Data(values, noise=0),
                  Data(slopes, along=[e1], noise=0)])
   model.fit()

   X_new = np.array([[0.5], [1.5], [2.5]])
   p = model.predict(X_new, variance=True)
   for x, mean, sd in zip(X_new[:, 0], p.mean, p.sd):
       print(f"x = {x}:  predicted {mean:8.5f} ± {sd:.5f},  true value {f(x):8.5f}")

``Data(values)`` holds one number per row of ``X``, in the same order. ``Data(slopes, along=[e1])`` does too, and ``along`` says
that they are derivatives in the direction ``e1``. ``fit`` trains the model. ``predict`` gives the mean at new points and, with
``variance=True``, its standard deviation too.

``noise=0`` says that the numbers are exact, for example because they come from a simulation without any noise of its own. Without
it, ``GP`` looks for noise in your data, and with only a few runs it can take the function itself for noise: with values and slopes
at the four runs of step 2, the error would be nearly five times larger. If your numbers may be noisy, leave it out, or give the
noise if you know it, as in step 6.

Step 2: Higher derivatives
--------------------------
``along`` takes one direction for each order of the derivative: ``[e1]`` is a slope, ``[e1, e1]`` a second derivative, and so
on, up to order 6. Here are only four runs of the same function, first with values alone and then with one more order at a time:

.. jupyter-execute::

   X = np.linspace(0, 4, 4).reshape(-1, 1)
   x = X[:, 0]

   data = [Data(f(x), noise=0),
           Data(slope(x), along=[e1], noise=0),
           Data(-9 * np.sin(3 * x), along=[e1, e1], noise=0),
           Data(-27 * np.cos(3 * x), along=[e1, e1, e1], noise=0),
           Data(81 * np.sin(3 * x), along=[e1, e1, e1, e1], noise=0)]

   models = [GP(X, data[:order + 1]).fit() for order in range(5)]

   X_new = np.linspace(0, 4, 300).reshape(-1, 1)
   for order, model in enumerate(models):
       error = np.sqrt(np.mean((model.predict(X_new).mean - f(X_new[:, 0]))**2))
       print(f"up to order {order}: {4 * (order + 1):2d} numbers, error (RMSE) {error:.7f}")

.. jupyter-execute::
   :hide-code:

   import matplotlib.pyplot as plt

   ink, blue = "#191919", "#257de0"
   fig, axs = plt.subplots(1, 3, figsize=(10, 3.7), sharex=True, sharey=True, constrained_layout=True)
   for ax, model, title in zip(axs, models, ("Values only", "Values and slopes", "... and second derivatives")):
       p = model.predict(X_new, variance=True)
       ax.fill_between(X_new[:, 0], p.mean - 2 * p.sd, p.mean + 2 * p.sd, color=blue, alpha=0.18, lw=0, label="± 2 standard deviations")
       ax.plot(X_new[:, 0], p.mean, color=blue, lw=2.2, label="GP prediction")
       ax.plot(X_new[:, 0], f(X_new[:, 0]), color=ink, lw=1.4, ls=(0, (4, 3)), label="True function")
       ax.plot(x, f(x), "o", color=ink, ms=7, mec="white", label="Runs")
       ax.set_title(title, loc="left", color=ink)
       ax.set_xlabel("x")
       ax.grid(color="#ececec", lw=0.8)
       ax.set_axisbelow(True)
       ax.spines[["top", "right"]].set_visible(False)
   axs[0].set_ylabel("f(x)")
   fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False)
   plt.show()

With four values, the GP has to guess what happens between the runs, and here it guesses wrong. The slopes tell it where the
curve is heading, and the second derivatives how it bends: with both, the prediction can't be told apart from the true curve.
This is an easy case, a smooth function with exact derivatives. Whether they pay off for your own model depends on what they
cost: see :doc:`Is a Derivative Worth Its Cost? <derivative_worth>`

Step 3: Several inputs
----------------------
A gradient is one slope for each input. Models usually return it as a table, with one row per run and one column per input, and
``gradient`` turns such a table into ``Data`` lines. The star puts them into the list. Here are ten runs of a model with two
inputs:

.. jupyter-execute::

   from jetgp.core import gradient, hessian

   def g(X):
       return np.sin(X[:, 0]) * np.exp(X[:, 1] / 2)

   X = np.random.default_rng(2).uniform(0, 4, (10, 2))
   slope1 = np.cos(X[:, 0]) * np.exp(X[:, 1] / 2)
   slope2 = g(X) / 2
   G = np.column_stack([slope1, slope2])        # one row per run, one column per input

   model = GP(X, [Data(g(X), noise=0), *gradient(G, noise=0)])

Written out, that list is one line for the values and one for each input, with ``e1`` and ``e2`` as the directions of the two
inputs:

.. jupyter-execute::

   e1, e2 = np.eye(2)

   model = GP(X, [Data(g(X), noise=0),
                  Data(slope1, along=[e1], noise=0),
                  Data(slope2, along=[e2], noise=0)])

Second derivatives work as in step 2: ``[e1, e1]`` is the one along the first input, twice, and ``[e1, e2]`` is the mixed one.
``hessian`` writes these lines for a whole table of second derivatives, ``H[run, input, input]``:

.. jupyter-execute::

   H = np.empty((10, 2, 2))
   H[:, 0, 0] = -g(X)
   H[:, 1, 1] = g(X) / 4
   H[:, 0, 1] = H[:, 1, 0] = slope1 / 2

   grid = np.linspace(0, 4, 40)
   X_new = np.array([[a, b] for a in grid for b in grid])

   def error(data):
       p = GP(X, data).fit().predict(X_new)
       return np.sqrt(np.mean((p.mean - g(X_new))**2))

   errors = [error([Data(g(X), noise=0)]),
             error([Data(g(X), noise=0), *gradient(G, noise=0)]),
             error([Data(g(X), noise=0), *gradient(G, noise=0), *hessian(H, noise=0)])]
   for name, value in zip(("values", "values and gradients", "... and Hessians"), errors):
       print(f"{name:21s} error (RMSE) {value:.4f}")

If you have only the pure second derivatives, without the mixed ones, use ``main_terms(T, 2)`` with a table like ``G``. It takes
any order up to 6.

Step 4: Only some points
------------------------
Say the gradient is expensive, and you have it for only five of the ten runs. There are two ways to say so, and they mean the
same thing.

**Name the runs you have.** Give only the numbers you measured, and use ``at`` to say which runs they belong to, as row numbers
of ``X``:

.. jupyter-execute::

   some = [0, 2, 4, 6, 8]

   print(f"error (RMSE) {error([Data(g(X), noise=0), *gradient(G[some], at=some, noise=0)]):.3f}")

**Or mark the ones you don't have.** Give the whole table, one row per run, with ``nan`` wherever nothing was measured:

.. jupyter-execute::

   G_gaps = np.full((10, 2), np.nan)
   G_gaps[some] = G[some]
   print(G_gaps[:4].round(2))

   print(f"error (RMSE) {error([Data(g(X), noise=0), *gradient(G_gaps, noise=0)]):.3f}")

The error is the same both ways. It lies between the errors of step 3, 0.627 with values alone and 0.068 with every gradient.

``at`` works on every line. ``nan`` works in the tables you give to ``gradient``, ``hessian`` and ``main_terms``, but not in
``Data`` itself. It is handy when the gaps are scattered, for example when a run has one slope but not the other.

A run can even have a derivative but no value. Only the values can't be left out altogether.

Leaving out what you don't need also keeps large problems manageable. The GP works with a matrix that has one row and one column
for every number you give it, so twice the numbers take four times the memory.

Step 5: Other directions
------------------------
A slope doesn't have to follow one of the inputs. A direction is a vector with one number per input, and the slope along ``v``
is the gradient times ``v``, ``G @ v``. Here each of the ten runs from step 3 gives one slope, along the diagonal:

.. jupyter-execute::

   v = np.array([1.0, 1.0])

   print(f"error (RMSE) {error([Data(g(X), noise=0), Data(G @ v, along=[v], noise=0)]):.3f}")

The direction can also change from run to run. Then it is a table with one row for each number. This is the Hartmann function of
three inputs, with one slope per run, each along its own gradient:

.. jupyter-execute::

   from scipy.stats import qmc

   A = np.array([[3, 10, 30], [0.1, 10, 35], [3, 10, 30], [0.1, 10, 35]])
   centers = np.array([[0.3689, 0.1170, 0.2673], [0.4699, 0.4387, 0.7470],
                       [0.1091, 0.8732, 0.5547], [0.0381, 0.5743, 0.8828]])
   weights = np.array([1.0, 1.2, 3.0, 3.2])

   def hartmann(X):
       """Values and gradients, one row per run."""
       D = X[:, None] - centers
       bumps = weights * np.exp(-(A * D**2).sum(axis=2))
       return -bumps.sum(axis=1), (2 * A * D * bumps[..., None]).sum(axis=1)

   X = qmc.LatinHypercube(d=3, seed=0).random(20)
   values, G = hartmann(X)
   steepness = np.linalg.norm(G, axis=1)
   directions = G / steepness[:, None]          # one row per run

   models = {"values": GP(X, [Data(values, noise=0)]),
             "one slope per run": GP(X, [Data(values, noise=0), Data(steepness, along=[directions], noise=0)]),
             "whole gradients": GP(X, [Data(values, noise=0), *gradient(G, noise=0)])}

   X_new = np.random.default_rng(0).random((2000, 3))
   errors = [np.sqrt(np.mean((model.fit().predict(X_new).mean - hartmann(X_new)[0])**2))
             for model in models.values()]
   for name, numbers, value in zip(models, (20, 40, 80), errors):
       print(f"{name:18s} {numbers} numbers, error (RMSE) {value:.3f}")

One slope per run halves the error, with half the numbers that whole gradients take. Which way it points matters less than you
might expect: over 24 sets of 20 runs of this function, slopes along the gradient did only a little better than slopes in random
directions, and with 40 runs no better.

Note the brackets in ``along=[directions]``: the table is *one* direction, given run by run. A list of several directions, as in
steps 2 and 3, means a higher derivative.

Step 6: Check what you gave it
------------------------------
Print a model to see what it understood, even before you train it:

.. jupyter-execute::

   model = GP(X, [Data(values, noise=0.01),
                  Data(steepness, along=[directions])])
   print(model)

There is one row for each order of derivative, with the noise you passed (here a standard deviation of 0.01 for the values).
It is worth a look: numbers in the wrong place often still give a model that trains. If you gave slopes and the table says
"second derivatives", for example, ``along`` got two directions instead of one. After ``fit``, what training found is listed
below the data.

:doc:`Noisy Data </JetGP_module_examples/noisy_data_gp>` shows what the noise does to the predictions, and how much is too much.
