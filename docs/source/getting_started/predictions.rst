:orphan:

Predictions
===========

Once a model is trained, ``predict`` gives you the function at new points, with a standard deviation that says how sure the model
is. It predicts derivatives as well, also ones you never gave it.

Step 1: The mean and how sure it is
-----------------------------------
Here is a model trained on eight values between 0 and 4. We ask it for points up to 6, well past the last run:

.. jupyter-execute::

   import numpy as np
   from jetgp.core import GP, Data

   def f(x):
       return np.sin(3 * x) + 0.5 * x

   X = np.linspace(0, 4, 8).reshape(-1, 1)
   model = GP(X, [Data(f(X[:, 0]))]).fit()

   X_new = np.linspace(0, 6, 300).reshape(-1, 1)
   p = model.predict(X_new, variance=True)

.. jupyter-execute::
   :hide-code:

   import matplotlib.pyplot as plt

   ink, muted, blue = "#191919", "#666666", "#257de0"
   x = X_new[:, 0]
   fig, ax = plt.subplots(figsize=(8, 3.9), constrained_layout=True)
   ax.fill_between(x, p.mean - 2 * p.sd, p.mean + 2 * p.sd, color=blue, alpha=0.18, lw=0, label="± 2 standard deviations")
   ax.plot(x, p.mean, color=blue, lw=2.2, label="GP prediction")
   ax.plot(x, f(x), color=ink, lw=1.4, ls=(0, (4, 3)), label="True function")
   ax.plot(X[:, 0], f(X[:, 0]), "o", color=ink, ms=7, mec="white", label="Runs")
   ax.axvline(4, color=muted, lw=1)
   ax.text(4.06, 0.03, "past the last run", color=muted, transform=ax.get_xaxis_transform())
   ax.set_xlabel("x")
   ax.set_ylabel("f(x)")
   ax.grid(color="#ececec", lw=0.8)
   ax.set_axisbelow(True)
   ax.spines[["top", "right"]].set_visible(False)
   fig.legend(loc="outside lower center", ncol=4, frameon=False)
   plt.show()

``p.mean`` is the model's best guess and ``p.sd`` its standard deviation, one number for each point. Between the runs, the true
curve stays inside the band, which closes at every run. Past the last run it doesn't: the prediction falls back to the average of
the data, and the true curve leaves the band. A GP only knows the function near its runs, so don't rely on the band far beyond
them.

If you only need the mean, leave out ``variance=True``.

Step 2: Slopes from values alone
--------------------------------
You can ask for derivatives that you never gave the model. ``along`` works as in :doc:`Your Data <your_data>`: ``[e1]`` is a
slope, ``[e1, e1]`` a second derivative. This model has ten values and nothing else:

.. jupyter-execute::

   X = np.linspace(0, 4, 10).reshape(-1, 1)
   model = GP(X, [Data(f(X[:, 0]))]).fit()

   e1 = np.array([1.0])
   X_new = np.array([[0.5], [1.5], [2.5]])
   slope = model.predict(X_new, along=[e1], variance=True)
   print("predicted slopes:   ", slope.mean.round(3))
   print("standard deviations:", slope.sd.round(3))
   print("true slopes:        ", (3 * np.cos(3 * X_new[:, 0]) + 0.5).round(3))

The model works these slopes out from the curve it has learned, so they are only as good as that curve. With the eight runs of
step 1 they would typically be off by 0.8, and the model says so: its standard deviation is about 1.8. With ten
runs, both are about 0.01. So look at ``sd`` before you rely on a derivative that you never measured.

Each call predicts one thing: the function, or one derivative. Ask again for the next one; the model doesn't have to be trained
again.

Step 3: Several inputs
----------------------
With several inputs, you can predict the slope along any of them, or along any other direction. Here the model has fifteen runs
with values and slopes along the first input only:

.. jupyter-execute::

   def g(X):
       return np.sin(X[:, 0]) * np.exp(X[:, 1] / 2)

   def gradients(X):
       return np.column_stack([np.cos(X[:, 0]) * np.exp(X[:, 1] / 2), g(X) / 2])

   e1, e2 = np.eye(2)
   X = np.random.default_rng(1).uniform(0, 4, (15, 2))
   model = GP(X, [Data(g(X)), Data(gradients(X)[:, 0], along=[e1])]).fit()

   X_new = np.random.default_rng(0).uniform(0, 4, (1000, 2))
   v = np.array([1.0, 1.0])
   G = gradients(X_new)
   for name, along, true in [("the function", [], g(X_new)),
                             ("slope along x1", [e1], G[:, 0]),
                             ("slope along x2 (never measured)", [e2], G[:, 1]),
                             ("slope along [1, 1]", [v], G @ v)]:
       p = model.predict(X_new, along=along)
       error = np.sqrt(np.mean((p.mean - true)**2)) / true.std()
       print(f"{name:32s} error {error:4.1%} of its spread")

The slope along the second input is the least accurate, because the model has to work it out from the rest.

For a whole gradient, predict one slope for each input and put them side by side, one row per point and one column per input:

.. jupyter-execute::

   G_new = np.column_stack([model.predict(X_new, along=[e]).mean for e in np.eye(2)])
   print(G_new.shape)

Step 4: Good to know
--------------------
**The standard deviation can be too small.** The default kernel, the squared exponential, suits smooth functions but tends to
underestimate the uncertainty :footcite:`Roberts2026JetGP,HadjiSzabo2021`, above all when runs are few. We tried three smooth
functions of two inputs, each with 15 runs that gave values and slopes. Between the runs, the band of ± 2 standard deviations
should hold about 95% of the function's true values. With the default kernel it typically held 81 to 100% of them, and in the
worst case only 18%. With a Matérn kernel it typically held 99 to 100%, but the predictions were 3 to 40 times less accurate.

You can check your own model: keep a few runs out of the training and see how far off the predictions are, counted in standard
deviations. Nearly all of these numbers should lie between -2 and 2:

.. jupyter-execute::

   X = np.random.default_rng(4).uniform(0, 4, (20, 2))
   train, test = X[:15], X[15:]
   for kernel in ("SE", "Matern"):
       p = GP(train, [Data(g(train))], kernel=kernel).fit().predict(test, variance=True)
       print(f"{kernel:7s}", ((p.mean - g(test)) / p.sd).round(1))

In this example, three of the five runs are about 3 standard deviations off with the default kernel, so its band is too narrow.
With the Matérn kernel, all five are fine.

**The band is for the function, not for a new measurement.** If your measurements are noisy, add the variance of the noise:
``np.sqrt(p.variance + noise**2)``. See :doc:`Noisy Data </JetGP_module_examples/noisy_data_gp>`.

**The kernel limits the order.** With the default kernel you can predict derivatives up to order 6. A Matérn kernel has
derivatives only up to its ``smoothness``; unless you set it, that is the highest order in your data, and at least 1.

**Many points are fine.** ``predict`` works through them in blocks, so you don't need to split them up yourself.

References
----------

.. footbibliography::
