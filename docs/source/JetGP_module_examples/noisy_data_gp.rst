:orphan:

Noisy Data
==========

Overview
--------
If you know how noisy your data are, tell the model: give each ``Data`` line its ``noise``, **a standard deviation in the
units of the numbers on that line**. One number means the same noise for the whole line; a list gives every measurement its
own. This page shows three cases with one input, then a mix of measurements with two.

JetGP allows for a little noise on its own, up to about 0.1% of the spread of your values. Beyond that, a model that isn't
told about the noise treats it as part of the function, and is far too sure of its predictions.

Step 1: Noisy values and slopes
-------------------------------
Twelve runs of a model that returns a value and a slope. ``observe`` adds the noise.

.. jupyter-execute::

   import numpy as np
   import matplotlib.pyplot as plt
   from jetgp.core import GP, Data

   n = 12
   X = np.linspace(0, 4, n).reshape(-1, 1)          # one row per run, one column per input
   X_new = np.linspace(0, 4, 300).reshape(-1, 1)

   def f(x):
       return np.sin(3 * x) + 0.5 * x

   def slope(x):
       return 3 * np.cos(3 * x) + 0.5

   def observe(value_noise, slope_noise, seed=0):
       """The values and slopes at X, with normal noise of the given standard deviations."""
       rng = np.random.default_rng(seed)
       values = f(X[:, 0]) + value_noise * rng.normal(size=n)
       slopes = slope(X[:, 0]) + slope_noise * rng.normal(size=n)
       return values, slopes

Step 2: Tell the model
----------------------
A model takes one ``Data`` line for the values and one for the slopes. ``along`` says which way a slope points: here along
``e1``, the only input.

.. jupyter-execute::

   e1 = np.array([1.0])

   def fit(values, slopes, value_noise=None, slope_noise=None):
       model = GP(X, [Data(values, noise=value_noise),
                      Data(slopes, along=[e1], noise=slope_noise)])
       return model.fit()

   # Noise that grows from point to point
   growing = np.linspace(0.02, 0.5, n)

   same, noisier_slopes, grows = observe(0.2, 0.2), observe(0.1, 1.0), observe(growing, 2 * growing)

   models = {"Same noise, but not passed": fit(*same),
             "Same noise for every number": fit(*same, 0.2, 0.2),
             "Slopes noisier than values": fit(*noisier_slopes, 0.1, 1.0),
             "Noise that grows with x": fit(*grows, growing, 2 * growing)}

   for name, model in models.items():
       p = model.predict(X_new, variance=True)
       error = np.sqrt(np.mean((p.mean - f(X_new[:, 0]))**2))
       print(f"{name:28s} error (RMSE) {error:.3f}, average standard deviation {p.sd.mean():.3f}")

.. jupyter-execute::
   :hide-code:

   ink, muted, blue = "#191919", "#666666", "#257de0"
   fig, axs = plt.subplots(2, 2, figsize=(10, 6.4), sharex=True, sharey=True, constrained_layout=True)
   x = X_new[:, 0]
   for ax, (name, model), values, noise in zip(axs.flat, models.items(), (same[0], same[0], noisier_slopes[0], grows[0]),
                                               (0.2, 0.2, 0.1, growing)):
       p = model.predict(X_new, variance=True)
       ax.fill_between(x, p.mean - 2 * p.sd, p.mean + 2 * p.sd, color=blue, alpha=0.18, lw=0, label="± 2 standard deviations")
       ax.plot(x, p.mean, color=blue, lw=2.2, label="GP prediction")
       ax.plot(x, f(x), color=ink, lw=1.4, ls=(0, (4, 3)), label="True function")
       ax.errorbar(X[:, 0], values, yerr=2 * noise, fmt="o", color=ink, ms=5, mec="white",
                   ecolor=muted, elinewidth=1, label="Observed values, ± 2 noise sd")
       ax.set_title(name, loc="left", color=ink)
       ax.grid(color="#ececec", lw=0.8)
       ax.set_axisbelow(True)
       ax.spines[["top", "right"]].set_visible(False)
   for ax in axs[1]:
       ax.set_xlabel("x")
   for ax in axs[:, 0]:
       ax.set_ylabel("f(x)")
   fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False)
   plt.show()

**Explanation:**

- **Top left:** the model wasn't told about the noise. It bends to follow every value and slope, and its uncertainty is far
  too small.
- **Top right:** the same data with ``noise=0.2`` on both lines. The curve no longer has to pass through the points, and its
  error is about a third of what it was.
- **Bottom left:** the slopes (not drawn) are ten times noisier than the values, so the model relies mostly on the values
  and the slopes add only a little.
- **Bottom right:** the model trusts the clean points on the left more than the noisy ones on the right.

The blue band is the uncertainty of the function itself. To see where a new noisy measurement might land, add its noise
variance to the predicted variance.

Any mix of measurements
-----------------------
Every line has its own noise, whatever it holds. Here, with two inputs, the values are known at all fifteen points and the
slope along one diagonal at five of them, each with its own noise:

.. jupyter-execute::

   P = np.random.default_rng(0).uniform(0, 4, (15, 2))
   diagonal = np.array([1.0, 1.0])
   some = [0, 3, 6, 9, 12]

   values = np.sin(P[:, 0]) + 0.5 * P[:, 1]
   slopes = np.cos(P[some, 0]) + 0.5      # along [1, 1]: d/dx1 + d/dx2

   model = GP(P, [Data(values, noise=0.05),
                  Data(slopes, along=[diagonal], at=some, noise=[0.1, 0.1, 0.2, 0.2, 0.4])]).fit()
   print(model)

A direction twice as long doubles the slope, and its noise with it.

SDEGP and WDEGP, for large training sets, take their noise in another form: see :doc:`noisy_data`.

How noisy is too noisy?
-----------------------
A slope and a value have different units, so their noises can't be compared directly. Multiply the slope's noise by the
length scale, roughly the distance over which the function changes, and then they can. The table says how many extra plain
runs one slope is worth, if those runs are as noisy as the ones you have:

.. list-table::
   :header-rows: 1
   :widths: 60 40

   * - (slope noise × length scale) ÷ value noise
     - One slope is worth
   * - 0 (an exact slope)
     - 3 to 9 runs, or more
   * - 1
     - 1.3 to 2.7 runs
   * - 3
     - 0.25 to 0.9 runs
   * - 10
     - 0.03 to 0.17 runs
   * - 30
     - almost nothing

So a slope up to about three times noisier than a value, in these units, still helps. Past ten times, it adds very little.
A trained model knows its length scales, one per input, in the units of your data. In the bottom left panel above:

.. jupyter-execute::

   length_scale = models["Slopes noisier than values"].length_scales[0]
   print(f"length scale {length_scale:.2f}, ratio {1.0 * length_scale / 0.1:.1f}")

Take the table as a guide: it comes from nine cases with one input, evenly spaced points and a known squared-exponential
kernel.

**If your values are exact,** what counts is how well the GP already knows the slope. A slope whose noise equals that
uncertainty was worth about a quarter of a run in our three cases, so noisy slopes help less as you add points.
:doc:`/getting_started/derivative_worth` covers exact data. For your own problem, :doc:`the active-learning scores
<active_learning/index>` can compare a run with a derivative, noise included.

Theory: :doc:`/theory/observation_noise`.
