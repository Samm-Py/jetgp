Noisy Data
==========

Overview
--------
If you know how noisy your data are, tell the model: pass ``sigma_data``, **one standard deviation per
number in** ``y_train``, in the same order and the same units. Each value and each derivative can have its
own. This page shows three cases with DEGP, then what changes for the other models.

JetGP allows for a little noise on its own, up to about 0.1% of the spread of your values. Beyond that, a model that isn't
told about the noise treats it as part of the function, and is far too sure of its predictions.

---

Step 1: Noisy values and slopes
-------------------------------
Twelve runs of a model that returns a value and a slope. ``observe`` adds the noise.

.. jupyter-execute::

   import numpy as np
   import matplotlib.pyplot as plt
   from jetgp.full_degp.degp import degp

   n = 12
   X = np.linspace(0, 4, n).reshape(-1, 1)
   X_new = np.linspace(0, 4, 300).reshape(-1, 1)

   def f(x):
       return np.sin(3 * x) + 0.5 * x

   def slope(x):
       return 3 * np.cos(3 * x) + 0.5

   def observe(value_noise, slope_noise, seed=0):
       """The values and slopes at X, with normal noise of the given standard deviations."""
       rng = np.random.default_rng(seed)
       return [f(X) + rng.normal(size=(n, 1)) * np.reshape(value_noise, (-1, 1)),
               slope(X) + rng.normal(size=(n, 1)) * np.reshape(slope_noise, (-1, 1))]

   def fit(y_train, sigma_data=None):
       model = degp(X, y_train, n_order=1, n_bases=1, der_indices=[[[[1, 1]]]],
                    derivative_locations=[list(range(n))], sigma_data=sigma_data)
       params = model.optimize_hyperparameters()
       mean, var = model.predict(X_new, params, calc_cov=True)
       return mean.flatten(), np.sqrt(var.flatten())

---

Step 2: Tell the model
----------------------
``sigma_data`` lists the noise of the twelve values first and then of the twelve slopes, as ``y_train``
does.

.. jupyter-execute::

   # The same noise for every number
   y_same = observe(0.2, 0.2)
   sigma_same = np.full(2 * n, 0.2)

   # Slopes noisier than values
   y_slopes = observe(0.1, 1.0)
   sigma_slopes = np.concatenate([np.full(n, 0.1), np.full(n, 1.0)])

   # Noise that grows from point to point
   growing = np.linspace(0.02, 0.5, n)
   y_growing = observe(growing, 2 * growing)
   sigma_growing = np.concatenate([growing, 2 * growing])

   fits = [("Same noise, but not passed", y_same, None),
           ("Same noise for every number", y_same, sigma_same),
           ("Slopes noisier than values", y_slopes, sigma_slopes),
           ("Noise that grows with x", y_growing, sigma_growing)]

   results = []
   for name, y_train, sigma_data in fits:
       mean, sd = fit(y_train, sigma_data)
       results.append((mean, sd))
       error = np.sqrt(np.mean((mean - f(X_new).flatten())**2))
       print(f"{name:28s} error (RMSE) {error:.3f}, average standard deviation {sd.mean():.3f}")

.. jupyter-execute::
   :hide-code:

   ink, muted, blue = "#191919", "#666666", "#257de0"
   fig, axs = plt.subplots(2, 2, figsize=(10, 6.4), sharex=True, sharey=True, constrained_layout=True)
   x = X_new.flatten()
   for ax, (name, y_train, sigma_data), (mean, sd) in zip(axs.flat, fits, results):
       ax.fill_between(x, mean - 2 * sd, mean + 2 * sd, color=blue, alpha=0.18, lw=0, label="± 2 standard deviations")
       ax.plot(x, mean, color=blue, lw=2.2, label="GP prediction")
       ax.plot(x, f(x), color=ink, lw=1.4, ls=(0, (4, 3)), label="True function")
       shown = sigma_same if sigma_data is None else sigma_data
       ax.errorbar(X.flatten(), y_train[0].flatten(), yerr=2 * shown[:n], fmt="o", color=ink, ms=5, mec="white",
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
- **Top right:** the same data with ``sigma_data``. The curve no longer has to pass through the points, and its error is
  about a third of what it was.
- **Bottom left:** the slopes (not drawn) are ten times noisier than the values, so the model relies mostly on the values
  and the slopes add only a little.
- **Bottom right:** the model trusts the clean points on the left more than the noisy ones on the right.

The blue band is the uncertainty of the function itself. To see where a new noisy measurement might land, add its noise
variance to the predicted variance.

---

The other models
----------------
**DDEGP, GDDEGP and SDEGP** take ``sigma_data`` exactly as DEGP does: the function values, then each derivative at its own
``derivative_locations``, in the order of ``y_train``. A derivative observed at only 5 points takes 5 numbers.

**WDEGP** keeps its data submodel by submodel, so ``sigma_data`` goes the same way: the noise of the first submodel's
values, then of its derivatives, then the same for the next submodel. Every submodel holds all the function values, so
repeat their noise for each one, unchanged. Here two submodels split the slopes between them, taking every other point.
``mode="full"`` predicts with all the data at once:

.. jupyter-execute::

   from jetgp.wdegp.wdegp import wdegp

   halves = [list(range(0, n, 2)), list(range(1, n, 2))]
   values, slopes = y_slopes
   value_noise, slope_noise = sigma_slopes[:n], sigma_slopes[n:]

   model = wdegp(X, [[values, slopes[half]] for half in halves], n_order=1, n_bases=1,
                 der_indices=[[[[[1, 1]]]]] * 2, derivative_locations=[[half] for half in halves],
                 sigma_data=np.concatenate([np.concatenate([value_noise, slope_noise[half]]) for half in halves]))
   params = model.optimize_hyperparameters()
   mean, var = model.predict(X_new, params, calc_cov=True, mode="full")
   print(f"error (RMSE) {np.sqrt(np.mean((mean.flatten() - f(X_new).flatten())**2)):.3f}")

---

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
In the bottom left panel above, the ratio is about 6.

You can get the length scale from a trained model. JetGP stores its inverse, in normalized units, so for input ``j``, with
the default settings, it is ``X_train[:, j].std() / 10**params[j]``.

Take the table as a guide: it comes from nine cases with one input, evenly spaced points and a known squared-exponential
kernel.

**If your values are exact,** what counts is how well the GP already knows the slope. A slope whose noise equals that
uncertainty was worth about a quarter of a run in our three cases, so noisy slopes help less as you add points.
:doc:`/getting_started/derivative_worth` covers exact data. For your own problem, :doc:`the active-learning scores
<active_learning/index>` can compare a run with a derivative, noise included.

Theory: :doc:`/theory/observation_noise`.
