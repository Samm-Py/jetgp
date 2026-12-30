"""Draws the front page's figure, docs/source/_static/front_page_slopes.png: six runs of sin(3x) + 0.5x, without and with their slopes.
The first part is the example shown on the front page (docs/source/index.rst): keep the two the same. Run it from any folder: python docs/draw_front_page.py"""
import os
import numpy as np
from jetgp.full_degp.degp import degp

# Six runs of a model that returns its value and its slope
X = np.linspace(0, 4, 6).reshape(-1, 1)
y = np.sin(3 * X) + 0.5 * X
dy = 3 * np.cos(3 * X) + 0.5

model = degp(X, [y, dy], n_order=1, n_bases=1,
             der_indices=[[[[1, 1]]]],                   # the first derivative along x1...
             derivative_locations=[[0, 1, 2, 3, 4, 5]])  # ...at all six points
params = model.optimize_hyperparameters()

X_new = np.linspace(0, 4, 400).reshape(-1, 1)
mean, var = model.predict(X_new, params, calc_cov=True)

# ---- the figure ----
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
m0 = degp(X, [y], n_order=0, n_bases=1, der_indices=[], derivative_locations=[])
p0 = m0.optimize_hyperparameters(); mean0, var0 = m0.predict(X_new, p0, calc_cov=True)
ink, ink2, blue = "#191919", "#666666", "#257de0"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#c8c8c8", "xtick.color": ink2, "ytick.color": ink2, "axes.labelcolor": ink2})
fig, axs = plt.subplots(1, 2, figsize=(10, 3.7), sharey=True, constrained_layout=True)
x = X_new[:, 0]; truth = np.sin(3 * x) + 0.5 * x
for ax, mu, v, title in ((axs[0], mean0, var0, "Six runs, values only"), (axs[1], mean, var, "The same six runs, with slopes")):
    mu, sd = np.ravel(mu), np.sqrt(np.clip(np.ravel(v), 0, None))
    print(title, 'max err %.4f' % np.abs(mu - truth).max(), 'max sd %.4f' % sd.max(), 'in band %.2f' % np.mean(np.abs(mu - truth) <= 2 * sd + 1e-9))
    ax.fill_between(x, mu - 2 * sd, mu + 2 * sd, color=blue, alpha=0.18, lw=0, label="± 2 standard deviations")
    ax.plot(x, mu, color=blue, lw=2.2, label="GP prediction")
    ax.plot(x, truth, color=ink, lw=1.4, ls=(0, (4, 3)), label="True function")
    ax.plot(X, y, "o", color=ink, ms=7, mec="white", mew=1.2, zorder=5, label="Training runs")
    ax.set_title(title, loc="left", color=ink, fontsize=12.5); ax.set(xlabel="x", xlim=(-0.2, 4.2), xticks=range(5)); ax.grid(color="#ececec", lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
for xi, yi, si in zip(X[:, 0], y[:, 0], dy[:, 0]):
    h = 0.22 / np.hypot(1, si / 2.2); axs[1].plot([xi - h, xi + h], [yi - h * si, yi + h * si], color="#f47230", lw=3, solid_capstyle="round", zorder=4, label="Slopes" if xi == 0 else None)
axs[0].set_ylabel("f(x)")
h, l = axs[1].get_legend_handles_labels(); fig.legend(h, l, loc="outside lower center", ncol=5, frameon=False, labelcolor=ink)
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "source", "_static", "front_page_slopes.png"), dpi=170)
