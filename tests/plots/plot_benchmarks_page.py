"""
Figures for the Benchmarks page of the documentation, drawn from the results in tests/data/.

    python tests/plots/plot_benchmarks_page.py

writes PNGs, and the tables as reST include files (tables/*.inc), into docs/source/benchmarks/
(committed; the docs build does not re-plot). Each figure
shows mean NRMSE and training time against N on log-log axes: lines through the means over the
5 seeds, a faint mark per seed. Colours follow the method on every figure: JetGP DEGP orange,
GPyTorch a blue ramp (darker = more Adam iterations), GEKPLS aqua (GEKPLS-ndim dark teal squares),
the section's own JetGP model violet (darker = more), SDEGP magenta. Every colour pair that shares
a figure passes the colour-vision checks (CVD separation >= 13.5, normal vision >= 15.5, OKLab x 100).
"""
import collections
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

TESTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(TESTS_DIR, "data")
OUT_DIR = os.path.join(os.path.dirname(TESTS_DIR), "docs", "source", "benchmarks")

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
STYLE = {  # method: (colour, marker)
    "JetGP DEGP": ("#f47230", "o"),
    "JetGP DDEGP (2 directions)": ("#6a4ce2", "D"),
    "GDDEGP (q = 1)": ("#8b7cfb", "D"),
    "GDDEGP (q = 2)": ("#7054ea", "D"),
    "GDDEGP (q = 3)": ("#5934cb", "D"),
    "WDEGP (standard)": ("#8b7cfb", "D"),
    "WDEGP (grouped)": ("#5934cb", "v"),
    "SDEGP (10 points per group)": ("#e24d8b", "^"),
    "SDEGP (5 points per group)": ("#a9075c", "^"),
    "GPyTorch (100)": ("#84b9f3", "o"),
    "GPyTorch (200)": ("#338ced", "o"),
    "GPyTorch (500)": ("#1b64be", "o"),
    "GPyTorch (1000)": ("#0e3d7e", "o"),
    "GEKPLS": ("#00b894", "o"),
    "GEKPLS-ndim": ("#00775c", "s"),
}
FUNCS = {  # key: (title, d, file stem)
    "otl_circuit": ("OTL circuit (6D)", 6, "otl_circuit"),
    "borehole": ("Borehole (8D)", 8, "borehole"),
    "morris": ("Morris (20D)", 20, "morris"),
    "active_subspace": ("Active subspace (10D)", 10, "active_subspace_10d"),
}

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "savefig.dpi": 160, "figure.facecolor": "white",
})


def _read(name, **match):
    rows = json.load(open(os.path.join(DATA_DIR, name)))
    return [r for r in rows if all(r.get(k) == v for k, v in match.items())]


def results(func, method):
    """Per-seed result rows for one method on one test function."""
    stem = FUNCS[func][2]
    if method == "JetGP DEGP":
        return _read(f"results_jetgp_degp_{stem}.json" if func == "active_subspace"
                     else f"results_jetgp_{stem}.json")
    if method.startswith("JetGP DDEGP"):
        return _read(f"results_jetgp_ddegp_{stem}.json")
    if method.startswith("GDDEGP"):
        return _read(f"results_jetgp_gddegp_{method[-2]}dirs_{stem}.json")
    if method == "WDEGP (standard)":
        return _read(f"results_wdegp_{stem}.json")
    if method == "WDEGP (grouped)":
        return _read(f"results_wdegp_grouped_{stem}.json")
    if method.startswith("SDEGP"):
        return _read(f"results_sdegp_{stem}.json", points_per_group=int(method.split("(")[1].split()[0]))
    if method.startswith("GPyTorch"):
        return _read(f"results_gpytorch_{stem}_{method.split('(')[1][:-1]}iter.json")
    if method == "GEKPLS":
        return _read(f"results_gekpls_{stem}.json")
    if method == "GEKPLS-ndim":
        return _read(f"results_gekpls_ndim_{stem}.json")
    raise KeyError(method)


def series(func, method):
    """N values, per-seed (time, NRMSE) arrays, and mean time and NRMSE at each N."""
    by_n = collections.defaultdict(list)
    for r in results(func, method):
        by_n[r["n_train"]].append(r)
    ns = sorted(by_n)
    for n in ns:
        assert sorted(r["seed"] for r in by_n[n]) == list(range(1000, 1005)), (func, method, n)
    seeds = [(np.array([r["train_time"] for r in by_n[n]]), np.array([r["nrmse"] for r in by_n[n]]))
             for n in ns]
    return ns, seeds, [s[0].mean() for s in seeds], [s[1].mean() for s in seeds]


def _mean_line(ax, x, y, method):
    c, mk = STYLE[method]
    ax.plot(x, y, color=c, lw=2, solid_capstyle="round", zorder=3)
    ax.plot(x, y, ls="none", marker=mk, color=c, ms=6.5 if mk != "D" else 5.8,
            mec="white", mew=1.4, zorder=4)


def _legend(fig, methods, ncol):
    handles = [Line2D([], [], color=STYLE[m][0], marker=STYLE[m][1], lw=2, ms=6,
                      mec="white", mew=1.2, label=m) for m in methods]
    fig.legend(handles=handles, loc="upper center", ncol=ncol, frameon=False,
               bbox_to_anchor=(0.5, 1.0), handlelength=1.8, columnspacing=1.2, labelcolor=INK2)


def _n_axis(ax, ns):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels([f"{n}\n({lab})" for n, lab in zip(ns, ("d", "5d", "10d"))])
    ax.xaxis.set_minor_locator(NullLocator())


def _panel(ax, func, methods, k):
    """k = 1: NRMSE, k = 0: training time, against N."""
    for m in reversed(methods):  # the first-listed (JetGP) methods end up on top
        ns, seeds, tm, em = series(func, m)
        c, mk = STYLE[m]
        for n, s in zip(ns, seeds):
            ax.scatter(np.full(len(s[k]), n), s[k], s=9, color=c, marker=mk, alpha=0.28, lw=0, zorder=2)
        _mean_line(ax, ns, em if k else tm, m)
    _n_axis(ax, ns)


def grid_figure(funcs, methods, fname, ncol_legend=None):
    """NRMSE (top row) and training time (bottom row), one column per test function."""
    fig, axes = plt.subplots(2, len(funcs), figsize=(3.7 * len(funcs), 6.6), sharex="col", squeeze=False)
    for j, func in enumerate(funcs):
        _panel(axes[0, j], func, methods, 1)
        _panel(axes[1, j], func, methods, 0)
        axes[0, j].set_title(FUNCS[func][0], fontsize=10, loc="left")
        axes[1, j].set_xlabel("Training points N")
    axes[0, 0].set_ylabel("NRMSE")
    axes[1, 0].set_ylabel("Training time (s)")
    _legend(fig, methods, ncol_legend or len(methods))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, fname)


def pair_figure(func, methods, fname, ncol_legend=4):
    """One test function: NRMSE (left) and training time (right) against N."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 4.0))
    _panel(a1, func, methods, 1)
    _panel(a2, func, methods, 0)
    a1.set_ylabel("NRMSE")
    a2.set_ylabel("Training time (s)")
    for ax in (a1, a2):
        ax.set_xlabel("Training points N")
    a1.set_title(FUNCS[func][0], fontsize=10, loc="left")
    rows = -(-len(methods) // ncol_legend)
    _legend(fig, methods, ncol_legend)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.065 * rows))
    _save(fig, fname)


def _save(fig, fname):
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(os.path.join(OUT_DIR, fname), bbox_inches="tight")
    plt.close(fig)
    print("wrote", fname)


# ---- tables -----------------------------------------------------------------------------------
BATCHED = " [#batched]_"  # footnote on GPyTorch Morris N = 200 (posterior mean predicted in batches)


def _fmt_e(x):
    m, e = f"{x:.2e}".split("e")
    return f"{m}e{int(e)}"


def _fmt_t(t):
    return f"{t:.2f}" if t < 10 else f"{t:.1f}" if t < 100 else f"{t:.0f}"


def _list_table(func, methods, cell, indent):
    d = FUNCS[func][1]
    ns = series(func, methods[0])[0]
    pad = " " * indent
    out = [f"{pad}.. list-table::", f"{pad}   :header-rows: 1", f"{pad}   :stub-columns: 1", "",
           f"{pad}   * - Method"] + [f"{pad}     - N = {n} ({lab})" for n, lab in zip(ns, ("d", "5d", "10d"))]
    for m in methods:
        out.append(f"{pad}   * - {m}")
        for i, n in enumerate(ns):
            note = BATCHED if func == "morris" and m.startswith("GPyTorch") and n == 200 else ""
            out.append(f"{pad}     - {cell(m, i)}{note}")
    return out


def _block(funcs, methods, cell, indent):
    if len(funcs) == 1:
        return _list_table(funcs[0], methods, cell(funcs[0]), indent)
    pad = " " * indent
    out = [f"{pad}.. tab-set::", ""]
    for func in funcs:
        out += [f"{pad}   .. tab-item:: {FUNCS[func][0]}", ""] + _list_table(func, methods, cell(func), indent + 6) + [""]
    return out


def write_table(fname, funcs, methods, baseline):
    """Mean NRMSE (training time) per method and N, then the ratios to the baseline in a dropdown."""
    def absolute(func):
        def cell(m, i):
            _, _, tm, em = series(func, m)
            return f"{_fmt_e(em[i])} ({_fmt_t(tm[i])} s)"
        return cell

    def ratio(func):
        _, _, tb, eb = series(func, baseline)

        def cell(m, i):
            _, _, tm, em = series(func, m)
            return f"{em[i] / eb[i]:.2f} ({tm[i] / tb[i]:.2f})"
        return cell

    others = [m for m in methods if m != baseline]
    lines = [f".. Generated by tests/plots/plot_benchmarks_page.py from tests/data; do not edit.", "",
             "Mean NRMSE (training time) over 5 seeds.", ""]
    lines += _block(funcs, methods, absolute, 0) + [""]
    lines += [f".. dropdown:: Ratios to {baseline}", "",
              f"   NRMSE ratio (training-time ratio): each method's mean divided by {baseline}'s;",
              "   below 1 is better.", ""]
    lines += _block(funcs, others, ratio, 3) + [""]
    path = os.path.join(OUT_DIR, "tables", fname)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(lines))
    print("wrote tables/" + fname)


GPY_ALL = ["GPyTorch (100)", "GPyTorch (200)", "GPyTorch (500)", "GPyTorch (1000)"]
GPY_ENDS = ["GPyTorch (100)", "GPyTorch (1000)"]
GEK = ["GEKPLS", "GEKPLS-ndim"]

if __name__ == "__main__":
    grid_figure(["otl_circuit", "borehole", "morris"], ["JetGP DEGP"] + GPY_ALL + GEK,
                "fig1_degp_baselines.png")
    pair_figure("active_subspace", ["JetGP DDEGP (2 directions)", "JetGP DEGP"] + GPY_ENDS + GEK,
                "fig2_active_subspace.png", ncol_legend=3)
    pair_figure("morris", ["GDDEGP (q = 1)", "GDDEGP (q = 2)", "GDDEGP (q = 3)", "JetGP DEGP"]
                + GPY_ENDS + GEK, "fig3_gddegp.png", ncol_legend=4)
    pair_figure("morris", ["WDEGP (standard)", "WDEGP (grouped)", "JetGP DEGP"] + GPY_ENDS + GEK,
                "fig4_wdegp.png", ncol_legend=4)
    sdegp = ["JetGP DEGP", "SDEGP (10 points per group)", "SDEGP (5 points per group)",
             "WDEGP (standard)", "WDEGP (grouped)"]
    pair_figure("morris", sdegp, "fig5_sdegp.png", ncol_legend=3)

    write_table("table1_degp_baselines.inc", ["otl_circuit", "borehole", "morris"],
                ["JetGP DEGP"] + GPY_ALL + GEK, "JetGP DEGP")
    write_table("table2_active_subspace.inc", ["active_subspace"],
                ["JetGP DDEGP (2 directions)", "JetGP DEGP"] + GPY_ALL + GEK, "JetGP DDEGP (2 directions)")
    write_table("table3_gddegp.inc", ["morris"], ["GDDEGP (q = 1)", "GDDEGP (q = 2)", "GDDEGP (q = 3)",
                "JetGP DEGP"] + GPY_ENDS + GEK, "GDDEGP (q = 1)")
    write_table("table4_wdegp.inc", ["morris"], ["WDEGP (standard)", "WDEGP (grouped)", "JetGP DEGP"]
                + GPY_ENDS + GEK, "WDEGP (standard)")
    write_table("table5_sdegp.inc", ["morris"], sdegp, "JetGP DEGP")
