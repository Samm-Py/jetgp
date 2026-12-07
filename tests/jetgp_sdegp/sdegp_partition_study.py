"""
Study (PR 4 of the unified SDEGP framework, 2026-12-07): which partition scaling should SDEGP
submodel_type='gddegp' use by default? Compares partition_scaling "none", "projection" and
"random_directions" with an oracle (balanced k-means on the true S_k = mean(df/dx_k^2) over the
training points), for four ways of choosing the q directional derivatives at each point:

  random    q independent unit directions drawn uniformly at random
  gradient  the gradient direction g / |g|, plus q - 1 random
  variance  the top-q eigenvectors of the posterior covariance of the gradient under a GP
            fitted to the function values only (directions with the most uncertain derivative;
            a one-shot proxy for active learning). Not in the 2026-12-07 run: without updating
            the posterior between points, every point picks nearly the same few coordinates
            (Morris, N = 1000: 97-99% of both directions on inputs 2, 4, 6), so it is no fair
            stand-in for active learning; sequential directions are a separate study.
  predicted the gradient direction predicted by that GP, plus q - 1 random

Protocol of the benchmarks (tests/jetgp_sdegp/jetgp_sdegp_morris.py): LHS training designs,
2000 LHS test points (seed 99), SE anisotropic kernel, JADE (10 generations, population 10,
local L-BFGS every 10); balanced k-means with 10 points per group (m = n_train // 10).
The directional derivative values are exact (from the analytic gradient).

Usage: python sdegp_partition_study.py FUNCTION N_TRAIN SEED STRATEGY [Q] [OUT_DIR]
Runs the four partitions for one (function, N, seed, strategy) in one process and prints one
JSON line per partition. The function-values GP of the 'variance' and 'predicted' strategies is
cached per (function, N, seed) in OUT_DIR (default: current folder).
"""
import json
import os
import sys
import time
import warnings

import numpy as np
from scipy.stats.qmc import LatinHypercube

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")
from benchmark_functions import (borehole, borehole_gradient, compute_metrics,  # noqa: E402
                                 generate_test_data, morris, morris_gradient, otl_circuit,
                                 otl_circuit_gradient)
from jetgp.full_degp.degp import degp  # noqa: E402
from jetgp.sdegp.sdegp import sdegp  # noqa: E402
from jetgp.sdegp.sliced_partition import balanced_kmeans_indices  # noqa: E402

FUNCTIONS = {"morris": (morris, morris_gradient, 20), "borehole": (borehole, borehole_gradient, 8),
             "otl_circuit": (otl_circuit, otl_circuit_gradient, 6)}
STRATEGIES = ("random", "gradient", "variance", "predicted")
PARTITIONS = ("none", "projection", "random_directions", "oracle")
POINTS_PER_GROUP = 10
N_TEST = 2000
JADE = dict(optimizer="jade", n_generations=10, local_opt_every=10, pop_size=10)


def unit_rows(rng, n, d):
    R = rng.standard_normal((n, d))
    return R / np.linalg.norm(R, axis=1, keepdims=True)


def gradient_posterior(X, y, params, batch=100):
    """
    Posterior mean (N, d) and covariance (N, d, d) of the gradient at each training point under
    JetGP's anisotropic SE GP on normalized data, given the function values only, in input units.

    k(z, z') = s2 exp(-1/2 sum_k lam_k (z_k - z'_k)^2), lam_k = (10^params_k)^2, s2 = (10^params[-2])^2,
    noise (10^params[-1])^2; cov(f(z_j), df/dz_k(z_i)) = k_ji lam_k (z_jk - z_ik), and
    Cov[grad f(z_i) | f] = s2 diag(lam) - v_i^T (K + noise I)^-1 v_i. Closed form in n x n memory
    (JetGP's own derivative prediction needs second-order OTI arrays with d bases).
    """
    from scipy.linalg import cho_factor, cho_solve, solve_triangular
    mu_x, sd_x, mu_y, sd_y = X.mean(0), X.std(0), y.mean(), y.std()
    Z, yt = (X - mu_x) / sd_x, (y - mu_y) / sd_y
    n, d = Z.shape
    lam, s2, sn2 = (10.0 ** params[:-2]) ** 2, (10.0 ** params[-2]) ** 2, (10.0 ** params[-1]) ** 2
    sq = np.zeros((n, n))
    for k in range(d):
        dk = Z[:, k][:, None] - Z[:, k][None, :]
        sq += lam[k] * dk * dk
    K = s2 * np.exp(-0.5 * sq)
    c, low = cho_factor(K + sn2 * np.eye(n), lower=True)
    alpha = cho_solve((c, low), yt)
    L = np.tril(c)
    scale = sd_y / sd_x                                  # d f / d x_k = (sd_y / sd_x_k) d f~ / d z_k
    mean, cov = np.zeros((n, d)), np.zeros((n, d, d))
    for s in range(0, n, batch):
        idx = np.arange(s, min(s + batch, n))
        V = K[:, idx, None] * lam[None, None, :] * (Z[:, None, :] - Z[idx][None, :, :])   # (n, b, d)
        mean[idx] = np.einsum("jbk,j->bk", V, alpha) * scale
        W = solve_triangular(L, V.reshape(n, -1), lower=True).reshape(n, len(idx), d)
        C = s2 * np.diag(lam)[None] - np.einsum("jbk,jbl->bkl", W, W)
        cov[idx] = C * scale[None, :, None] * scale[None, None, :]
    return mean, cov


def function_values_gp(X, y, out_dir, tag):
    """Fit a GP to the function values only (JetGP DEGP, n_order=0, the study's JADE budget) and
    return the posterior mean and covariance of the gradient at each training point (cached)."""
    path = os.path.join(out_dir, f"fvgp_{tag}.npz")
    if os.path.exists(path):
        z = np.load(path)
        return z["mean"], z["cov"]
    n, d = X.shape
    model = degp(X, [y.reshape(-1, 1)], n_order=0, n_bases=d, der_indices=[], derivative_locations=[],
                 normalize=True, kernel="SE", kernel_type="anisotropic")
    params = model.optimize_hyperparameters(**JADE)
    mean, cov = gradient_posterior(X, y, params)
    np.savez(path, mean=mean, cov=cov, params=params)
    return mean, cov


def directions(strategy, X, y, G, q, rng, out_dir, tag):
    """The q rays at each point, as a list of q arrays (N, d)."""
    n, d = X.shape
    if strategy == "random":
        return [unit_rows(rng, n, d) for _ in range(q)]
    if strategy == "gradient":
        return [G / np.linalg.norm(G, axis=1, keepdims=True)] + [unit_rows(rng, n, d) for _ in range(q - 1)]
    mean, cov = function_values_gp(X, y, out_dir, tag)
    if strategy == "predicted":
        return [mean / np.linalg.norm(mean, axis=1, keepdims=True)] + [unit_rows(rng, n, d) for _ in range(q - 1)]
    if strategy == "variance":
        w, V = np.linalg.eigh(cov)                      # ascending eigenvalues, per point
        return [V[:, :, -1 - j] for j in range(q)]
    raise ValueError(f"strategy must be one of {STRATEGIES}, got {strategy!r}")


def main():
    fname, n, seed, strategy = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    q = int(sys.argv[5]) if len(sys.argv) > 5 else 2
    out_dir = sys.argv[6] if len(sys.argv) > 6 else "."
    f, grad_f, d = FUNCTIONS[fname]
    X = LatinHypercube(d=d, seed=seed).random(n=n)
    y, G = f(X), grad_f(X)
    rng = np.random.default_rng([seed, q, STRATEGIES.index(strategy)])
    rays = directions(strategy, X, y, G, q, rng, out_dir, f"{fname}_{n}_{seed}")
    vals = [np.sum(G * R, axis=1) for R in rays]
    y_list = [y.reshape(-1, 1)] + [v.reshape(-1, 1) for v in vals]
    der = [[[[j + 1, 1]] for j in range(q)]]
    grads = np.column_stack(vals)
    S_true = np.mean(G ** 2, axis=0)
    m = n // POINTS_PER_GROUP
    Xt, yt = generate_test_data(f, N_TEST, d, seed=99)
    for part in PARTITIONS:
        kw = dict(n_order=1, m=m, submodel_type="gddegp", rays_list=[R.T for R in rays], der_indices=der)
        if part == "oracle":
            kw["partition"] = lambda X_, g_, m_: balanced_kmeans_indices(X_, g_, m_, sensitivity=S_true)
        else:
            kw["partition_scaling"] = part
        t0 = time.perf_counter()
        model = sdegp(X, y_list, **kw)
        t_build = time.perf_counter() - t0
        t0 = time.perf_counter()
        params = model.optimize_hyperparameters(**JADE)
        t_train = time.perf_counter() - t0
        pred = model.predict(Xt, params)
        pred = np.asarray(pred[0] if isinstance(pred, tuple) else pred).reshape(-1)[:len(yt)]
        S = S_true if part == "oracle" else model.partition_sensitivity
        print(json.dumps(dict(
            function=fname, n_train=n, seed=seed, strategy=strategy, q=q, partition=part, m=m,
            build_time=t_build, train_time=t_train, nrmse=compute_metrics(yt, pred)["nrmse"],
            S=None if S is None else [float(v) for v in S], S_true=[float(v) for v in S_true],
            params=[float(v) for v in params])), flush=True)
        del model


if __name__ == "__main__":
    main()
