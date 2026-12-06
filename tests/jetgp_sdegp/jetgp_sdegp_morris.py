"""
Benchmark: JetGP SDEGP on the Morris function (20D), for the SDEGP vs DEGP vs WDEGP comparison on the
Benchmarks docs page. Same protocol as jetgp_degp/jetgp_morris.py: LHS training designs
(seeds 1000-1004), 2000 test points (seed 99), SE anisotropic kernel, JADE (10 generations, pop 10,
local L-BFGS every 10). SDEGP partition: balanced k-means (default), m = n_train / points_per_group,
at least 3 (SDEGP's minimum).

Usage: python jetgp_sdegp_morris.py --single points_per_group n_train seed [rep]
"""
import os
import sys
import time
import json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmark_functions import morris, morris_gradient, generate_test_data, compute_metrics
from scipy.stats.qmc import LatinHypercube
from jetgp.sdegp.sdegp import sdegp

FUNCTION_NAME = "morris"
DIM = 20
N_TEST = 2000
KERNEL = "SE"
KERNEL_TYPE = "anisotropic"
TESTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get('DATA_DIR', os.path.join(TESTS_DIR, 'data'))


def run_single(points_per_group, n_train, seed):
    X_train = LatinHypercube(d=DIM, seed=seed).random(n=n_train)
    y_vals = morris(X_train)
    grads = morris_gradient(X_train)
    X_test, y_test = generate_test_data(morris, N_TEST, DIM, seed=99)
    m = max(3, n_train // points_per_group)   # SDEGP needs m >= 3: n = 20 at ~10 points per group uses m = 3

    model = sdegp(X_train, [y_vals] + [grads[:, k] for k in range(DIM)], n_order=1, m=m, kernel=KERNEL, kernel_type=KERNEL_TYPE,
                  partition="balanced_kmeans")
    t_start = time.perf_counter()
    params = model.optimize_hyperparameters(
        optimizer="jade", n_generations=10, local_opt_every=10, pop_size=10, debug=False)
    t_train = time.perf_counter() - t_start

    t_pred_start = time.perf_counter()
    y_pred = model.predict(X_test, params, calc_cov=False)
    t_pred = time.perf_counter() - t_pred_start
    if isinstance(y_pred, tuple):
        y_pred = y_pred[0]

    metrics = compute_metrics(y_test, np.ravel(y_pred))
    metrics.update(train_time=t_train, pred_time=t_pred, n_train=n_train, seed=seed, m=m,
                   points_per_group=points_per_group, partition="balanced_kmeans")
    return metrics


def single():
    points_per_group, n_train, seed = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    rep = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    outfile = os.path.join(DATA_DIR, f"results_sdegp_{FUNCTION_NAME}.json")
    print(f"  JetGP SDEGP — Morris — n_train={n_train}, points per group={points_per_group}, seed={seed}")
    result = run_single(points_per_group, n_train, seed)
    result['macroreplicate'] = rep
    print(f"    NRMSE:      {result['nrmse']:.6e}")
    print(f"    Train time: {result['train_time']:.2f}s")
    results = json.load(open(outfile)) if os.path.exists(outfile) else []
    results.append(result)
    with open(outfile, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"  Saved to {outfile} ({len(results)} total)")


if __name__ == "__main__":
    import jetgp
    print(f'  jetgp from {os.path.dirname(jetgp.__file__)}', flush=True)
    if len(sys.argv) > 1 and sys.argv[1] == '--single':
        single()
    else:
        sys.exit(__doc__)
