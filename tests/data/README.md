# Benchmark results

Raw results from the benchmark scripts in `tests/`: one JSON file per method and test function,
one entry per run (NRMSE, RMSE, training and prediction time, N, seed). They back the Benchmarks
page of the documentation.

## What is here: the 2026-12 rerun

Everything was run on one laptop (AMD Ryzen 7 5800HS, 8 cores, 12 GB under WSL 2), one case at a time.

- **JetGP** (DEGP, DDEGP, GDDEGP, WDEGP, SDEGP): 2026-12-05, commit `a4ca0db`, NumPy 1.26.4 with
  OpenBLAS, static OTI modules rebuilt from that commit's `cmod_writer`. Trained with JADE, which JetGP no
  longer has: the scripts as they ran are at the tag `archive/optimizers`. The scripts here train
  with the default optimizer, so a rerun gives other training times.
- **GEKPLS** (SMT 2.10.1) and **GPyTorch** (1.13, PyTorch 2.2.2 with MKL): 2026-12-04/05.
- **GPyTorch on Morris, N = 200**: 2026-12-05/06, with `gpytorch/gpytorch_morris_batched.py`. Its
  posterior mean was predicted in batches of 200 test points to fit in 12 GB; these entries carry
  `"pred_mode": "mean_only_batched_200"`. Training and NRMSE are unaffected.

Protocol: 5 macroreplicates (LHS training designs, seeds 1000–1004), 2000 test points, one process
per run, 15 s pause between runs (see `bash_scripts/`). Each script appends to its file, and the
runners delete a file before regenerating it. Set `DATA_DIR=<folder>` to write results elsewhere.

## The paper's data

The results behind the SoftwareX paper (Sections 4.2–4.5), timed on the paper's Intel i7-10750H,
are at the tag `softwarex-2026-data`: browse that tag on GitHub, or restore them with
`git checkout softwarex-2026-data -- tests/data`. Their raw WDEGP results for N = 100 and 200 were
not kept; the ratios are in that tag's `benchmark_ratios_wdegp.csv`. Timings from the two machines
are not comparable.
