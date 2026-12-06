#!/bin/bash
# Run JetGP SDEGP benchmarks on Morris 20D (per-replicate processes): balanced k-means partition with
# about 10 and about 5 points per group, for the SDEGP vs DEGP vs WDEGP comparison. DEGP and WDEGP
# come from run_jetgp_degp.sh and run_jetgp_wdegp.sh.
set -e

DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$DIR"

N_REPS=5

rm -f "data/results_sdegp_morris.json"
for G in 10 5; do
  for N in 20 100 200; do
    for REP in $(seq 1 $N_REPS); do
      SEED=$((999 + REP))
      echo "  SDEGP morris, ${G} points per group, n_train=$N, seed=$SEED, rep=$REP"
      python jetgp_sdegp/jetgp_sdegp_morris.py --single $G $N $SEED $REP
      sleep 15
    done
  done
done
