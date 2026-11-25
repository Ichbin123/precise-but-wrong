#!/usr/bin/env bash
# Paired learned-DR local-constant vs local-linear experiment.
# Each graph/seed/bandwidth trains nuisance models ONCE and computes both
# smoother orders from the same cross-fitted predictions.
set -euo pipefail
cd "$(dirname "$0")/../code"

DEVICE=${DEVICE:-cuda}
GRAPHS=${GRAPHS:-"ba"}
SEEDS=${SEEDS:-"42 43 44 45 46"}
BWS=${BWS:-"0.05 0.20 0.30"}
BETA=${BETA:-0.9}
BOOTSTRAP_REPS=${BOOTSTRAP_REPS:-100}
OUT=${OUT:-outputs/learned_smoother_compare}
mkdir -p "$OUT"

for graph in $GRAPHS; do
  case "$graph" in
    ba)
      CONFIG="configs/calib_dgp2_scalefree.yaml"
      GRAPH_OVERRIDES=""
      ;;
    er_dense)
      CONFIG="configs/calib_base.yaml"
      GRAPH_OVERRIDES="data.edge_prob=0.08"
      ;;
    er_sparse)
      CONFIG="configs/calib_base.yaml"
      GRAPH_OVERRIDES="data.edge_prob=0.01"
      ;;
    *)
      echo "Unknown graph '$graph' (use ba, er_dense, er_sparse)" >&2
      exit 2
      ;;
  esac

  for bw in $BWS; do
    for seed in $SEEDS; do
      tag="${graph}_beta${BETA/./p}_bw${bw/./p}_s${seed}"
      csv="$OUT/learned_smoother_${tag}.csv"
      if [[ -s "$csv" ]]; then
        echo "[skip] $csv"
        continue
      fi
      echo "[learned-lc-ll] graph=$graph beta=$BETA bw=$bw seed=$seed"
      python scripts/run_learned_smoother_compare.py \
        --config "$CONFIG" \
        --graph "$graph" \
        --seed "$seed" \
        --tag "$tag" \
        --out-dir "$OUT" \
        --set experiment.device="$DEVICE" \
              data.beta_spillover="$BETA" \
              estimator.kernel_bandwidth="$bw" \
              estimator.bootstrap_reps="$BOOTSTRAP_REPS" \
              estimator.stabilized_dr.enabled=false \
              $GRAPH_OVERRIDES
    done
  done
done

python scripts/aggregate_learned_smoother_compare.py \
  --input "$OUT" \
  --out "$OUT/summary"

echo "Done: $OUT/summary/summary_by_policy.csv"
