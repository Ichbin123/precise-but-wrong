#!/usr/bin/env bash
# Supplementary rebuttal experiments on the six Twitch graphs. Run from twitch_pipeline/.
#   bash scripts/run_rebuttal_experiments.sh e1|e2|e3|e5|all [SEEDS]
# e1  TA-HT path and weight mass up to h = 10 (Proposition 1(vi))                    default 10 seeds, eta = 1
# e2  median-over-splits, graph-HAC and selection-aware SEs (coverage)               default 50 seeds, eta = 1, 3, 6
# e3  rerun + outcome-free Taylor-bound columns (bias-aware intervals, max-MSE rule)  default 50 seeds, eta = 1, 3, 6
# e5  cubic-response stress test, a3 = 0.5, 1, 2, with Taylor columns                default 20 seeds, eta = 1, 6
# Outputs go to results/rebuttal_experiments/. Nothing archived is overwritten.
set -euo pipefail
WHAT="${1:-all}"
SEEDS="${2:-}"
PY="${PY:-python}"
OUT=results/rebuttal_experiments
mkdir -p "$OUT"
COMMON=(--data-root data/raw/twitch --domains DE EN ES FR PT RU --scaler-domains DE EN ES FR PT RU
        --ego-treatment 1 --g-low 0.30 --g-high 0.70 --folds 2 --louvain-resolution 2.0
        --causal-weight-clip 80 --fail-fast)
GRID=(--bandwidths 0.05 0.08 0.12 0.20 0.30)
export PYTHONPATH=src

e1() {
  $PY src/run_anchoring_resolution.py "${COMMON[@]}" --include-ta-ht --seeds "${SEEDS:-10}" --etas 1 \
      --bandwidths 0.05 0.08 0.12 0.20 0.30 0.5 1 2 5 10 \
      --output "$OUT/e1_large_h_raw.csv" --selection-output "$OUT/e1_large_h_selection.csv"
  $PY src/analyze_taht.py "$OUT/e1_large_h_raw.csv" --out "$OUT/e1_analysis"
}
e2() {
  # two halves keep each process short; summarize_rebuttal_experiments.py reads both
  $PY src/run_inference_experiment.py --data-root data/raw/twitch --domains DE EN ES --seeds "${SEEDS:-50}" --etas 1 3 6 \
      --splits 5 --boot 300 --output "$OUT/e2_inference_A.csv"
  $PY src/run_inference_experiment.py --data-root data/raw/twitch --domains FR PT RU --seeds "${SEEDS:-50}" --etas 1 3 6 \
      --splits 5 --boot 300 --output "$OUT/e2_inference_B.csv"
}
e3() {
  $PY src/run_rebuttal_experiment.py --taylor "${COMMON[@]}" --include-ta-ht --seeds "${SEEDS:-50}" --etas 1 3 6 \
      "${GRID[@]}" --output "$OUT/e3_taylor_raw.csv" --selection-output "$OUT/e3_taylor_selection.csv"
  $PY src/analyze_taylor.py "$OUT/e3_taylor_raw.csv" --out "$OUT/e3_analysis"
}
e5() {
  for A3 in 0.5 1 2; do
    $PY src/run_rebuttal_experiment.py --taylor --cubic "$A3" "${COMMON[@]}" --seeds "${SEEDS:-20}" --etas 1 6 \
        "${GRID[@]}" --output "$OUT/e5_cubic${A3}_raw.csv" --selection-output "$OUT/e5_cubic${A3}_selection.csv"
    $PY src/analyze_taylor.py "$OUT/e5_cubic${A3}_raw.csv" --cubic "$A3" --out "$OUT/e5_cubic${A3}_analysis"
  done
}
case "$WHAT" in
  e1) e1 ;; e2) e2 ;; e3) e3 ;; e5) e5 ;;
  all) e1; e3; e5; e2; PYTHONPATH=src $PY src/summarize_rebuttal_experiments.py ;;
  *) echo "usage: $0 e1|e2|e3|e5|all [SEEDS]"; exit 2 ;;
esac
