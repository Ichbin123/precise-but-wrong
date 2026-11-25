#!/usr/bin/env bash
# Resolution experiment on the six Twitch graphs (anchoring x order x bandwidth).
# Usage:
#   bash scripts/run_anchoring_resolution.sh [SEEDS] [PROPENSITY] [BASIS]
#   bash scripts/run_anchoring_resolution.sh 50                      # main run (oracle propensity, v17 basis)
#   bash scripts/run_anchoring_resolution.sh 20 learned spline       # robustness run
# Requires the SNAP Twitch data under data/raw/twitch (bash scripts/download_twitch.sh).
set -euo pipefail
SEEDS="${1:-50}"
PROP="${2:-oracle}"
BASIS="${3:-default}"
TAG=""
if [[ "$PROP" != "oracle" || "$BASIS" != "default" ]]; then TAG="_${PROP}_${BASIS}"; fi
RAW="results/anchoring_resolution_raw${TAG}_${SEEDS}seed.csv"
SEL="results/anchoring_resolution_selection${TAG}_${SEEDS}seed.csv"
PYTHONPATH=src python src/run_anchoring_resolution.py \
  --data-root data/raw/twitch \
  --domains DE EN ES FR PT RU --scaler-domains DE EN ES FR PT RU \
  --seeds "$SEEDS" --etas 1 3 6 --bandwidths 0.05 0.08 0.12 0.20 0.30 \
  --ego-treatment 1 --g-low 0.30 --g-high 0.70 --folds 2 \
  --louvain-resolution 2.0 --causal-weight-clip 80 \
  --propensity "$PROP" --outcome-basis "$BASIS" --qmax 2 --delta 0.2 \
  --output "$RAW" --selection-output "$SEL" --fail-fast
PYTHONPATH=src python src/summarize_anchoring_resolution.py \
  --input "$RAW" --selection "$SEL" \
  --v17 results/final_validation_audit_v17_50seed.csv \
  --outdir "results/anchoring_summary${TAG}" --tag "$TAG" \
  --paper-tables ../outputs/tables
echo "done: $RAW"
