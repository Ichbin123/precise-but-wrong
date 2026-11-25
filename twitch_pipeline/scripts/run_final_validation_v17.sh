#!/usr/bin/env bash
set -euo pipefail

SEEDS="${1:-50}"
RAW="results/final_validation_audit_v17_${SEEDS}seed.csv"
SUMMARY="results/final_validation_summary_v17_${SEEDS}seed.csv"
PAIRED="results/final_validation_paired_v17_${SEEDS}seed.csv"
GEOM="results/final_validation_geometry_v17_${SEEDS}seed.csv"
MACRO="results/final_validation_macro_v17_${SEEDS}seed.csv"
CHECKS="results/final_validation_checks_v17_${SEEDS}seed.csv"
FIGS="results/figures_v17_${SEEDS}seed"

PYTHONPATH=src python src/run_final_validation.py \
  --data-root data/raw/twitch \
  --domains DE EN ES FR PT RU \
  --scaler-domains DE EN ES FR PT RU \
  --seeds "$SEEDS" \
  --rhos 1 3 6 \
  --ego-treatment 1 \
  --g-low 0.30 \
  --g-high 0.70 \
  --bandwidth 0.12 \
  --folds 2 \
  --louvain-resolution 2.0 \
  --causal-weight-clip 80 \
  --output "$RAW" \
  --fail-fast

PYTHONPATH=src python src/diagnose_final_validation.py \
  --input "$RAW" \
  --summary-output "$SUMMARY" \
  --paired-output "$PAIRED" \
  --geometry-output "$GEOM" \
  --macro-output "$MACRO" \
  --checks-output "$CHECKS" \
  --bootstrap-reps 2000

PYTHONPATH=src python src/plot_final_validation.py \
  --summary "$SUMMARY" \
  --geometry "$GEOM" \
  --paired "$PAIRED" \
  --outdir "$FIGS"

echo "v17 final validation complete"
echo "  $RAW"
echo "  $SUMMARY"
echo "  $PAIRED"
echo "  $GEOM"
echo "  $MACRO"
echo "  $CHECKS"
echo "  $FIGS"
