#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   MIMIC_PATH=/path/to/mimic-iv-3.1 bash scripts/run_all.sh
# Optional overrides:
#   SEEDS=42,43,44,45,46 FIXED_COHORT_SEED=42 MAX_COHORT_SIZE=5000 bash scripts/run_all.sh

MIMIC_PATH="${MIMIC_PATH:-}"
SEEDS="${SEEDS:-42,43,44,45,46}"
FIXED_COHORT_SEED="${FIXED_COHORT_SEED:-42}"
MAX_COHORT_SIZE="${MAX_COHORT_SIZE:-5000}"

if [[ -z "${MIMIC_PATH}" ]]; then
  echo "ERROR: set MIMIC_PATH=/path/to/mimic-iv-3.1 before running."
  exit 2
fi

mkdir -p outputs tables figures

if [[ -d ".venv" ]]; then
  source .venv/bin/activate
fi

export PYTHONPATH="${PWD}/src:${PYTHONPATH:-}"

python --version

# Non-data schematic figure for README/paper overview.
python scripts/make_method_diagram.py --out figures/method_overview.png
python scripts/verify_mimic.py "${MIMIC_PATH}" --max-cohort-size "${MAX_COHORT_SIZE}"

echo "[1/8] M3 semi-synthetic experiments"
python scripts/run_semisynth.py \
  --config configs/semi_synthetic_m3.yaml \
  --simulate-outcome \
  --seeds "${SEEDS}" \
  --set data.data_root="${MIMIC_PATH}" \
        data.mimic_path="${MIMIC_PATH}"

echo "[2/8] M4 real-outcome experiments"
python scripts/run_semisynth.py \
  --config configs/semi_synthetic_m4.yaml \
  --real-outcome \
  --seeds "${SEEDS}" \
  --fixed-cohort-seed "${FIXED_COHORT_SEED}" \
  --save-policy-targets outputs/m4_policy_targets_seed${FIXED_COHORT_SEED}.pkl \
  --lock-policy-targets \
  --set data.data_root="${MIMIC_PATH}" \
        data.mimic_path="${MIMIC_PATH}" \
        data.max_cohort_size="${MAX_COHORT_SIZE}"

echo "[3/8] M4 locked-policy patient-permutation placebo"
python scripts/run_semisynth.py \
  --config configs/semi_synthetic_m4.yaml \
  --real-outcome \
  --placebo \
  --placebo-type patient_perm \
  --seeds "${SEEDS}" \
  --fixed-cohort-seed "${FIXED_COHORT_SEED}" \
  --load-policy-targets outputs/m4_policy_targets_seed${FIXED_COHORT_SEED}.pkl \
  --lock-policy-targets \
  --set data.data_root="${MIMIC_PATH}" \
        data.mimic_path="${MIMIC_PATH}" \
        data.max_cohort_size="${MAX_COHORT_SIZE}"

echo "[4/8] Aggregating results"
python scripts/aggregate_results.py \
  --inputs outputs/semisynth_M3_results_seed*.json \
  --out outputs/semisynth_M3_AGGREGATE.json

python scripts/aggregate_results.py \
  --inputs outputs/semisynth_M4_results_seed[0-9]*.json \
  --out outputs/semisynth_M4_AGGREGATE.json \
  --real

python scripts/aggregate_results.py \
  --inputs outputs/semisynth_M4_results_seed*_placebo.json \
  --out outputs/semisynth_M4_AGGREGATE_placebo.json \
  --real

echo "[5/8] Comparing M4 real vs placebo"
python scripts/compare_real_vs_placebo.py \
  --real outputs/semisynth_M4_AGGREGATE.json \
  --placebo outputs/semisynth_M4_AGGREGATE_placebo.json \
  --out outputs/m4_real_vs_placebo.json \
  --out-md tables/m4_real_vs_placebo.md

echo "[6/8] Generating final tables"
python scripts/make_final_tables.py \
  --m3 outputs/semisynth_M3_AGGREGATE.json \
  --m4 outputs/semisynth_M4_AGGREGATE.json \
  --comparison outputs/m4_real_vs_placebo.json \
  --out tables/final_main_tables.md

echo "[7/8] Generating paper figures"
python scripts/make_paper_figures.py \
  --m3-agg outputs/semisynth_M3_AGGREGATE.json \
  --m4-agg outputs/semisynth_M4_AGGREGATE.json \
  --m4-placebo outputs/semisynth_M4_AGGREGATE_placebo.json \
  --comparison outputs/m4_real_vs_placebo.json \
  --out-dir figures/

echo "[8/8] Checking submission readiness"
python scripts/check_submission_readiness.py \
  --m3 outputs/semisynth_M3_AGGREGATE.json \
  --m4 outputs/semisynth_M4_AGGREGATE.json \
  --comparison outputs/m4_real_vs_placebo.json \
  --out-json outputs/submission_readiness.json \
  --out-md tables/submission_readiness.md

echo "Done. Main outputs are under outputs/, tables/, and figures/."
