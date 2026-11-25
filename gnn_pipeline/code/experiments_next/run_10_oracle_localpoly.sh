#!/usr/bin/env bash
# Cheap finite-sample oracle LC-vs-LL benchmark on all three graph regimes.
# Place run_oracle_localpoly.py under code/scripts/ first.
set -euo pipefail
cd "$(dirname "$0")/../code"

SEEDS=${SEEDS:-42-61}
BWS=${BWS:-0.02,0.05,0.10,0.20,0.30}
OUT=${OUT:-outputs/oracle_localpoly}
mkdir -p "$OUT"

python scripts/run_oracle_localpoly.py \
  --config configs/calib_base.yaml --label er_dense \
  --edge-prob 0.08 --beta-spillover 0.9 \
  --seeds "$SEEDS" --bandwidths "$BWS" --orders 0,1 \
  --out "$OUT/er_dense.csv"

python scripts/run_oracle_localpoly.py \
  --config configs/calib_dgp2_scalefree.yaml --label ba_scalefree \
  --beta-spillover 0.9 \
  --seeds "$SEEDS" --bandwidths "$BWS" --orders 0,1 \
  --out "$OUT/ba_scalefree.csv"

python scripts/run_oracle_localpoly.py \
  --config configs/calib_base.yaml --label er_sparse \
  --edge-prob 0.01 --beta-spillover 0.9 \
  --seeds "$SEEDS" --bandwidths "$BWS" --orders 0,1 \
  --out "$OUT/er_sparse.csv"

OUT_ROOT="$OUT" python - <<'PY'
from pathlib import Path
import os, pandas as pd
root=Path(os.environ['OUT_ROOT'])
df=pd.concat([pd.read_csv(p) for p in root.glob('*.csv') if not p.name.endswith('_summary.csv')],ignore_index=True)
df.to_csv(root/'all_graphs_perseed.csv',index=False)
summary=(df.groupby(['graph','smoother','bandwidth'],as_index=False)
         .agg(n_seeds=('seed','nunique'),rho=('rho','mean'),
              recovery=('osate_a1_recovery','mean'),
              recovery_sd=('osate_a1_recovery','std'),
              abs_bias=('osate_a1_bias',lambda x:x.abs().mean()),
              fallback=('fallback_any','mean'),
              cond_max=('condition_number_max','max')))
summary.to_csv(root/'all_graphs_summary.csv',index=False)
print(summary.to_string(index=False))
PY
