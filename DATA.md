# Data

This repository does **not** redistribute MIMIC-IV or any patient-level clinical data.

Users must obtain credentialed access to MIMIC-IV through PhysioNet and keep the raw data outside this repository.

## Expected local layout

The code expects a local MIMIC-IV v3.1 directory with `hosp/` and `icu/` subdirectories:

```text
/path/to/mimic-iv-3.1/
├── hosp/
└── icu/
```

## Check the local data tree

```bash
python scripts/verify_mimic.py /path/to/mimic-iv-3.1 --max-cohort-size 5000
```

## Run the full experiment pipeline

```bash
MIMIC_PATH=/path/to/mimic-iv-3.1 \
SEEDS=42,43,44,45,46 \
FIXED_COHORT_SEED=42 \
MAX_COHORT_SIZE=5000 \
bash scripts/run_all.sh
```

## What should not be committed

Generated outputs, caches, and processed patient-level files should remain local and are ignored by `.gitignore`.

Do **not** commit:

```text
mimic-iv*/
data/
outputs/
runs/
*.csv.gz
*.csv
*.parquet
*.pkl
*.pickle
*.pt
*.pth
.env
credentials.*
secrets.*
```

The public repository should contain only source code, configuration files, tests, documentation, and non-patient-level illustrative figures.
