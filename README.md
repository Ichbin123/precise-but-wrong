# OA-DR-DGNN

**Overlap-adaptive doubly robust dynamic graph neural networks for causal effect estimation under time-varying network interference.**

OA-DR-DGNN estimates direct and policy-level treatment effects in longitudinal networked data. The method combines dynamic graph neural nuisance models, cross-fitted orthogonal/AIPW scores, and support-aware exposure-policy targets that avoid weak-overlap exposure contrasts.

## Workflow

![OA-DR-DGNN workflow](figures/method_overview.png)

The pipeline has three main stages:

1. Build a longitudinal panel with treatments, outcomes, time-varying graphs, and neighbor-exposure mappings.
2. Learn outcome and assignment nuisance models with a spatio-temporal graph encoder and cross-fitting.
3. Estimate DATE, TATE, and overlap-adaptive OP-TATE with doubly robust scores, then validate using semi-synthetic recovery and locked-policy placebo tests.

## Support-aware policy targets

![Support-aware exposure-policy targets](figures/support_aware_policy.png)

Instead of reporting unsupported pointwise spillover contrasts, OA-DR-DGNN defines local exposure shifts and clips them to empirical overlap support. Spillover-only OSATE/SATE contrasts are treated as diagnostics when overlap or placebo behavior is unstable.

## Repository layout

```text
configs/          YAML experiment configurations
scripts/          experiment runners and table/figure scripts
src/oa_drdgnn/    package source code
tests/            synthetic and fake-MIMIC tests
docs/             data, anonymization, and GitHub notes
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

Run tests and anonymization checks:

```bash
pytest -q
python scripts/check_anonymity.py --root .
```

## Data

This repository does **not** redistribute MIMIC-IV or any patient-level data. Users must obtain credentialed access through PhysioNet and keep the raw data outside the repository.

Expected local layout:

```text
/path/to/mimic-iv-3.1/
├── hosp/
└── icu/
```

Check the local data tree:

```bash
python scripts/verify_mimic.py /path/to/mimic-iv-3.1 --max-cohort-size 5000
```

## Reproducing experiments

```bash
MIMIC_PATH=/path/to/mimic-iv-3.1 \
SEEDS=42,43,44,45,46 \
FIXED_COHORT_SEED=42 \
MAX_COHORT_SIZE=5000 \
bash scripts/run_all.sh
```

Generated outputs are written to `outputs/`, `tables/`, and `figures/`. These directories are ignored by Git.

## Manuscript status

Manuscript in preparation for conference submission.

## License

Apache License 2.0.
