<p align="center">
  <img src="assets/banner.svg" alt="Precise but Wrong: Resolution and Magnitude of the Doubly Robust Correction in Network Spillover Estimation" width="100%">
</p>

# Precise but Wrong

**Resolution and Magnitude of the Doubly Robust Correction in Network Spillover Estimation**

[Quick start](#quick-start) · [Core results](#core-results) · [Experiment guide](docs/reproduction.md) · [MIT license](LICENSE)

This lightweight research repository retains the original estimators, the main experimental runners, and a compact set of aggregate results. It excludes the historical run archives, intermediate artifacts and external raw datasets. Core code is preserved rather than replaced by simplified estimators.

## Research question

Can a more precise doubly robust estimate be less accurate? For concentrated network exposures, a broad kernel window can erase the ability of a residual correction to resolve an exposure contrast, even as the conditional standard error shrinks.

The analysis distinguishes **resolution** (whether the two exposure levels remain distinguishable) from **magnitude** (whether the correction is worth its variability). The target holds own treatment fixed and compares two exposure levels. Relative bandwidth is measured by the kernel bandwidth divided by exposure standard deviation.

```mermaid
flowchart LR
    A[Specify contrast and fit nuisances] --> B[Design-based polynomial screen]
    B --> C[Outcome-dependent ICI selection]
    C --> D[Compare plug-in and one-step]
    D --> E[Assess correction magnitude]
```

The screening rule is a diagnostic for specified polynomial components, not a universal causal-bias or coverage guarantee. In the original degree-2 screen, quadratic candidates are admitted without testing higher-degree components; stricter alternatives are evaluated separately.

## Core results

### Resolution and curvature

![Dense-graph bias–precision inversion](assets/gnn-collapse.png)

Local-constant estimates can lose the contrast as relative bandwidth grows. Local-linear and higher-order fits have different resolution properties; unresolved curvature can alias into lower-order contrasts.

### Anchoring and normalization

![Wide-bandwidth experiment](assets/resolution-path.png)

Removing normalization alone does not remove finite-bandwidth target-anchoring bias. With fixed base weights and residuals, the unnormalized correction vanishes as bandwidth increases, while normalized target-dependent weights can have a nonzero global-reweighting limit.

### Selection and uncertainty

![Learned-nuisance selection comparison](assets/selection-comparison.png)

In the archived learned-nuisance experiment, design screening reduces pooled RMSE from 0.1840 to 0.0715 relative to unrestricted joint ICI; quadratic-only ICI is comparable at 0.0718. Oracle-propensity results favor the plug-in and OA-HT references.

![Inference sensitivity](assets/inference-sensitivity.png)

Alternative dependence and split handling improve empirical coverage but do not establish nominal 95% coverage. The multiplier re-applies ICI with fixed nuisance fits, candidate SEs and admission. These plots are regenerated from the retained aggregate summaries, not fresh Monte Carlo experiments.

## Quick start

Tested locally with Python 3.13.5. No downloaded data or GPU is required for the core checks.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-verified.txt
make verify
make figures
```

`make verify` runs the retained Twitch tests, two executable theory suites and a small synthetic smoke test. `make figures` rebuilds the four README result figures in `generated/figures/`. The smoke test is a software check, not scientific evidence.

For GNN tests, install PyTorch (CPU is sufficient) in addition to the main environment and run `make gnn-test`. For full GNN training, use the separate [historical GNN environment](gnn_pipeline/ENVIRONMENT.json) and [dependency lock](gnn_pipeline/requirements-lock.txt).

## Repository structure

```text
precise-but-wrong-lite/
├── twitch_pipeline/       # Anchoring, polynomial correction, ICI, inference
│   ├── src/bns/           # Original estimator and nuisance-model code
│   ├── src/               # Principal simulation and diagnostic runners
│   ├── scripts/           # Data download and main experiments
│   └── tests/             # Selected core unit tests
├── gnn_pipeline/          # Synthetic panels, GNN estimators, theory
│   ├── code/              # Oracle and paired LC/LL experiment runners
│   └── theory_verification/
├── real_data/             # Cai study build, anchoring and reallocation
├── outputs/               # Compact aggregate simulation summaries
├── results/real_data/     # Aggregate field-study results
├── assets/                # README figures and banner
├── scripts/               # Figure regeneration
├── docs/                  # Reproduction and verification notes
└── Makefile               # Quick checks and figure generation
```

## Experiment entry points

| Component | Code |
|:--|:--|
| Shared Twitch estimators and ICI | [`anchoring.py`](twitch_pipeline/src/bns/anchoring.py) |
| Anchoring × normalization × polynomial order | [`run_anchoring_resolution.py`](twitch_pipeline/src/run_anchoring_resolution.py) |
| Magnitude and cov-EB | [`run_final_validation.py`](twitch_pipeline/src/run_final_validation.py) |
| Inference sensitivity | [`run_inference_experiment.py`](twitch_pipeline/src/run_inference_experiment.py) |
| Guard sensitivity and fixed-order ICI | [`rebuttal_postprocess.py`](twitch_pipeline/src/rebuttal_postprocess.py), [`rebuttal_extra_baselines.py`](twitch_pipeline/src/rebuttal_extra_baselines.py) |
| Exact Gaussian resolution and aliasing checks | [`theory_verification/`](gnn_pipeline/theory_verification/) |
| GNN oracle / learned LC–LL experiments | [`experiments_next/`](gnn_pipeline/code/experiments_next/) |
| Field study | [`real_data/`](real_data/) |

See [reproduction.md](docs/reproduction.md) for commands, required datasets and experiment-specific limitations.

## Scope and reuse

The compact release preserves core experimental implementations and selected aggregate results. It is **not** the full paper-artifact archive: row-level simulation outputs, historical runs, archive-integrity utilities and the full paper table reconstruction pipeline are omitted. Original archived selection reconstruction requires the full release or newly generated row-level results. The matched oracle rerun and original oracle archive are distinct. No raw household, Twitch or credentialed health data are redistributed. MIMIC-IV is included only as an aggregate negative-audit case, not causal-effect evidence.

Code: [MIT](LICENSE). Author-created aggregate data and figures: [data license](DATA_LICENSE.md). Provider data remain subject to their original terms. See [verification notes](docs/verification.md).

For reuse, cite *Precise but Wrong: Resolution and Magnitude of the Doubly Robust Correction in Network Spillover Estimation*. Formal bibliographic metadata can be added when available. No publication or acceptance status is asserted here.
