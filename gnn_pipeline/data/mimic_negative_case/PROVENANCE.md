# MIMIC-IV negative-case aggregates — provenance

These files back the numbers reported in the paper's Section 6 real-outcome
**negative case** (`mimic_negative_case.tex`). They are **aggregate statistics
only** — means over 5 matched seeds and network-level summaries — and contain
**no patient-level data, no identifiers, no row-level records**. They are safe to
release under the MIMIC-IV data-use agreement, which prohibits redistributing raw
data but permits aggregate results.

## Files
- `m4_negative_case_aggregates.csv` — per-estimand aggregates used in the paragraph:
  the DR estimate (= "real"), its g-computation component, their difference
  (sign reversal), mean SE, effective sample size and ESS fraction, and the
  patient-permutation / future-lag-1/2/3 / graph-randomized placebo values with
  their attenuation ratios (placebo / real).
- geometry (below) — the exposure-geometry summary at the analyzed bandwidth.

## Exposure geometry (from the exposure-geometry diagnostic; aggregate only)
| quantity | value |
|---|---|
| patient-time cells | 1,842,645 |
| mean degree | 5.26 |
| realized sd(g) | 0.3447 |
| predicted sd(g) (Eq. 9) | 0.3135 |
| rho at h = 0.30 | 0.8703 |

## How the paragraph's numbers map to the CSV
- "rho = 0.87 at h = .30" → geometry table.
- "DR ~ +0.06 to +0.11 versus g-computation ~ -0.06 to -0.08" → `dr_estimate`,
  `g_computation` columns (range across estimands).
- "endpoint effective-sample fractions fall to 0.04-0.06" → `ess_fraction`.
- "patient-permutation placebo small (0.01-0.10)" → `atten_patient_perm`.
- "future-treatment placebos 1.4-3.7x the real estimate" → `atten_future_lag1/2/3`
  (lag-1: 1.428-2.189; lag-3 up to 3.741 for POLICY_q25_q75_d20), so the stated
  1.4-3.7x is the min over lag-1 to the max over lag-3.
- "DATE g=.1 real 0.072 vs future-lag-1 placebo 0.136" → row `DATE_g0.1`,
  columns `real_estimate` and `placebo_future_lag1`.
- "graph-randomized placebo 0.8-1.5x the real estimate" → `atten_graph_randomized`.

## Reproduce the printed summary
```
python verify_negative_case.py
```

## Source
Derived from the author-only M4 real-outcome run (registered
`author_only_failed_validation`): `results/main/m4_dr_diagnostics.md`,
`m4_placebo_suite.md`, and the exposure-geometry diagnostic. Only the aggregate
values above are released here; the run itself is excluded because it fails its
own placebo and DR-consistency checks and supports no causal claim.
