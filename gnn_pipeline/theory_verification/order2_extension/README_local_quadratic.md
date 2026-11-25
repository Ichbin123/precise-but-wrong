# Local-Quadratic Extension

This directory implements and tests an order-2 local-polynomial smoother used in the oracle mechanism study.

## Files

- `local_polynomial.py` - local-constant, local-linear, and local-quadratic aggregation with common diagnostics and output fields.
- `test_local_quadratic.py` - NumPy-only algebra checks for order-1 equivalence, quadratic reproduction, and conditioning diagnostics.
- `oracle_localpoly_experiment.py` - self-contained oracle study for LC, LL, LQ, prediction-CV, and covariance sensitivity.
- `bandwidth_selectors.py` - bandwidth-selection utilities.

## Algebra check

```bash
python test_local_quadratic.py
```

The test verifies that the general order-1 routine matches the dedicated local-linear implementation to numerical precision, that order 2 reproduces quadratic residual structure, and that conditioning diagnostics are reported.

## Oracle experiment

```bash
python oracle_localpoly_experiment.py --reps 200 --seed 42
```

Outputs include:

- `oracle_localpoly_results.csv`
- `oracle_hac_sensitivity.csv`
- `oracle_cv_diagnostics.csv`
- compact and extended LaTeX tables

The experiment compares resolution and stability across smoother orders. For affine response, LL and LQ remove the large-bandwidth LC attenuation, while LL is the minimal sufficient order. For curved response, LQ can remove bias that LL retains. The prediction-CV and covariance calculations are reported as diagnostics rather than universal inference guarantees.
