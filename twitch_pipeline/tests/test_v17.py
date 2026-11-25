import numpy as np

from bns.final_validation import (
    continuous_oracle_lambda,
    cov_eb_adaptive_lambda,
    error_metrics,
    paired_bootstrap_compare,
)


def test_continuous_oracle_lambda_interior():
    e = np.array([1.0, 1.0, -1.0, -1.0])
    c = np.array([-2.0, -2.0, 0.0, 0.0])
    # A=-1, B=2 -> lambda*=0.5
    assert np.isclose(continuous_oracle_lambda(e, c), 0.5)


def test_continuous_oracle_lambda_boundaries():
    assert continuous_oracle_lambda(np.ones(5), np.ones(5)) == 0.0
    assert continuous_oracle_lambda(np.ones(5), -0.5 * np.ones(5)) == 1.0


def test_error_metrics_exact():
    e = np.array([-1.0, 1.0])
    m = error_metrics(e)
    assert np.isclose(m["rmse"], 1.0)
    assert np.isclose(m["bias"], 0.0)
    assert np.isclose(m["mae"], 1.0)


def test_paired_bootstrap_detects_strict_improvement_and_is_reproducible():
    ref = np.linspace(-2.0, 2.0, 30)
    method = 0.5 * ref
    a = paired_bootstrap_compare(method, ref, reps=200, seed=17)
    b = paired_bootstrap_compare(method, ref, reps=200, seed=17)
    assert a == b
    assert a["paired_rmse_diff"] < 0
    assert a["paired_rmse_diff_ci_high"] < 0
    assert a["bootstrap_prob_rmse_improvement"] > 0.99


def test_cov_eb_adaptive_lambda_bounds_and_diagnostics():
    rng = np.random.default_rng(17)
    labels = np.repeat(np.arange(8), 20)
    p = rng.normal(loc=1.0, scale=0.2, size=len(labels))
    c = -0.15 * p + rng.normal(scale=0.1, size=len(labels))
    lam, diag = cov_eb_adaptive_lambda(p, c, labels)
    assert 0.0 <= lam <= 1.0
    assert diag["adaptive_B_hat"] > 0
    assert diag["adaptive_cluster_count"] == 8


def test_oracle_bootstrap_refits_lambda():
    from bns.final_validation import oracle_bootstrap_compare
    e = np.array([1.0, 0.8, 1.2, -0.2, -0.1, 0.0] * 5)
    c = np.array([-1.0, -0.9, -1.1, 0.2, 0.1, 0.0] * 5)
    out = oracle_bootstrap_compare(e, c, reps=100, seed=7)
    assert out["oracle_lambda_refit_in_bootstrap"] == 1
    assert 0.0 <= out["oracle_lambda_point"] <= 1.0
    assert out["paired_mse_diff"] <= 1e-12


def test_adaptive_vs_oracle_bootstrap_runs():
    from bns.final_validation import adaptive_vs_oracle_bootstrap
    e = np.linspace(-1.0, 1.0, 30)
    c = -0.5 * e + 0.1
    a = e + 0.25 * c
    out = adaptive_vs_oracle_bootstrap(a, e, c, reps=100, seed=8)
    assert out["oracle_lambda_refit_in_bootstrap"] == 1
    assert np.isfinite(out["paired_rmse_diff"])
