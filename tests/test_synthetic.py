"""
Smoke tests — run with `pytest tests/test_synthetic.py -v` (or just python this file).
Confirms the full synthetic pipeline runs without errors on a tiny config.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import os
import pytest
import torch

from oa_drdgnn.data.synthetic import generate_synthetic_panel
from oa_drdgnn.data.exposure import exposure_mean
from oa_drdgnn.estimators.baselines import naive_dr, static_graph_dr, logistic_baseline


def _tiny_cfg():
    return dict(
        graph_type="erdos_renyi",
        n_nodes=80,
        n_timesteps=4,
        edge_prob=0.05,
        rewire_prob=0.1,
        covariate_dim=4,
        outcome_horizon=1,
        beta_treat=0.8,
        beta_spillover=0.6,
        beta_covariate=0.5,
        noise_std=0.5,
    )


def test_synthetic_panel_shapes():
    panel = generate_synthetic_panel(_tiny_cfg(), seed=0)
    assert panel.X.shape == (4, 80, 4)
    assert panel.A.shape == (4, 80)
    assert panel.g.shape == (4, 80)
    assert panel.Y.shape == (4, 80)
    assert len(panel.edge_idx) == 4
    assert "DATE" in panel.ground_truth


def test_exposure_mean_matches_panel_g():
    panel = generate_synthetic_panel(_tiny_cfg(), seed=0)
    g_t0 = exposure_mean(panel.A[0], panel.edge_idx[0])
    # Should match the panel's stored g (within float tolerance)
    assert torch.allclose(g_t0, panel.g[0], atol=1e-6)


def test_baselines_return_finite():
    panel = generate_synthetic_panel(_tiny_cfg(), seed=0)
    res_naive = naive_dr(panel, n_folds=3, n_bootstrap=3)
    res_static = static_graph_dr(panel, n_folds=3, n_bootstrap=3)
    res_lr = logistic_baseline(panel, n_bootstrap=3)
    for res in (res_naive, res_static, res_lr):
        assert "DATE" in res
        assert res["DATE"] == res["DATE"]  # not NaN
        assert res["se"] >= 0


def test_drdgnn_runs_one_fold():
    """Optional slow smoke test for the full DR-DGNN estimator."""
    if os.environ.get("RUN_SLOW_TESTS") != "1":
        pytest.skip("set RUN_SLOW_TESTS=1 to run the full DR-DGNN smoke test")
    small_cfg = _tiny_cfg()
    small_cfg["n_nodes"] = 30
    small_cfg["n_timesteps"] = 3
    panel = generate_synthetic_panel(small_cfg, seed=0)
    cfg = {
        "experiment": {"device": "cpu", "seed": 0},
        "model": {
            "hidden_dim": 16,
            "n_gnn_layers": 1,
            "gnn_type": "gcn",
            "temporal_type": "gru",
            "dropout": 0.0,
        },
        "train": {"n_folds": 2, "epochs": 2, "lr": 1e-3, "weight_decay": 0.0,
                  "early_stop_patience": 5, "prop_epochs": 2, "val_every": 1, "val_frac": 0.2},
        "estimator": {"exposure_levels": [0.0, 0.5, 0.75], "trim_eps": 0.05,
                      "conformal_alpha": 0.10, "bootstrap_reps": 3, "cluster_se": False},
    }
    from oa_drdgnn.estimators.dr_estimator import run_dr_dgnn
    est = run_dr_dgnn(panel, cfg)
    assert 0.0 in est.DATE
    assert 0.5 in est.DATE
    assert "dr" in est.DATE[0.5]


if __name__ == "__main__":
    test_synthetic_panel_shapes()
    print("✓ test_synthetic_panel_shapes")
    test_exposure_mean_matches_panel_g()
    print("✓ test_exposure_mean_matches_panel_g")
    test_baselines_return_finite()
    print("✓ test_baselines_return_finite")
    test_drdgnn_runs_one_fold()
    print("✓ test_drdgnn_runs_one_fold")
    print("\nAll smoke tests passed.")
