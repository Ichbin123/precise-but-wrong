"""
End-to-end tests for the MIMIC-IV loader using fake fixtures.

Verifies:
  - build_cohort returns sane filter results
  - build_ward_graph_per_step produces N×N graphs with correct dimensions
  - extract_antibiotic_treatment matches only broad-spectrum drugs
  - extract_covariates produces standardized (T, N, 10) tensor
  - extract_hai_outcome filters skin flora and < 48h cultures
  - load_mimic_panel produces a SyntheticPanel that the rest of the pipeline
    (baselines + DR-DGNN trainer) can consume

Run from project root:
    pytest tests/test_mimic_loader.py -v
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from oa_drdgnn.data.mimic_loader import (
    BROAD_SPECTRUM_RE,
    FEATURE_COLS,
    SKIN_FLORA_PATTERNS,
    build_cohort,
    build_ward_graph_per_step,
    extract_antibiotic_treatment,
    extract_covariates,
    extract_hai_outcome,
    load_mimic_panel,
)
from tests.mimic_fixtures import build_fake_mimic


@pytest.fixture(scope="module")
def fake_mimic(tmp_path_factory):
    """Build the fake MIMIC tree once per test module."""
    out_dir = tmp_path_factory.mktemp("fake-mimic")
    return build_fake_mimic(
        n_patients=60, n_days=10, seed=42, out_dir=str(out_dir / "mimic-iv-3.1"),
    )


# ----- Constants -----

def test_broad_spectrum_regex_matches():
    yes = ["Vancomycin", "Piperacillin-Tazobactam", "Meropenem 1g IV",
           "ceftriaxone sodium", "LEVOFLOXACIN"]
    no  = ["Acetaminophen", "Aspirin EC", "Insulin glargine", "Penicillin G"]
    for d in yes:
        assert BROAD_SPECTRUM_RE.search(d) is not None, f"should match: {d!r}"
    for d in no:
        assert BROAD_SPECTRUM_RE.search(d) is None, f"should NOT match: {d!r}"


def test_skin_flora_regex_filters_contaminants():
    contaminants = ["COAG NEG STAPH", "DIPHTHEROIDS", "BACILLUS sp",
                    "CORYNEBACTERIUM"]
    pathogens = ["ESCHERICHIA COLI", "PSEUDOMONAS AERUGINOSA",
                 "CLOSTRIDIUM DIFFICILE", "STAPHYLOCOCCUS AUREUS"]
    for o in contaminants:
        assert SKIN_FLORA_PATTERNS.search(o) is not None, f"should match: {o!r}"
    for o in pathogens:
        assert SKIN_FLORA_PATTERNS.search(o) is None, f"should NOT match: {o!r}"


# ----- Component-level tests -----

def test_build_cohort(fake_mimic):
    cfg = {"min_los_hours": 24, "max_cohort_size": 100, "seed": 0}
    cohort = build_cohort(fake_mimic, cfg)
    assert {"hadm_id", "icu_intime", "icu_outtime", "age", "los_hours", "node_id"} <= set(cohort.columns)
    assert (cohort["age"] >= 18).all()
    assert (cohort["los_hours"] >= 24).all()
    assert cohort["node_id"].is_monotonic_increasing
    assert cohort["node_id"].iloc[0] == 0
    assert cohort["node_id"].iloc[-1] == len(cohort) - 1


def test_ward_graph(fake_mimic):
    cfg = {"min_los_hours": 24, "max_cohort_size": 60, "seed": 0}
    cohort = build_cohort(fake_mimic, cfg)
    transfers = pd.read_csv(
        os.path.join(fake_mimic, "hosp", "transfers.csv.gz"),
        parse_dates=["intime", "outtime"],
    )
    graphs = build_ward_graph_per_step(transfers, cohort, time_unit="day", max_timesteps=8)
    assert len(graphs) == 8
    for G in graphs:
        assert G.number_of_nodes() == len(cohort)
        # No self-loops
        assert nx.number_of_selfloops(G) == 0
    # Some timesteps should have edges (4 careunits + ~60 patients => co-locations)
    total_edges = sum(G.number_of_edges() for G in graphs)
    assert total_edges > 0


def test_antibiotic_extraction(fake_mimic):
    cfg = {"min_los_hours": 24, "max_cohort_size": 60, "seed": 0}
    cohort = build_cohort(fake_mimic, cfg)
    rx = pd.read_csv(
        os.path.join(fake_mimic, "hosp", "prescriptions.csv.gz"),
        parse_dates=["starttime", "stoptime"],
    )
    A = extract_antibiotic_treatment(rx, cohort, max_timesteps=8)
    assert A.shape == (8, len(cohort))
    assert A.dtype == np.float32
    assert set(np.unique(A.flatten()).tolist()) <= {0.0, 1.0}
    # Should have some non-zero entries (broad-spectrum drugs are in the pool)
    assert A.sum() > 0


def test_covariate_extraction(fake_mimic):
    cfg = {"min_los_hours": 24, "max_cohort_size": 60, "seed": 0}
    cohort = build_cohort(fake_mimic, cfg)
    chart_path = os.path.join(fake_mimic, "icu", "chartevents.csv.gz")
    lab_path   = os.path.join(fake_mimic, "hosp", "labevents.csv.gz")
    X, feats = extract_covariates(chart_path, lab_path, cohort, max_timesteps=8)
    assert X.shape == (8, len(cohort), 10)
    assert feats == FEATURE_COLS
    assert not np.isnan(X).any(), "all NaNs should be imputed"
    # Each column should be approximately z-scored
    for f in range(X.shape[2]):
        sl = X[:, :, f]
        assert abs(sl.mean()) < 1e-3, f"mean of feature {feats[f]} not 0: {sl.mean()}"
        assert abs(sl.std() - 1.0) < 2e-2, f"std of feature {feats[f]} not 1: {sl.std()}"


def test_hai_outcome(fake_mimic):
    cfg = {"min_los_hours": 24, "max_cohort_size": 60, "seed": 0}
    cohort = build_cohort(fake_mimic, cfg)
    micro = pd.read_csv(os.path.join(fake_mimic, "hosp", "microbiologyevents.csv.gz"))
    adm   = pd.read_csv(os.path.join(fake_mimic, "hosp", "admissions.csv.gz"),
                        parse_dates=["admittime"])
    Y = extract_hai_outcome(micro, adm, cohort, max_timesteps=8, horizon=7)
    assert Y.shape == (8, len(cohort))
    assert Y.dtype == np.float32
    assert set(np.unique(Y.flatten()).tolist()) <= {0.0, 1.0}
    # ~30% of patients had positive cultures, but skin flora should be filtered
    assert 0.0 < Y.sum() / Y.size < 0.6


# ----- End-to-end: load_mimic_panel -----

def test_load_mimic_panel_simulated(fake_mimic):
    cfg = {
        "mimic_path": fake_mimic,
        "min_los_hours": 24,
        "max_cohort_size": 60,
        "seed": 0,
        "time_unit": "day",
        "max_timesteps": 8,
        "outcome_horizon": 5,
        "beta_treat": 0.8,
        "beta_spillover": 0.6,
        "beta_covariate": 0.5,
        "cache_path": "",
    }
    panel = load_mimic_panel(cfg, simulate_outcome=True)
    assert isinstance(panel.X, torch.Tensor)
    assert panel.X.shape == (8, panel.n_nodes, 10)
    assert panel.A.shape == (8, panel.n_nodes)
    assert panel.g.shape == (8, panel.n_nodes)
    assert panel.Y.shape == (8, panel.n_nodes)
    assert panel.mask.shape == (8, panel.n_nodes)
    assert len(panel.edge_idx) == 8
    # Ground truth should be present
    assert "DATE" in panel.ground_truth
    assert "TATE" in panel.ground_truth
    assert 0.75 in panel.ground_truth["DATE"]
    # All-real values, finite
    assert torch.isfinite(panel.X).all()
    # g ∈ [0, 1] since it's a mean of {0,1}
    assert (panel.g >= 0).all() and (panel.g <= 1).all()


def test_load_mimic_panel_real(fake_mimic):
    cfg = {
        "mimic_path": fake_mimic,
        "min_los_hours": 24,
        "max_cohort_size": 60,
        "seed": 0,
        "time_unit": "day",
        "max_timesteps": 8,
        "outcome_horizon": 5,
        "beta_treat": 0.8,
        "beta_spillover": 0.6,
        "beta_covariate": 0.5,
        "cache_path": "",
    }
    # Force a fresh build (tests are run in random order)
    panel = load_mimic_panel(cfg, simulate_outcome=False)
    assert panel.ground_truth == {}, "real-outcome mode has no oracle"
    assert panel.Y.shape == (8, panel.n_nodes)


# ----- Integration: feed a panel into the rest of the pipeline -----

def test_pipeline_consumes_panel(fake_mimic):
    """
    Make sure the panel from MIMIC actually plugs into our existing baselines
    and DR-DGNN trainer (with a tiny config).
    """
    from oa_drdgnn.estimators.baselines import run_baselines
    from oa_drdgnn.estimators.dr_estimator import run_dr_dgnn

    cfg = {
        "experiment": {"seed": 0, "device": "cpu", "output_dir": "./outputs"},
        "data": {
            "mimic_path": fake_mimic,
            "min_los_hours": 24,
            "max_cohort_size": 60,
            "seed": 0,
            "time_unit": "day",
            "max_timesteps": 8,
            "outcome_horizon": 5,
            "beta_treat": 0.8,
            "beta_spillover": 0.6,
            "beta_covariate": 0.5,
            "cache_path": "",
        },
        "model": {"hidden_dim": 16, "n_gnn_layers": 2,
                  "gnn_type": "gcn", "temporal_type": "gru", "dropout": 0.1},
        "train": {"n_folds": 2, "epochs": 2, "batch_size": 64,
                  "lr": 1e-3, "weight_decay": 1e-5, "early_stop_patience": 10},
        "estimator": {"estimands": ["DATE", "SATE", "TATE"],
                      "exposure_levels": [0.0, 0.5, 0.75],
                      "trim_eps": 0.05, "conformal_alpha": 0.1, "bootstrap_reps": 50},
    }
    panel = load_mimic_panel(cfg["data"], simulate_outcome=True)

    # 1. Baselines should run (each returns a dict with DATE/SATE/TATE as scalars)
    bl = run_baselines(panel, ["naive_dr", "static_graph_dr", "logistic_regression"], n_bootstrap=3)
    for name, res in bl.items():
        assert "DATE" in res, f"{name} missing DATE"
        assert np.isfinite(res["DATE"]), f"{name} returned non-finite DATE: {res['DATE']}"

    # 2. DR-DGNN smoke test is optional because it can be slow on CPU-only CI.
    if os.environ.get("RUN_SLOW_TESTS") != "1":
        pytest.skip("set RUN_SLOW_TESTS=1 to run the full DR-DGNN smoke test")
    est = run_dr_dgnn(panel, cfg)
    assert hasattr(est, "DATE") and hasattr(est, "TATE")
    assert isinstance(est.DATE, dict)
    for g_level, stats in est.DATE.items():
        assert "dr" in stats, f"DATE[{g_level}] missing 'dr': {stats}"
        assert np.isfinite(stats["dr"]), f"DATE[{g_level}] non-finite: {stats['dr']}"
    assert isinstance(est.TATE, dict) and "dr" in est.TATE
    assert np.isfinite(est.TATE["dr"])
