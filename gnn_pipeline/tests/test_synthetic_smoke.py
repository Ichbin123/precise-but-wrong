from pathlib import Path
import sys

CODE = Path(__file__).resolve().parents[1] / "code"
sys.path.insert(0, str(CODE))

from src.data.synthetic import generate_synthetic_panel  # noqa: E402


def test_small_synthetic_panel_runs_without_noise_std():
    cfg = {
        "graph_type": "erdos_renyi",
        "n_nodes": 40,
        "n_timesteps": 4,
        "edge_prob": 0.10,
        "rewire_prob": 0.05,
        "covariate_dim": 3,
        "outcome_horizon": 1,
        "beta_treat": 0.8,
        "beta_spillover": 0.9,
        "beta_covariate": 0.5,
    }
    panel = generate_synthetic_panel(cfg, seed=11)
    assert tuple(panel.X.shape) == (4, 40, 3)
    assert tuple(panel.A.shape) == (4, 40)
    assert tuple(panel.g.shape) == (4, 40)
    assert tuple(panel.Y.shape) == (4, 40)
    assert "noise_std" not in panel.config
