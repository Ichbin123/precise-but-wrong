import numpy as np

from oa_drdgnn.data.overlap_policy import compute_overlap_policy_targets


def test_overlap_policy_targets_shapes_and_metadata():
    rng = np.random.default_rng(0)
    g = rng.uniform(0.1, 0.9, size=(5, 20)).astype(np.float32)
    mask = np.ones_like(g, dtype=np.float32)
    out = compute_overlap_policy_targets(g, mask, {
        "mode": "local_shift",
        "quantile_low": 0.2,
        "quantile_high": 0.8,
        "shift_delta": 0.2,
        "min_effective_delta": 0.03,
    })
    assert out.g_low.shape == g.shape
    assert out.g_high.shape == g.shape
    assert out.policy_mask.shape == g.shape
    assert out.policy_mask.sum() > 0
    assert out.metadata["support_high"] > out.metadata["support_low"]
    assert np.all(out.g_high[out.policy_mask] > out.g_low[out.policy_mask])
