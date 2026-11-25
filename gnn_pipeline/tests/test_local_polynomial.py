import math

import numpy as np
import torch

from src.estimators.local_polynomial import aggregate_arm


def _t(x):
    return torch.tensor(np.asarray(x, dtype=np.float32)).reshape(1, -1)


def test_local_linear_recovers_intercept_under_asymmetric_support():
    # Residual is exactly 2 + 3u.  Asymmetric u makes local-constant biased,
    # while local-linear must recover the intercept 2.
    u = np.array([-0.2, 0.0, 0.3, 0.7, 1.1])
    q = np.array([1.0, 2.0, 3.0, 2.0, 1.0])
    e = 2.0 + 3.0 * u
    mu = np.full_like(u, 5.0)
    r = q * e

    lc = aggregate_arm(_t(mu), _t(r), _t(q), _t(u), smoother="local_constant")
    ll = aggregate_arm(_t(mu), _t(r), _t(q), _t(u), smoother="local_linear")

    assert not math.isclose(lc["dr"], 7.0, rel_tol=0, abs_tol=1e-3)
    assert math.isclose(ll["dr"], 7.0, rel_tol=0, abs_tol=1e-6)
    assert math.isclose(ll["ll_slope"], 3.0, rel_tol=0, abs_tol=1e-6)
    assert ll["ll_fallback"] is False


def test_local_linear_falls_back_when_design_is_singular():
    u = np.zeros(5)
    q = np.ones(5)
    mu = np.ones(5)
    r = q * 0.25
    ll = aggregate_arm(_t(mu), _t(r), _t(q), _t(u), smoother="local_linear", condition_max=1e6)
    assert ll["ll_fallback"] is True
    assert math.isclose(ll["dr"], 1.25, rel_tol=0, abs_tol=1e-6)
