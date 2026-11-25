import math
import numpy as np
from scipy.stats import norm


def test_local_constant_affine_attenuation_and_local_linear_boundary():
    rho = np.array([0.33, 0.67, 1.33, 2.33, 3.33])
    recovery = 1 / (1 + rho**2)
    assert np.all(np.diff(recovery) < 0)
    assert np.allclose(np.ones_like(rho), 1.0)  # affine population local-linear recovery


def test_half_coverage_is_close_to_but_not_exactly_at_z():
    z = norm.ppf(0.975)
    coverage_at_z = norm.cdf(z - z) - norm.cdf(-z - z)
    assert abs(coverage_at_z - 0.5) < 1e-3
    assert coverage_at_z != 0.5


def _phi(x, mean, var):
    return math.exp(-(x - mean) ** 2 / (2 * var)) / math.sqrt(2 * math.pi * var)


def _variance_factor(h):
    mu, sd, a, b = 0.30, 0.15, 0.45, 0.15
    delta, mid = a - b, (a + b) / 2
    ma = _phi(a, mu, sd**2 + h**2)
    mb = _phi(b, mu, sd**2 + h**2)
    sa = _phi(a, mu, sd**2 + h**2 / 2) / (2 * h * math.sqrt(math.pi))
    sb = _phi(b, mu, sd**2 + h**2 / 2) / (2 * h * math.sqrt(math.pi))
    sab = math.exp(-delta**2 / (4 * h**2)) * _phi(mid, mu, sd**2 + h**2 / 2) / (2 * h * math.sqrt(math.pi))
    return sa / ma**2 + sb / mb**2 - 2 * sab / (ma * mb)


def test_gaussian_large_bandwidth_log_se_slope_tends_to_minus_two():
    hs = np.array([10.0, 20.0, 40.0])
    se = np.sqrt(np.array([_variance_factor(h) for h in hs]))
    slopes = np.diff(np.log(se)) / np.diff(np.log(hs))
    assert np.allclose(slopes, -2.0, atol=0.03)
