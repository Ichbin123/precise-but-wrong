"""Fast checks for the supplementary rebuttal experiments (no SNAP data needed)."""
import numpy as np
import pytest

from bns import anchoring as A
from bns import dgp as D
import rebuttal_patches as X
from analyze_taylor import cv_alpha


def mock_nuisances():
    rng = np.random.default_rng(2027)
    n = 800
    g = rng.uniform(.03, .97, n)
    y = rng.normal(loc=.25, scale=.3, size=n)
    nu = A.SharedNuisance(a=1, G=g, Y=y, ia=np.ones(n), ea=np.ones(n), f_obs=np.ones(n), m_obs=np.zeros(n),
                          f_t={.3: np.ones(n), .7: np.ones(n)}, m_t={.3: np.full(n, .1), .7: np.full(n, .4)})
    return nu, np.repeat(np.arange(20), 40)


@pytest.fixture(autouse=True)
def _restore():
    yield
    X.restore_all()


def test_taylor_patch_keeps_estimates_and_adds_exact_columns():
    nu, lab = mock_nuisances()
    base = A.estimate_all(nu, lab, g_lo=.3, g_hi=.7, h=.2, include_ta_ht=True)
    X.enable_taylor()
    new = A.estimate_all(nu, lab, g_lo=.3, g_hi=.7, h=.2, include_ta_ht=True)
    for b, r in zip(base, new):
        assert (b["estimator"], b["estimate"], b["se_cluster"]) == (r["estimator"], r["estimate"], r["se_cluster"])
    lq = next(r for r in new if r["estimator"] == "TA-LQ")
    direct = 0.0
    for t in (.3, .7):
        q = A.target_weights(nu, t, .2, 80.0)
        ell = A.local_polynomial(q, nu.Y - nu.m_t[t], (nu.G - t) / .2, 2).equivalent
        direct += np.sum(np.abs(ell) * np.abs(nu.G - t) ** 3)
    assert lq["taylor_k3"] == pytest.approx(direct, rel=1e-12)


def test_influence_capture_reproduces_cluster_se():
    nu, lab = mock_nuisances()
    with X.InfluenceCapture() as cap:
        rows = A.estimate_all(nu, lab, g_lo=.3, g_hi=.7, h=.12, include_ta_ht=True)
    assert len(cap.z) == len(rows)
    for r, z in zip(rows, cap.z):
        assert A.cluster_se(z, lab)[0] == pytest.approx(r["se_cluster"], rel=1e-12)


def test_cubic_patch_adds_exact_component():
    rng = np.random.default_rng(1)
    n = 50
    Xs, Z, a, g = rng.normal(size=(n, 4)), rng.normal(size=n), np.ones(n), rng.uniform(0, 1, n)
    m0 = D.potential_mu(Xs, Z, a, g)
    X.enable_cubic(2.0)
    assert np.allclose(D.potential_mu(Xs, Z, a, g) - m0, 2.0 * (g - .5) ** 3)


def test_bias_aware_critical_value():
    assert cv_alpha(0.0) == pytest.approx(1.959964, abs=1e-5)
    assert cv_alpha(5.0) == pytest.approx(5.0 + 1.644854, abs=1e-3)
