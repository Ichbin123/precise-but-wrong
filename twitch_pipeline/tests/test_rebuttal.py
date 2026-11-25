"""New, fast checks for the rebuttal experiments (no SNAP data needed)."""

import numpy as np
import pytest

from bns.anchoring import (SharedNuisance, estimate_all, empirical_guard,
                           guard_diagnostic_status, target_weights)


def mock_nuisances():
    rng=np.random.default_rng(2027)
    n=800
    g=rng.uniform(.03,.97,n)
    y=rng.normal(loc=.25,scale=.3,size=n)
    return SharedNuisance(a=1,G=g,Y=y,ia=np.ones(n),ea=np.ones(n),
                          f_obs=np.ones(n),m_obs=np.zeros(n),
                          f_t={.3:np.ones(n),.7:np.ones(n)},
                          m_t={.3:np.full(n,.1),.7:np.full(n,.4)}),np.repeat(np.arange(20),40)


def test_legacy_untested_is_not_a_pass():
    row={"mono_err_q1":.1,"mono_err_q2":.1,"mono_err_q3":.5}
    assert empirical_guard(row,2,2,.2)       # submitted behavior is preserved
    assert guard_diagnostic_status(row,2,2,.2)=="unchecked"
    assert guard_diagnostic_status(row,2,3,.2)=="fail"
    assert guard_diagnostic_status({**row,"mono_err_q3":.1},2,3,.2)=="pass"
    assert guard_diagnostic_status({**row,"mono_err_q3":float("nan")},2,3,.2)=="missing"


def test_ta_ht_exact_correction_and_large_h_fallback():
    nu,labels=mock_nuisances()
    for h in (.12, 10_000.):
        r={x["estimator"]:x for x in estimate_all(nu,labels,g_lo=.3,g_hi=.7,h=h,
                                                    clip=1e9,include_ta_ht=True)}
        wh=target_weights(nu,.7,h,1e9)
        wl=target_weights(nu,.3,h,1e9)
        direct=.3 + np.mean(wh*(nu.Y-nu.m_t[.7]))-np.mean(wl*(nu.Y-nu.m_t[.3]))
        assert r["TA-HT"]["estimate"]==pytest.approx(direct,abs=1e-11)
        assert r["TA-HT"]["weight_sum_hi"]==pytest.approx(np.mean(wh))
        if h>100:
            # TA-HT tends to plug-in; normalized TA-LC cancels plug-in.
            assert r["TA-HT"]["estimate"]==pytest.approx(.3,abs=1e-4)
            assert abs(r["TA-LC"]["estimate"]) < 1e-4


def test_default_seven_estimators_still_unchanged():
    nu,labels=mock_nuisances()
    rows=estimate_all(nu,labels,g_lo=.3,g_hi=.7,h=.12)
    assert set(x["estimator"] for x in rows)=={
        "plug-in","OA-HT","OA-LC","OA-LL","TA-LC","TA-LL","TA-LQ"}
