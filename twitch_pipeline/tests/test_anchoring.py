import numpy as np

from bns.anchoring import (estimate_all, fit_shared_nuisance, gaussian_gamma, local_polynomial,
                           monomial_errors)
from bns.benchmark_utils import stable_seed
from bns.correction_shrinkage import build_global_ridge_shrinkage_components
from bns.data import make_synthetic_domain
from bns.dgp import semisynthetic_dgp
from bns.graph import louvain_graph_clusters


def test_local_polynomial_reproduces_polynomials():
    rng = np.random.default_rng(0)
    G = rng.uniform(0, 1, 500)
    q = rng.uniform(0.2, 2.0, 500)
    t, h = 0.4, 0.15
    u = (G - t) / h
    for p in (0, 1, 2):
        fit = local_polynomial(q, np.zeros_like(G), u, p)
        assert abs(fit.equivalent.sum() - 1.0) < 1e-8
        for deg in range(p + 1):
            val = float(np.sum(fit.equivalent * (G - 0.2) ** deg))
            assert abs(val - (t - 0.2) ** deg) < 1e-6


def test_local_constant_is_hajek():
    rng = np.random.default_rng(1)
    q = rng.uniform(0, 3, 300)
    r = rng.normal(size=300)
    fit = local_polynomial(q, r, rng.normal(size=300), 0)
    assert abs(fit.intercept - np.sum(q * r) / np.sum(q)) < 1e-9


def test_monomial_errors_zero_up_to_order():
    rng = np.random.default_rng(2)
    G = rng.uniform(0, 1, 800)
    q = np.ones(800)
    fits = {t: local_polynomial(q, np.zeros(800), (G - t) / 0.2, 2) for t in (0.3, 0.7)}
    e = monomial_errors(fits[0.7].equivalent, fits[0.3].equivalent, G, 0.3, 0.7)
    assert e["mono_err_q0"] < 1e-8 and e["mono_err_q1"] < 1e-6 and e["mono_err_q2"] < 1e-6


def test_gaussian_gamma_limits():
    assert abs(gaussian_gamma(0, 1, 1e-6) - 1.0) < 1e-9
    assert abs(gaussian_gamma(0, 1, 1.0) - 0.5) < 1e-12
    assert gaussian_gamma(1, 1, 5.0) == 1.0


def test_observation_anchored_ht_matches_v17_one_step():
    G, ids, X, _ = make_synthetic_domain(260, 0, 2027)
    clusters = louvain_graph_clusters(G, ids, resolution=2.0, seed=2027, isolate_chunk=120)
    data = semisynthetic_dgp(G, ids, X, seed=stable_seed("dgp", "DE", 0))
    fold_seed = stable_seed("nuisance_fold_v1", "DE", 0)
    comp = build_global_ridge_shrinkage_components(data, clusters, a=1, g_low=0.3, g_high=0.7, bandwidth=0.12,
                                                   n_folds=2, seed=fold_seed, causal_weight_clip=80.0)
    v17 = comp.plugin_estimate + comp.correction_estimate
    nu = fit_shared_nuisance(data, clusters, a=1, targets=(0.3, 0.7), n_folds=2, seed=fold_seed)
    rows = {r["estimator"]: r for r in estimate_all(nu, clusters, g_lo=0.3, g_hi=0.7, h=0.12)}
    assert abs(rows["OA-HT"]["estimate"] - v17) < 1e-10
    assert abs(rows["plug-in"]["estimate"] - comp.plugin_estimate) < 1e-10
