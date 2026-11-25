"""Target-anchored versus observation-anchored residual corrections on shared nuisances.

For one (domain, seed, eta) realization the frozen v17 nuisance pipeline is fit once
(graph-community cross-fitting, Gaussian exposure density, Ridge outcome learner,
oracle or learned treatment propensity). Every estimator below reuses exactly the
same cross-fitted predictions, so differences between estimators isolate the
construction of the correction:

* plug-in:            mean of mu_hat(a, t, X_i)
* OA-HT (v17 one-step): plug-in + mean of w_i^obs(t) {Y_i - mu_hat(A_i, G_i, X_i)}
* OA-LC / OA-LL:      plug-in + order-p Hajek/local-polynomial intercept of the
                      observation-anchored residual with weights w^obs
* TA-LC / TA-LL / TA-LQ: plug-in + order-p Hajek/local-polynomial intercept of the
                      target-anchored residual Y_i - mu_hat(a, t, X_i) with weights
                      1{A_i=a} K_h(G_i - t) / {e_a(X_i) f_hat(t | X_i, a)}

The observation-anchored HT estimator at the v17 bandwidth reproduces the v17
one-step estimate exactly (see tests/test_anchoring.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import binom
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from .acquisition import gaussian_kernel
from .graph import cluster_folds
from .inference import cluster_se, iid_se
from .models import (
    exposure_density,
    fit_exposure,
    fit_outcome,
    fit_propensity,
    full_baseline,
    predict_outcome,
    predict_propensity,
)

TA_ORDERS = {"TA-LC": 0, "TA-LL": 1, "TA-LQ": 2}
OA_ORDERS = {"OA-LC": 0, "OA-LL": 1}


# --------------------------------------------------------------------------- #
# Robustness variant: generic spline basis in the exposure (no sin(pi G) term)
# --------------------------------------------------------------------------- #
_SPLINE = SplineTransformer(n_knots=6, degree=3, extrapolation="linear").fit(
    np.linspace(0.0, 1.0, 64).reshape(-1, 1)
)


def spline_outcome_features(C: np.ndarray, A: np.ndarray, G: np.ndarray) -> np.ndarray:
    A = np.asarray(A, dtype=float)
    G = np.asarray(G, dtype=float)
    S = _SPLINE.transform(G.reshape(-1, 1))
    k = min(4, C.shape[1])
    return np.column_stack([C, A, S, A[:, None] * S, C[:, :k] * G[:, None]])


def fit_outcome_spline(C, A, G, Y):
    model = make_pipeline(StandardScaler(), Ridge(alpha=4.0))
    model.fit(spline_outcome_features(C, A, G), Y)
    return model


def predict_outcome_spline(model, C, A, G):
    return model.predict(spline_outcome_features(C, A, G))


# --------------------------------------------------------------------------- #
# Shared cross-fitted nuisances
# --------------------------------------------------------------------------- #
@dataclass
class SharedNuisance:
    a: int
    G: np.ndarray
    Y: np.ndarray
    ia: np.ndarray
    ea: np.ndarray
    f_obs: np.ndarray
    m_obs: np.ndarray
    f_t: dict = field(default_factory=dict)
    m_t: dict = field(default_factory=dict)
    fold_id: np.ndarray | None = None

    @property
    def n(self) -> int:
        return len(self.Y)


def fit_shared_nuisance(
    data: dict,
    cluster_labels: np.ndarray,
    *,
    a: int,
    targets: tuple[float, ...],
    n_folds: int,
    seed: int,
    propensity: str = "oracle",
    outcome_basis: str = "default",
) -> SharedNuisance:
    """Replicates the v17 fold loop and additionally stores densities at the targets."""
    if propensity not in {"oracle", "learned"}:
        raise ValueError("propensity must be 'oracle' or 'learned'")
    if outcome_basis not in {"default", "spline"}:
        raise ValueError("outcome_basis must be 'default' or 'spline'")
    n = len(data["Y"])
    fold_id = cluster_folds(cluster_labels, int(n_folds), int(seed))
    A_all = np.asarray(data["A"], dtype=int)
    G_all = np.asarray(data["Gexp"], dtype=float)
    Y_all = np.asarray(data["Y"], dtype=float)
    ea = np.full(n, np.nan)
    f_obs = np.full(n, np.nan)
    m_obs = np.full(n, np.nan)
    f_t = {float(t): np.full(n, np.nan) for t in targets}
    m_t = {float(t): np.full(n, np.nan) for t in targets}
    for fold in range(int(n_folds)):
        va = np.where(fold_id == fold)[0]
        tr = np.where(fold_id != fold)[0]
        if len(tr) < 20 or len(va) == 0:
            raise ValueError(f"fold={fold}: insufficient train/validation size")
        Ctr = full_baseline(data["B"][tr], data["Z"][tr])
        Cva = full_baseline(data["B"][va], data["Z"][va])
        g_model, g_sigma = fit_exposure(Ctr, A_all[tr], G_all[tr])
        f_obs[va] = exposure_density(g_model, g_sigma, Cva, A_all[va], G_all[va])
        a_va = np.full(len(va), int(a), dtype=int)
        for t in f_t:
            f_t[t][va] = exposure_density(g_model, g_sigma, Cva, a_va, np.full(len(va), t))
        if propensity == "oracle":
            p1 = np.asarray(data["propensity_true"][va], dtype=float)
            ea[va] = np.clip(p1 if int(a) == 1 else 1.0 - p1, 0.03, 0.97)
        else:
            pm = fit_propensity(Ctr, A_all[tr])
            ea[va] = predict_propensity(pm, Cva, int(a))
        if outcome_basis == "default":
            ym = fit_outcome(Ctr, A_all[tr], G_all[tr], Y_all[tr])
            m_obs[va] = predict_outcome(ym, Cva, A_all[va], G_all[va])
            for t in m_t:
                m_t[t][va] = predict_outcome(ym, Cva, a_va, np.full(len(va), t))
        else:
            ym = fit_outcome_spline(Ctr, A_all[tr], G_all[tr], Y_all[tr])
            m_obs[va] = predict_outcome_spline(ym, Cva, A_all[va], G_all[va])
            for t in m_t:
                m_t[t][va] = predict_outcome_spline(ym, Cva, a_va, np.full(len(va), t))
    for arr in [ea, f_obs, m_obs, *f_t.values(), *m_t.values()]:
        if np.any(~np.isfinite(arr)):
            raise FloatingPointError("non-finite shared nuisance")
    return SharedNuisance(a=int(a), G=G_all, Y=Y_all, ia=(A_all == int(a)).astype(float), ea=ea,
                          f_obs=f_obs, m_obs=m_obs, f_t=f_t, m_t=m_t, fold_id=fold_id)


# --------------------------------------------------------------------------- #
# Weights and local-polynomial corrections
# --------------------------------------------------------------------------- #
def observation_weights(nu: SharedNuisance, t: float, h: float, clip: float) -> np.ndarray:
    raw = nu.ia * gaussian_kernel(nu.G, float(t), float(h)) / np.clip(nu.ea * nu.f_obs, 1e-12, None)
    return np.clip(raw, 0.0, float(clip))


def target_weights(nu: SharedNuisance, t: float, h: float, clip: float) -> np.ndarray:
    raw = nu.ia * gaussian_kernel(nu.G, float(t), float(h)) / np.clip(nu.ea * nu.f_t[float(t)], 1e-12, None)
    return np.clip(raw, 0.0, float(clip))


@dataclass
class LocalFit:
    intercept: float
    influence: np.ndarray
    equivalent: np.ndarray
    condition: float


def local_polynomial(q: np.ndarray, r: np.ndarray, u: np.ndarray, order: int, ridge: float = 1e-10) -> LocalFit:
    """Weighted least-squares intercept of r on (1, u, ..., u^order) with weights q.

    Returns the intercept, its per-unit influence (so that the intercept error is
    approximately the mean of the influence), the equivalent weights (which sum to one
    and reproduce polynomials of degree <= order exactly), and the condition number.
    The ridge is relative to the mean diagonal and perturbs the coefficients by a
    relative amount of at most ridge times the condition number.
    """
    n = len(r)
    U = np.vstack([u ** k for k in range(order + 1)]).T
    QU = U * q[:, None]
    M = QU.T @ U / n
    b = QU.T @ r / n
    scale = max(float(np.trace(M)) / (order + 1), 1e-300)
    Mr = M + ridge * scale * np.eye(order + 1)
    Minv = np.linalg.inv(Mr)
    beta = Minv @ b
    resid = r - U @ beta
    influence = (QU * resid[:, None]) @ Minv[0, :]
    equivalent = QU @ Minv[0, :] / n
    return LocalFit(float(beta[0]), influence, equivalent, float(np.linalg.cond(Mr)))


def monomial_errors(ell_hi: np.ndarray, ell_lo: np.ndarray, G: np.ndarray, g_lo: float, g_hi: float,
                    max_degree: int = 3) -> dict:
    """Outcome-free resolution diagnostic: push (G - mid)^q through the equivalent weights.

    e_q = |fitted contrast - true contrast| / (2 (Delta/2)^q). For order-p local
    polynomials e_q = 0 for q <= p. Only exposures and weights are used.
    """
    mid = 0.5 * (g_lo + g_hi)
    half = 0.5 * (g_hi - g_lo)
    out = {}
    for qd in range(max_degree + 1):
        comp = (G - mid) ** qd
        fitted = float(np.sum((ell_hi - ell_lo) * comp))
        true = (half ** qd) - ((-half) ** qd)
        out[f"mono_err_q{qd}"] = abs(fitted - true) / (2.0 * half ** qd)
    return out


def gaussian_gamma(order: int, degree: int, rho: float) -> float:
    th = rho * rho / (1.0 + rho * rho)
    return float(binom.cdf(order, degree, th))


def gaussian_guard(order: int, rho: float, qmax: int, delta: float) -> bool:
    worst = min([gaussian_gamma(order, q, rho) for q in range(order + 1, qmax + 1)], default=1.0)
    return worst >= 1.0 - delta


def empirical_guard(row: dict, order: int, qmax: int, delta: float) -> bool:
    errs = [row[f"mono_err_q{q}"] for q in range(order + 1, qmax + 1)]
    return (max(errs) if errs else 0.0) <= delta


def guard_diagnostic_status(row: dict, order: int, qmax: int, delta: float) -> str:
    """Diagnostic status, not a bias or coverage guarantee.

    The submission's empirical_guard admits `order >= qmax` because its set
    of probe degrees is empty. Keep that legacy behavior unchanged for exact
    reproduction; new sensitivity analyses must label it explicitly as
    'unchecked', not 'pass'. A status of 'missing' also never means pass.
    """
    if qmax < 1 or order < 0:
        raise ValueError("qmax must be >= 1 and order >= 0")
    if order >= qmax:
        return "unchecked"
    vals = [row.get(f"mono_err_q{q}") for q in range(order + 1, qmax + 1)]
    if any(v is None or not np.isfinite(v) for v in vals):
        return "missing"
    return "pass" if max(vals) <= delta else "fail"


# --------------------------------------------------------------------------- #
# All estimators at one bandwidth
# --------------------------------------------------------------------------- #
def estimate_all(nu: SharedNuisance, cluster_labels: np.ndarray, *, g_lo: float, g_hi: float, h: float,
                 clip: float = 80.0, include_ta_ht: bool = False) -> list[dict]:
    n = nu.n
    out = []
    plug = {t: nu.m_t[float(t)] for t in (g_lo, g_hi)}
    plug_mean = {t: float(np.mean(plug[t])) for t in plug}
    plug_infl = {t: plug[t] - plug_mean[t] for t in plug}

    def finish(name: str, est: dict, infl: dict, ell: dict | None, cond: float, extra: dict | None = None):
        theta = est[g_hi] - est[g_lo]
        z = infl[g_hi] - infl[g_lo]
        se_c, n_cl = cluster_se(z, cluster_labels)
        row = dict(estimator=name, bandwidth=float(h), estimate=float(theta), se_iid=float(iid_se(z)),
                   se_cluster=float(se_c), n_clusters=int(n_cl), condition=float(cond))
        if ell is not None:
            row.update(monomial_errors(ell[g_hi], ell[g_lo], nu.G, g_lo, g_hi))
        if extra:
            row.update(extra)
        out.append(row)

    # plug-in
    finish("plug-in", plug_mean, plug_infl, None, 1.0)

    # observation-anchored HT one-step (v17 estimator at h = 0.12)
    r_obs = nu.Y - nu.m_obs
    est, infl, ell = {}, {}, {}
    for t in (g_lo, g_hi):
        w = observation_weights(nu, t, h, clip)
        c = float(np.mean(w * r_obs))
        est[t] = plug_mean[t] + c
        infl[t] = plug_infl[t] + (w * r_obs - c)
        ell[t] = w / n
    wh, wl = observation_weights(nu, g_hi, h, clip), observation_weights(nu, g_lo, h, clip)
    finish("OA-HT", est, infl, ell, 1.0,
           dict(weight_sum_hi=float(np.sum(ell[g_hi])), weight_sum_lo=float(np.sum(ell[g_lo])),
                clip_rate=float(np.mean(np.maximum(wh, wl) >= clip - 1e-10))))

    # observation-anchored Hajek / local polynomial
    for name, p in OA_ORDERS.items():
        est, infl, ell, conds = {}, {}, {}, []
        for t in (g_lo, g_hi):
            w = observation_weights(nu, t, h, clip)
            fit = local_polynomial(w, r_obs, (nu.G - t) / h, p)
            est[t] = plug_mean[t] + fit.intercept
            infl[t] = plug_infl[t] + fit.influence
            ell[t] = fit.equivalent
            conds.append(fit.condition)
        finish(name, est, infl, ell, max(conds))

    # Additional 2x2 ablation: target-anchored UNNORMALIZED HT residual correction.
    # The default is False to preserve the archived seven-estimator experiment.
    # Use the same cross-fitted nuisance predictions, kernel, clipping, arm and h
    # as TA-LC and OA-HT. This isolates normalization from residual anchoring.
    if include_ta_ht:
        est, infl, ell, ess = {}, {}, {}, []
        ws = {}
        for t in (g_lo, g_hi):
            w = target_weights(nu, t, h, clip)
            r_t = nu.Y - nu.m_t[float(t)]
            c = float(np.mean(w * r_t))
            est[t] = plug_mean[t] + c
            infl[t] = plug_infl[t] + (w * r_t - c)
            ell[t] = w / n             # HT coefficients are not normalized.
            ws[t] = w
            ess.append(float(np.sum(w)**2 / max(np.sum(w*w), 1e-300)))
        finish("TA-HT", est, infl, ell, 1.0,
               dict(ess_min=min(ess), weight_sum_hi=float(np.sum(ell[g_hi])),
                    weight_sum_lo=float(np.sum(ell[g_lo])),
                    clip_rate=float(np.mean(np.maximum(ws[g_hi], ws[g_lo]) >= clip - 1e-10))))

    # target-anchored Hajek / local polynomial (density evaluated at the target)
    for name, p in TA_ORDERS.items():
        est, infl, ell, conds, ess = {}, {}, {}, [], []
        for t in (g_lo, g_hi):
            q = target_weights(nu, t, h, clip)
            r_t = nu.Y - nu.m_t[float(t)]
            fit = local_polynomial(q, r_t, (nu.G - t) / h, p)
            est[t] = plug_mean[t] + fit.intercept
            infl[t] = plug_infl[t] + fit.influence
            ell[t] = fit.equivalent
            conds.append(fit.condition)
            ess.append(float(np.sum(q) ** 2 / max(np.sum(q * q), 1e-300)))
        finish(name, est, infl, ell, max(conds), dict(ess_min=min(ess)))
    return out


# --------------------------------------------------------------------------- #
# Selection rules over (bandwidth, order) for the target-anchored family
# --------------------------------------------------------------------------- #
def ici_pick(cands: list[dict], z: float = 1.96) -> dict | None:
    cands = sorted(cands, key=lambda r: -r["se_cluster"])
    lo, hi, chosen = -np.inf, np.inf, None
    for r in cands:
        lo2 = max(lo, r["estimate"] - z * r["se_cluster"])
        hi2 = min(hi, r["estimate"] + z * r["se_cluster"])
        if lo2 > hi2:
            break
        lo, hi, chosen = lo2, hi2, r
    return chosen


def select_rules(rows: list[dict], *, qmax: int = 2, delta: float = 0.2) -> list[dict]:
    ta = [r for r in rows if r["estimator"] in TA_ORDERS]
    picks = []
    naive = ici_pick(ta)
    gauss = ici_pick([r for r in ta if gaussian_guard(TA_ORDERS[r["estimator"]], r["rho_bw"], qmax, delta)]
                     or [min(ta, key=lambda r: r["rho_bw"])])
    emp = ici_pick([r for r in ta if empirical_guard(r, TA_ORDERS[r["estimator"]], qmax, delta)]
                   or [min(ta, key=lambda r: r["rho_bw"])])
    for rule, r in [("naive ICI", naive), ("Gaussian-guarded ICI", gauss), ("design-guarded ICI", emp)]:
        picks.append(dict(rule=rule, estimator=r["estimator"], bandwidth=r["bandwidth"], estimate=r["estimate"],
                          se_cluster=r["se_cluster"]))
    return picks
