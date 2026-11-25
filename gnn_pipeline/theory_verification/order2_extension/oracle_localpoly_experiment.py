#!/usr/bin/env python3
"""Self-contained oracle experiment for local-constant, local-linear, and local-quadratic smoothing.

The script generates the oracle frontier, curved-response analysis, bandwidth-selection
diagnostics, and covariance-sensitivity tables without requiring graph-neural training
or MIMIC-IV data."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BANDWIDTHS = [0.02, 0.05, 0.10, 0.20, 0.30]
CV_GRID = [0.02, 0.05, 0.10, 0.20, 0.30, 0.45]
G_LO, G_HI = 0.45, 0.75           # asymmetric endpoints: attenuation AND curvature show
SIGMA_EPS = 0.30
NEIGHBOR_RHO = 0.8                 # residual correlation strength among graph neighbors


# --------------------------- graph families ---------------------------
def make_graph(kind: str, seed: int) -> nx.Graph:
    rng = seed
    if kind == "BA":
        G = nx.barabasi_albert_graph(800, 3, seed=rng)
    elif kind == "ER-sparse":
        G = nx.gnm_random_graph(800, 800 * 3, seed=rng)     # mean degree ~6
    elif kind == "ER-dense":
        G = nx.gnm_random_graph(800, 800 * 24, seed=rng)    # mean degree ~48
    else:
        raise ValueError(kind)
    G.remove_nodes_from(list(nx.isolates(G)))
    return nx.convert_node_labels_to_integers(G)


def adjacency(G: nx.Graph):
    A = nx.to_scipy_sparse_array(G, format="csr", dtype=np.float64)
    deg = np.asarray(A.sum(axis=1)).ravel()
    deg[deg == 0] = 1.0
    return A, deg


# --------------------------- DGP ---------------------------
def response(g: np.ndarray, curved: bool) -> np.ndarray:
    m = 0.2 + 0.8 * g
    if curved:
        m = m + 1.2 * (g - 0.5) ** 2
    return m


def true_contrast(curved: bool) -> float:
    return float(response(np.array([G_HI]), curved)[0] - response(np.array([G_LO]), curved)[0])


def draw_panel(A, deg, curved: bool, rng: np.random.Generator):
    """Bernoulli treatment -> normalized-neighbor exposure g; network-correlated
    residuals -> Y = m(g) + eps. Returns g, Y, and eps (for oracle residuals)."""
    n = deg.size
    a = (rng.random(n) < 0.5).astype(np.float64)
    g = (A @ a) / deg                       # exposure in [0,1]
    z = rng.standard_normal(n)
    mixed = z + NEIGHBOR_RHO * ((A @ z) / deg)     # neighbor-correlated
    eps = SIGMA_EPS * mixed / np.std(mixed)        # unit-scaled to sigma_eps
    y = response(g, curved) + eps
    return g, y


# --------------------------- local polynomial (oracle smoother) ---------------------------
def _weights_row(g, g0, h, order):
    """Equivalent smoother weights ell_i so that m_hat(g0)=sum ell_i y_i, plus the
    moment-matrix condition number."""
    u = (g - g0) / h
    k = np.exp(-0.5 * u * u)
    U = np.vander(u, N=order + 1, increasing=True)         # [1,u,...,u^p]
    M = (U * k[:, None]).T @ U
    scale = max(np.trace(np.abs(M)) / (order + 1), 1e-12)
    Mr = M + 1e-10 * scale * np.eye(order + 1)
    try:
        cond = float(np.linalg.cond(Mr))
        e1 = np.zeros(order + 1); e1[0] = 1.0
        row = np.linalg.solve(Mr, e1)                      # M^{-1} e1
        ell = k * (U @ row)                                # equivalent weights
        ok = np.all(np.isfinite(ell))
    except np.linalg.LinAlgError:
        return None, float("inf")
    if not ok or cond > 1e8:
        return None, cond
    return ell, cond


def contrast_weights(g, h, order):
    """Contrast weights D_i = ell_i(g_hi) - ell_i(g_lo); falls back to LC if the
    local design is ill-conditioned (matches the pipeline's guard)."""
    ell_hi, c_hi = _weights_row(g, G_HI, h, order)
    ell_lo, c_lo = _weights_row(g, G_LO, h, order)
    if ell_hi is None or ell_lo is None:
        if order == 0:
            return None, max(c_hi, c_lo), True
        D, cond, _ = contrast_weights(g, h, 0)             # fall back to local constant
        return D, max(c_hi, c_lo), True
    return ell_hi - ell_lo, max(c_hi, c_lo), False


def estimate_contrast(g, y, h, order):
    D, cond, fell = contrast_weights(g, h, order)
    if D is None:
        return float("nan"), float("nan"), cond, fell
    est = float(D @ y)
    return est, D, cond, fell


# --------------------------- variance estimators ---------------------------
def global_residuals(g, y):
    """sigma^2 estimate and residuals from a global cubic fit of Y on g (oracle-ish
    pilot); used by the iid and HAC standard errors."""
    Xg = np.vander(g, N=4, increasing=True)
    beta, *_ = np.linalg.lstsq(Xg, y, rcond=None)
    resid = y - Xg @ beta
    return resid, float(np.var(resid, ddof=4))


def se_iid(D, sigma2):
    return math.sqrt(max(sigma2 * float(D @ D), 0.0))


def reach_matrix(A, b_n):
    """Binary reachability 1[d(i,j) <= b_n] (correct uniform distance kernel), unlike
    A^k which counts paths. A is 0/1 adjacency."""
    import scipy.sparse as sp
    n = A.shape[0]
    IA = (A + sp.identity(n, format="csr")).astype(bool).astype(np.float64)  # 1[d<=1]
    R = IA.copy()
    for _ in range(b_n - 1):
        R = (R @ IA).astype(bool).astype(np.float64)                          # extend one hop
    return R


def se_dep_sensitivity(D, resid, reach):
    """Adjacency-based dependence-robust covariance SENSITIVITY for the linear-smoother
    contrast: sqrt(v^T B v) with v = D*resid and B = 1[d(i,j)<=b_n]. This is a
    covariance sensitivity in the spirit of network HAC estimators, NOT a full
    Kojevnikov-style HAC (no theory-backed kernel/bandwidth guarantee here)."""
    v = D * resid
    return math.sqrt(max(float(v @ (reach @ v)), 0.0))


def se_iid_node_bootstrap(g, y, h, order, n_boot, rng):
    """I.I.D. NODE bootstrap (resamples nodes independently with replacement). This is
    NOT the paper's node-cluster bootstrap and does not preserve graph-cluster
    structure; it is reported here only as an i.i.d. resampling baseline."""
    n = g.size
    boot = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        est, _, _, _ = estimate_contrast(g[idx], y[idx], h, order)
        boot[b] = est
    return float(np.nanstd(boot, ddof=1))


# --------------------------- cross-validated bandwidth ---------------------------
def select_bandwidth_cv(g, y, order, n_folds=4, seed=0, max_eval=100):
    """K-fold (by node) CV: minimize held-out MSE of the local-poly prediction at a
    capped random subsample of held-out exposures, over CV_GRID."""
    rng = np.random.default_rng(seed)
    n = g.size
    folds = np.array_split(rng.permutation(n), n_folds)
    per_fold = max(1, max_eval // n_folds)
    best_h, best_mse = CV_GRID[0], np.inf
    for h in CV_GRID:
        se, cnt = 0.0, 0
        for f in folds:
            test = np.zeros(n, bool); test[f] = True
            gtr, ytr = g[~test], y[~test]
            qs = f if f.size <= per_fold else rng.choice(f, per_fold, replace=False)
            for qi in qs:
                ell, cond = _weights_row(gtr, g[qi], h, order)
                if ell is None:
                    ell, _ = _weights_row(gtr, g[qi], h, 0)
                if ell is None:
                    continue
                se += (float(ell @ ytr) - y[qi]) ** 2; cnt += 1
        mse = se / cnt if cnt else np.inf
        if mse < best_mse:
            best_mse, best_h = mse, h
    return best_h


# --------------------------- experiment ---------------------------
def run(reps: int, seed: int):
    graphs = ["ER-dense", "BA", "ER-sparse"]
    master = np.random.default_rng(seed)
    rows, hac_rows, cvdiag = [], [], []

    for kind in graphs:
        A, deg = adjacency(make_graph(kind, seed=seed))
        gg, _ = draw_panel(A, deg, curved=False, rng=np.random.default_rng(seed + 1))
        sd_g = float(np.std(gg))

        for curved in (False, True):
            c0 = true_contrast(curved)
            fixed = [(0, "LC"), (1, "LL"), (2, "LQ")]
            cvest = [(1, "LL"), (2, "LQ")]
            # accumulators keyed by (estimator_label, bandwidth_or_None)
            acc = {(f"{lab}-fixed", h): {"est": [], "se": [], "cond": [], "fell": 0}
                   for (_, lab) in fixed for h in BANDWIDTHS}
            for (_, lab) in cvest:
                acc[(f"{lab}-CV", None)] = {"est": [], "se": [], "h": [], "cond": [], "fell": 0}

            rng = np.random.default_rng(master.integers(1 << 30))
            for r in range(reps):
                g, y = draw_panel(A, deg, curved, rng)          # ONE panel per rep (paired)
                resid, s2 = global_residuals(g, y)
                for order, lab in fixed:
                    for h in BANDWIDTHS:
                        est, D, cond, fell = estimate_contrast(g, y, h, order)
                        cell = acc[(f"{lab}-fixed", h)]
                        if np.isfinite(est):
                            cell["est"].append(est); cell["se"].append(se_iid(D, s2))
                            cell["cond"].append(cond); cell["fell"] += int(fell)
                for order, lab in cvest:
                    h = select_bandwidth_cv(g, y, order, seed=r)
                    est, D, cond, fell = estimate_contrast(g, y, h, order)
                    cell = acc[(f"{lab}-CV", None)]
                    if np.isfinite(est):
                        cell["est"].append(est); cell["se"].append(se_iid(D, s2))
                        cell["h"].append(h); cell["cond"].append(cond); cell["fell"] += int(fell)

            for (label, h), cell in acc.items():
                ests = np.array(cell["est"]); ses = np.array(cell["se"])
                if ests.size == 0:
                    continue
                mc_sd = float(np.std(ests, ddof=1))
                cov = float(np.mean(np.abs(ests - c0) <= 1.96 * ses))
                abserr = np.abs(ests - c0)
                rows.append(dict(
                    graph=kind, sd_g=round(sd_g, 4), response=("curved" if curved else "affine"),
                    estimator=label,
                    bandwidth=(h if h is not None else float(np.median(cell["h"]))),
                    order={"LC-fixed": 0, "LL-fixed": 1, "LQ-fixed": 2, "LL-CV": 1, "LQ-CV": 2}[label],
                    abs_bias=abs(float(np.mean(ests)) - c0),
                    rmse=float(np.sqrt(np.mean((ests - c0) ** 2))),
                    med_abserr=float(np.median(abserr)),
                    q90_abserr=float(np.quantile(abserr, 0.90)),
                    mc_sd=mc_sd, mean_se=float(np.mean(ses)),
                    se_over_mcsd=float(np.mean(ses)) / mc_sd if mc_sd > 0 else np.nan,
                    coverage95=cov,
                    med_cond=float(np.median(cell["cond"])) if cell.get("cond") else np.nan,
                    fallback_frac=(cell["fell"] / max(ests.size, 1))))
                # CV diagnostics: bandwidth selection frequency + stability
                if label.endswith("-CV"):
                    sel = np.array(cell["h"])
                    freq = {f"freq_h{b:.2f}": float(np.mean(sel == b)) for b in CV_GRID}
                    cvdiag.append(dict(
                        graph=kind, response=("curved" if curved else "affine"), estimator=label,
                        med_selected_h=float(np.median(sel)),
                        med_cond=float(np.median(cell["cond"])) if cell.get("cond") else np.nan,
                        fallback_frac=cell["fell"] / max(ests.size, 1),
                        med_abserr=float(np.median(abserr)), q90_abserr=float(np.quantile(abserr, 0.90)),
                        rmse=float(np.sqrt(np.mean((ests - c0) ** 2))), **freq))

        # ---- dependence-robust SE sensitivity (one cell: affine, LL, h=0.10) ----
        h_rep, order_rep = 0.10, 1
        c0 = true_contrast(False)
        reach1 = reach_matrix(A, 1)          # 1[d<=1]  (correct binary distance kernel)
        reach2 = reach_matrix(A, 2)          # 1[d<=2]
        iid_cov = boot_cov = s1_cov = s2_cov = 0
        iid_se_l, boot_se_l, s1_se_l, s2_se_l, est_l = [], [], [], [], []
        rng = np.random.default_rng(seed + 999)
        R_hac = max(60, reps // 3)
        for _ in range(R_hac):
            g, y = draw_panel(A, deg, False, rng)
            est, D, cond, fell = estimate_contrast(g, y, h_rep, order_rep)
            if not np.isfinite(est):
                continue
            resid, s2 = global_residuals(g, y)
            s_iid = se_iid(D, s2)
            s_d1 = se_dep_sensitivity(D, resid, reach1)
            s_d2 = se_dep_sensitivity(D, resid, reach2)
            s_boot = se_iid_node_bootstrap(g, y, h_rep, order_rep, 150, rng)
            est_l.append(est); iid_se_l.append(s_iid); boot_se_l.append(s_boot)
            s1_se_l.append(s_d1); s2_se_l.append(s_d2)
            iid_cov += abs(est - c0) <= 1.96 * s_iid
            boot_cov += abs(est - c0) <= 1.96 * s_boot
            s1_cov += abs(est - c0) <= 1.96 * s_d1
            s2_cov += abs(est - c0) <= 1.96 * s_d2
        est_arr = np.array(est_l); mc = float(np.std(est_arr, ddof=1)); m = len(est_arr)
        for name, se_l, cov in [("iid_plugin", iid_se_l, iid_cov),
                                ("iid_node_bootstrap", boot_se_l, boot_cov),
                                ("adjacency_cov_sensitivity_d1", s1_se_l, s1_cov),
                                ("adjacency_cov_sensitivity_d2", s2_se_l, s2_cov)]:
            hac_rows.append(dict(graph=kind, cell="affine,LL,h=0.10", se_method=name,
                                 mean_se=float(np.mean(se_l)), mc_sd=mc,
                                 se_over_mcsd=float(np.mean(se_l)) / mc if mc > 0 else np.nan,
                                 coverage95=cov / m))
    return pd.DataFrame(rows), pd.DataFrame(hac_rows), pd.DataFrame(cvdiag)


# --------------------------- LaTeX ---------------------------
def emit_latex(df, hac, cvdiag, main_path: Path, supp_path: Path):
    order_map = {"LC-fixed": 0, "LL-fixed": 1, "LQ-fixed": 2, "LL-CV": 3, "LQ-CV": 4}
    aff = df[df.response == "affine"].copy()
    GRAPHS = ["ER-dense", "BA", "ER-sparse"]

    # ============ COMPACT MAIN TABLE (fits one column) ============
    M = [r"% Auto-generated by oracle_localpoly_experiment.py -- MAIN (compact) table."]
    M.append(r"\begin{table}[t]\centering\small")
    M.append(r"\caption{Oracle simulation (synthetic graphs, known response, oracle "
             r"nuisances; 200 replications; full frontier, curved-response, "
             r"standard-error, and CV-diagnostics tables in the supplement). Spillover "
             r"contrast $m(0.75)-m(0.45)$, affine response. At $h{=}0.30$ local constant "
             r"(LC) has collapsed (coverage $0$; \emph{precise and wrong}) while local "
             r"linear (LL) and local quadratic (LQ) recover---so the repair is smoothing "
             r"\emph{order}, not LL specifically, and LL is the minimal sufficient order. "
             r"Prediction-oriented CV (LL-CV) reduces attenuation but is not uniformly "
             r"reliable (it can be unstable for concentrated exposure, e.g.\ ER-dense; "
             r"see supplement), which is itself why a resolution audit is needed. "
             r"Coverage uses the i.i.d.\ plug-in SE.}")
    M.append(r"\label{tab:oracle_orders}")
    M.append(r"\begin{tabular}{llrrrr}\toprule")
    M.append(r"graph & estimator & $|$bias$|$ & RMSE & cover.\ & SE/MC-SD \\\midrule")
    for kind in GRAPHS:
        sub = aff[aff.graph == kind]
        pick = [("LC-fixed", 0.30), ("LL-fixed", 0.30), ("LQ-fixed", 0.30), ("LL-CV", None)]
        for lab, h in pick:
            r = sub[(sub.estimator == lab) & ((sub.bandwidth == h) if h is not None else True)]
            if r.empty:
                continue
            r = r.iloc[0]
            nm = lab + (f" ($h{{=}}0.30$)" if h is not None else f" ($\\tilde h{{=}}{r.bandwidth:.2f}$)")
            M.append(f"{kind} & {nm} & {r.abs_bias:.3f} & {r.rmse:.3f} & "
                     f"{r.coverage95:.2f} & {r.se_over_mcsd:.2f} \\\\")
        M.append(r"\midrule")
    M[-1] = r"\bottomrule"
    M.append(r"\end{tabular}\end{table}")
    main_path.write_text("\n".join(M))

    # ============ SUPPLEMENT TABLES ============
    S = [r"% Auto-generated -- SUPPLEMENT tables (full frontier, curved, SE, CV diag)."]
    # (S1) full frontier
    S.append(r"\begin{table}[t]\centering\small")
    S.append(r"\caption{Oracle simulation, full bandwidth frontier (affine response, "
             r"200 replications). LC attenuates and its coverage collapses as $h$ grows; "
             r"LL and LQ both recover; LQ matches LL but with far larger condition "
             r"numbers at small $h$ (Table~\ref{tab:oracle_cvdiag}). Coverage uses the "
             r"i.i.d.\ plug-in SE.}")
    S.append(r"\label{tab:oracle_frontier}")
    S.append(r"\begin{tabular}{llrrrrr}\toprule")
    S.append(r"graph & estimator & $|$bias$|$ & RMSE & med$|$err$|$ & cover.\ & SE/MC-SD \\\midrule")
    for kind in GRAPHS:
        sub = aff[aff.graph == kind].copy(); sub["k"] = sub.estimator.map(order_map)
        for _, r in sub.sort_values(["k", "bandwidth"]).iterrows():
            nm = r.estimator + (f" ($h{{=}}{r.bandwidth:.2f}$)" if "fixed" in r.estimator
                                else f" ($\\tilde h{{=}}{r.bandwidth:.2f}$)")
            S.append(f"{kind} & {nm} & {r.abs_bias:.3f} & {r.rmse:.3f} & {r.med_abserr:.3f} & "
                     f"{r.coverage95:.2f} & {r.se_over_mcsd:.2f} \\\\")
        S.append(r"\midrule")
    S[-1] = r"\bottomrule"
    S.append(r"\end{tabular}\end{table}"); S.append("")
    # (S2) curved
    cur = df[(df.response == "curved") & (df.estimator.isin(["LL-fixed", "LQ-fixed"]))
             & (df.bandwidth.isin([0.10, 0.20]))].copy()
    S.append(r"\begin{table}[t]\centering\small")
    S.append(r"\caption{Oracle simulation, \emph{curved} response "
             r"$m(g)=0.2+0.8g+1.2(g-0.5)^2$: with asymmetric endpoints the contrast "
             r"carries curvature, so LL retains a bias that LQ removes---the estimator "
             r"\emph{order} is substantive, not a relabelling of LL.}")
    S.append(r"\label{tab:oracle_curved}")
    S.append(r"\begin{tabular}{llrrr}\toprule")
    S.append(r"graph & estimator & $h$ & $|$bias$|$ & cover. \\\midrule")
    for kind in GRAPHS:
        for _, r in cur[cur.graph == kind].sort_values(["estimator", "bandwidth"]).iterrows():
            S.append(f"{kind} & {r.estimator} & {r.bandwidth:.2f} & {r.abs_bias:.3f} & {r.coverage95:.2f} \\\\")
        S.append(r"\midrule")
    S[-1] = r"\bottomrule"
    S.append(r"\end{tabular}\end{table}"); S.append("")
    # (S3) dependence-robust SE sensitivity (renamed, honest)
    keep = ["iid_plugin", "iid_node_bootstrap", "adjacency_cov_sensitivity_d1"]
    h1 = hac[hac.se_method.isin(keep)].copy()
    S.append(r"\begin{table}[t]\centering\small")
    S.append(r"\caption{Standard-error sensitivity under network-correlated residuals "
             r"(oracle simulation; affine, LL, $h=0.10$). We compare the i.i.d.\ plug-in, "
             r"an \emph{i.i.d.\ node} bootstrap (independent node resampling---not the "
             r"paper's node-cluster bootstrap, shown only as an i.i.d.\ baseline), and a "
             r"one-hop adjacency-based covariance-sensitivity estimator "
             r"($v^\top(I{+}A)v$, $v{=}D\odot\hat\varepsilon$)---a dependence-robust "
             r"\emph{sensitivity} in the spirit of network HAC estimators "
             r"\citep{kojevnikov2021}, not a full graph-distance-kernel HAC. For this "
             r"localized contrast the three are close (graph adjacency and exposure "
             r"proximity rarely coincide, so the network term is modest).}")
    S.append(r"\label{tab:hac_sensitivity}")
    S.append(r"\begin{tabular}{llrr}\toprule")
    S.append(r"graph & SE method & SE/MC-SD & coverage \\\midrule")
    pretty = {"iid_plugin": "i.i.d.\\ plug-in", "iid_node_bootstrap": "i.i.d.\\ node bootstrap",
              "adjacency_cov_sensitivity_d1": "one-hop adj.\\ cov.\\ sensitivity"}
    for kind in GRAPHS:
        for _, r in h1[h1.graph == kind].iterrows():
            S.append(f"{kind} & {pretty[r.se_method]} & {r.se_over_mcsd:.2f} & {r.coverage95:.2f} \\\\")
        S.append(r"\midrule")
    S[-1] = r"\bottomrule"
    S.append(r"\end{tabular}\end{table}"); S.append("")
    # (S4) CV diagnostics
    cvd = cvdiag[cvdiag.response == "affine"].copy()
    S.append(r"\begin{table}[t]\centering\small")
    S.append(r"\caption{Cross-validation diagnostics (affine response, 200 replications). "
             r"Prediction-oriented CV optimizes held-out MSE, which does not protect the "
             r"targeted endpoint contrast: for concentrated exposure (ER-dense) it often "
             r"selects small bandwidths, incurring large condition numbers and heavy-tailed "
             r"error ($90$th-percentile $|$error$|$ and RMSE far above the best fixed "
             r"bandwidth). This is why prediction CV does not replace the resolution audit. "
             r"$P(h{\le}.05)$ is the small-bandwidth selection frequency.}")
    S.append(r"\label{tab:oracle_cvdiag}")
    S.append(r"\begin{tabular}{llrrrrrr}\toprule")
    S.append(r"graph & est. & med $\tilde h$ & $P(h{\le}.05)$ & med cond & fallback & "
             r"med$|$err$|$ & $q_{90}|$err$|$ \\\midrule")
    for kind in GRAPHS:
        for _, r in cvd[cvd.graph == kind].sort_values("estimator").iterrows():
            psmall = r.get("freq_h0.02", 0.0) + r.get("freq_h0.05", 0.0)
            S.append(f"{kind} & {r.estimator} & {r.med_selected_h:.2f} & {psmall:.2f} & "
                     f"{r.med_cond:.0f} & {r.fallback_frac:.2f} & {r.med_abserr:.3f} & "
                     f"{r.q90_abserr:.3f} \\\\")
        S.append(r"\midrule")
    S[-1] = r"\bottomrule"
    S.append(r"\end{tabular}\end{table}")
    supp_path.write_text("\n".join(S))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(HERE / "oracle_localpoly_results.csv"))
    ap.add_argument("--tex", default=str(HERE / "oracle_localpoly_table.tex"))
    args = ap.parse_args()

    df, hac, cvdiag = run(args.reps, args.seed)
    df.to_csv(args.out, index=False)
    hac.to_csv(str(Path(args.out).with_name("oracle_hac_sensitivity.csv")), index=False)
    cvdiag.to_csv(str(Path(args.out).with_name("oracle_cv_diagnostics.csv")), index=False)
    main_tex = Path(args.tex).with_name("oracle_tables_main.tex")
    supp_tex = Path(args.tex).with_name("oracle_tables_supp.tex")
    emit_latex(df, hac, cvdiag, main_tex, supp_tex)

    aff = df[df.response == "affine"]
    print("=" * 78)
    print("ORACLE SIMULATION — affine spillover contrast m(0.75)-m(0.45)")
    print("=" * 78)
    show = ["graph", "estimator", "bandwidth", "abs_bias", "rmse", "med_abserr",
            "coverage95", "se_over_mcsd", "med_cond", "fallback_frac"]
    with pd.option_context("display.width", 220, "display.max_rows", 220):
        print(aff[show].to_string(index=False))
    print("\nCV diagnostics (affine):")
    print(cvdiag[cvdiag.response == "affine"].to_string(index=False))
    print("\nDependence-robust SE sensitivity (affine, LL, h=0.10):")
    print(hac.to_string(index=False))
    print(f"\nwrote {args.out}\nwrote {main_tex}\nwrote {supp_tex}")


if __name__ == "__main__":
    main()
