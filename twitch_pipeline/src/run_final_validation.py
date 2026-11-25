from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np

from bns.benchmark_utils import parse_seed_spec, save_rows, stable_seed
from bns.correction_shrinkage import build_global_ridge_shrinkage_components
from bns.data import load_twitch_domain, make_synthetic_domain
from bns.dgp import semisynthetic_dgp, truth_contrast
from bns.estimators import endpoint_support_diagnostics
from bns.final_validation import cov_eb_adaptive_lambda
from bns.graph import cluster_diagnostics, graph_diagnostics, louvain_graph_clusters
from bns.phase_diagram import misspecification_diagnostics, with_misspecification_strength

DEFAULT_DOMAINS = ["DE", "EN", "ES", "FR", "PT", "RU"]
SOURCE = {"DE", "EN", "ES"}
CANONICAL_INDEX = {d: i for i, d in enumerate(DEFAULT_DOMAINS)}
DGP_NAMESPACE = "dgp"
FOLD_NAMESPACE = "nuisance_fold_v1"


def parse_args():
    p = argparse.ArgumentParser(description="v17 manuscript-grade final validation")
    p.add_argument("--data-root", default="data/raw/twitch")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--synthetic-n", type=int, default=500)
    p.add_argument("--domains", nargs="+", default=DEFAULT_DOMAINS)
    p.add_argument("--scaler-domains", nargs="+", default=DEFAULT_DOMAINS)
    p.add_argument("--n-nodes-max", type=int, default=4000)
    p.add_argument("--seeds", default="50")
    p.add_argument("--rhos", nargs="+", type=float, default=[1.0, 3.0, 6.0])
    p.add_argument("--ego-treatment", type=int, default=1, choices=[0, 1])
    p.add_argument("--g-low", type=float, default=0.30)
    p.add_argument("--g-high", type=float, default=0.70)
    p.add_argument("--bandwidth", type=float, default=0.12)
    p.add_argument("--folds", type=int, default=2)
    p.add_argument("--cluster-size", type=int, default=120)
    p.add_argument("--louvain-resolution", type=float, default=2.0)
    p.add_argument("--causal-weight-clip", type=float, default=80.0)
    p.add_argument("--output", default="results/final_validation_audit_v17_50seed.csv")
    p.add_argument("--fail-fast", action="store_true")
    return p.parse_args()


def _load_base(args, dom: str):
    j = CANONICAL_INDEX.get(dom, 0)
    if args.synthetic:
        return (*make_synthetic_domain(args.synthetic_n, j, 2027), j)
    return (*load_twitch_domain(args.data_root, dom, args.n_nodes_max), j)


def main():
    args = parse_args()
    seeds = parse_seed_spec(args.seeds)
    rhos = sorted({float(x) for x in args.rhos})
    if not rhos:
        raise ValueError("--rhos must be nonempty")
    if min(rhos) < 0:
        raise ValueError("all rhos must be nonnegative")

    print("[v17 final validation] frozen 6-domain confirmation")
    print(f"domains={args.domains} seeds={len(seeds)} rhos={rhos}")
    print("estimators in raw output: plugin, one_step, cov_eb_adaptive; oracle shrinkage is added retrospectively")
    t0 = time.time()

    scaler_bases = {d: _load_base(args, d) for d in args.scaler_domains}
    Xall = np.vstack([scaler_bases[d][2] for d in args.scaler_domains])
    x_mean, x_scale = Xall.mean(axis=0), Xall.std(axis=0)
    x_scale = np.where(x_scale > 1e-8, x_scale, 1.0)

    bases, clusters = {}, {}
    for dom in args.domains:
        if dom in scaler_bases:
            G, ids, X, yobs, j = scaler_bases[dom]
        else:
            G, ids, X, yobs, j = _load_base(args, dom)
        bases[dom] = (G, ids, X, yobs, j)
        clusters[dom] = louvain_graph_clusters(
            G, ids,
            resolution=args.louvain_resolution,
            seed=2027 + CANONICAL_INDEX.get(dom, j),
            isolate_chunk=args.cluster_size,
        )
        cdiag = cluster_diagnostics(G, ids, clusters[dom])
        print(
            f"[clusters] {dom} count={int(cdiag['cluster_count'])} "
            f"median={cdiag['cluster_size_median']:.1f} max={int(cdiag['cluster_size_max'])} "
            f"cross_edge_frac={cdiag['cross_cluster_edge_fraction']:.3f}"
        )

    rows = []
    outpath = Path(args.output)
    for seed in seeds:
        for dom in args.domains:
            G, ids, X, yobs, j = bases[dom]
            try:
                dgp_seed = stable_seed(DGP_NAMESPACE, dom, int(seed))
                anchor = semisynthetic_dgp(
                    G, ids, X,
                    assignment_shift=(CANONICAL_INDEX.get(dom, j) - 2.5) / 1.5,
                    misspecification_strength=1.0,
                    seed=dgp_seed,
                    x_mean=x_mean,
                    x_scale=x_scale,
                )
                fold_seed = stable_seed(FOLD_NAMESPACE, dom, int(seed))
                gdiag = graph_diagnostics(G, ids, anchor["Gexp"])
                sdiag = endpoint_support_diagnostics(
                    anchor, a=args.ego_treatment, g_low=args.g_low,
                    g_high=args.g_high, bandwidth=args.bandwidth,
                )
                anchor_eps = np.asarray(anchor["Y"]) - np.asarray(anchor["mu"])

                for rho in rhos:
                    data = with_misspecification_strength(anchor, rho)
                    eps = np.asarray(data["Y"]) - np.asarray(data["mu"])
                    crn_eps_maxdiff = float(np.max(np.abs(eps - anchor_eps)))
                    mdiag = misspecification_diagnostics(data)
                    comp = build_global_ridge_shrinkage_components(
                        data, clusters[dom],
                        a=args.ego_treatment, g_low=args.g_low, g_high=args.g_high,
                        bandwidth=args.bandwidth, n_folds=args.folds, seed=fold_seed,
                        causal_weight_clip=args.causal_weight_clip,
                    )
                    truth = truth_contrast(data, args.ego_treatment, args.g_low, args.g_high)
                    plugin = float(comp.plugin_estimate)
                    correction = float(comp.correction_estimate)
                    one_step = float(plugin + correction)
                    adaptive_lambda, adaptive_diag = cov_eb_adaptive_lambda(
                        comp.plugin_unit, comp.correction_unit, clusters[dom]
                    )
                    adaptive = float(plugin + adaptive_lambda * correction)
                    pe = float(plugin - truth)
                    oe = float(one_step - truth)
                    ae = float(adaptive - truth)

                    rows.append({
                        "status": "ok",
                        "domain": dom,
                        "role": "source" if dom in SOURCE else "target",
                        "seed": int(seed),
                        "rho": float(rho),
                        "dgp_seed": int(dgp_seed),
                        "fold_seed": int(fold_seed),
                        "truth": float(truth),
                        "plugin_estimate": plugin,
                        "correction_estimate": correction,
                        "one_step_estimate": one_step,
                        "adaptive_lambda": float(adaptive_lambda),
                        "adaptive_estimate": adaptive,
                        "plugin_error": pe,
                        "one_step_error": oe,
                        "adaptive_error": ae,
                        "plugin_squared_error": float(pe * pe),
                        "one_step_squared_error": float(oe * oe),
                        "adaptive_squared_error": float(ae * ae),
                        "plugin_error_times_correction": float(pe * correction),
                        "correction_squared": float(correction * correction),
                        "crn_epsilon_maxdiff": crn_eps_maxdiff,
                        **adaptive_diag,
                        **gdiag,
                        **sdiag,
                        **mdiag,
                        **comp.diagnostics,
                    })
            except Exception as exc:
                if args.fail_fast:
                    raise
                rows.append({
                    "status": "failed", "domain": dom, "seed": int(seed),
                    "rho": np.nan, "error_message": repr(exc),
                })
                print(f"[failed] seed={seed} domain={dom}: {exc}", file=sys.stderr)
            save_rows(rows, outpath)
            print(f"[checkpoint] seed={seed} domain={dom} rows={len(rows)}")

    save_rows(rows, outpath)
    ok = sum(r.get("status") == "ok" for r in rows)
    print(f"\nSaved {len(rows)} rows ({ok} successful) -> {outpath}")
    print(f"Elapsed: {(time.time() - t0)/60:.2f} min")


if __name__ == "__main__":
    main()
