"""Resolution experiment on the six Twitch graphs: residual anchoring x order x bandwidth.

Reuses the frozen v17 DGP, common-random-number construction, graph-community folds
and nuisance learners. For each (domain, seed, eta) the nuisances are fit once and
all estimators and bandwidths reuse the same cross-fitted predictions.

Outputs
  --output            one row per (domain, seed, eta, bandwidth, estimator)
  --selection-output  one row per (domain, seed, eta, selection rule)
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np

from bns.anchoring import estimate_all, fit_shared_nuisance, select_rules
from bns.benchmark_utils import parse_seed_spec, save_rows, stable_seed
from bns.data import load_twitch_domain, make_synthetic_domain
from bns.dgp import semisynthetic_dgp, truth_contrast
from bns.graph import louvain_graph_clusters
from bns.phase_diagram import with_misspecification_strength

DEFAULT_DOMAINS = ["DE", "EN", "ES", "FR", "PT", "RU"]
CANONICAL_INDEX = {d: i for i, d in enumerate(DEFAULT_DOMAINS)}


def parse_args():
    p = argparse.ArgumentParser(description="anchoring x order x bandwidth resolution experiment")
    p.add_argument("--data-root", default="data/raw/twitch")
    p.add_argument("--synthetic", action="store_true", help="smoke test on synthetic graphs (not for the paper)")
    p.add_argument("--synthetic-n", type=int, default=400)
    p.add_argument("--domains", nargs="+", default=DEFAULT_DOMAINS)
    p.add_argument("--scaler-domains", nargs="+", default=DEFAULT_DOMAINS)
    p.add_argument("--n-nodes-max", type=int, default=4000)
    p.add_argument("--seeds", default="50")
    p.add_argument("--etas", nargs="+", type=float, default=[1.0, 3.0, 6.0])
    p.add_argument("--bandwidths", nargs="+", type=float, default=[0.05, 0.08, 0.12, 0.20, 0.30])
    p.add_argument("--ego-treatment", type=int, default=1, choices=[0, 1])
    p.add_argument("--g-low", type=float, default=0.30)
    p.add_argument("--g-high", type=float, default=0.70)
    p.add_argument("--folds", type=int, default=2)
    p.add_argument("--cluster-size", type=int, default=120)
    p.add_argument("--louvain-resolution", type=float, default=2.0)
    p.add_argument("--causal-weight-clip", type=float, default=80.0)
    p.add_argument("--propensity", choices=["oracle", "learned"], default="oracle")
    p.add_argument("--outcome-basis", choices=["default", "spline"], default="default")
    p.add_argument("--include-ta-ht", action="store_true",
                   help="add the unnormalized target-anchored HT estimator for a 2x2 ablation; "
                        "use DIFFERENT --output paths, because archived completeness expects 7 estimators")
    p.add_argument("--qmax", type=int, default=2)
    p.add_argument("--delta", type=float, default=0.2)
    p.add_argument("--output", default="results/anchoring_resolution_raw.csv")
    p.add_argument("--selection-output", default="results/anchoring_resolution_selection.csv")
    p.add_argument("--fail-fast", action="store_true")
    return p.parse_args()


def _load_base(args, dom):
    j = CANONICAL_INDEX.get(dom, 0)
    if args.synthetic:
        return (*make_synthetic_domain(args.synthetic_n, j, 2027), j)
    return (*load_twitch_domain(args.data_root, dom, args.n_nodes_max), j)


def main():
    args = parse_args()
    seeds = parse_seed_spec(args.seeds)
    t0 = time.time()
    print(f"[anchoring] domains={args.domains} seeds={len(seeds)} etas={args.etas} h={args.bandwidths} "
          f"propensity={args.propensity} basis={args.outcome_basis} synthetic={args.synthetic}")
    scaler = {d: _load_base(args, d) for d in args.scaler_domains}
    Xall = np.vstack([scaler[d][2] for d in args.scaler_domains])
    x_mean, x_scale = Xall.mean(axis=0), Xall.std(axis=0)
    x_scale = np.where(x_scale > 1e-8, x_scale, 1.0)
    bases, clusters = {}, {}
    for dom in args.domains:
        bases[dom] = scaler[dom] if dom in scaler else _load_base(args, dom)
        G, ids, X, yobs, j = bases[dom]
        clusters[dom] = louvain_graph_clusters(G, ids, resolution=args.louvain_resolution,
                                               seed=2027 + CANONICAL_INDEX.get(dom, j),
                                               isolate_chunk=args.cluster_size)
    rows, picks = [], []
    for seed in seeds:
        for dom in args.domains:
            G, ids, X, yobs, j = bases[dom]
            try:
                dgp_seed = stable_seed("dgp", dom, int(seed))
                anchor = semisynthetic_dgp(G, ids, X, assignment_shift=(CANONICAL_INDEX.get(dom, j) - 2.5) / 1.5,
                                           misspecification_strength=1.0, seed=dgp_seed,
                                           x_mean=x_mean, x_scale=x_scale)
                fold_seed = stable_seed("nuisance_fold_v1", dom, int(seed))
                sd_g = float(np.std(anchor["Gexp"]))
                for eta in args.etas:
                    data = with_misspecification_strength(anchor, eta)
                    truth = truth_contrast(data, args.ego_treatment, args.g_low, args.g_high)
                    nu = fit_shared_nuisance(data, clusters[dom], a=args.ego_treatment,
                                             targets=(args.g_low, args.g_high), n_folds=args.folds,
                                             seed=fold_seed, propensity=args.propensity,
                                             outcome_basis=args.outcome_basis)
                    block = []
                    for h in args.bandwidths:
                        for r in estimate_all(nu, clusters[dom], g_lo=args.g_low, g_hi=args.g_high, h=h,
                                              clip=args.causal_weight_clip,
                                              include_ta_ht=args.include_ta_ht):
                            r.update(domain=dom, seed=int(seed), eta=float(eta), truth=float(truth),
                                     error=float(r["estimate"] - truth), sd_g=sd_g, rho_bw=float(h / sd_g),
                                     covered=float(abs(r["estimate"] - truth) <= 1.96 * r["se_cluster"]),
                                     propensity=args.propensity, outcome_basis=args.outcome_basis,
                                     synthetic=bool(args.synthetic))
                            block.append(r)
                    rows.extend(block)
                    for pk in select_rules(block, qmax=args.qmax, delta=args.delta):
                        pk.update(domain=dom, seed=int(seed), eta=float(eta), truth=float(truth),
                                  error=float(pk["estimate"] - truth),
                                  covered=float(abs(pk["estimate"] - truth) <= 1.96 * pk["se_cluster"]))
                        picks.append(pk)
            except Exception as exc:  # pragma: no cover - reported, then optionally re-raised
                if args.fail_fast:
                    raise
                print(f"[failed] seed={seed} domain={dom}: {exc!r}", file=sys.stderr)
            save_rows(rows, Path(args.output))
            save_rows(picks, Path(args.selection_output))
            print(f"[checkpoint] seed={seed} domain={dom} rows={len(rows)} elapsed={(time.time() - t0) / 60:.1f} min")
    print(f"done: {len(rows)} rows -> {args.output}; {len(picks)} picks -> {args.selection_output}")


if __name__ == "__main__":
    main()
