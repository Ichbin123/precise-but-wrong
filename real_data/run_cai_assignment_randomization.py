#!/usr/bin/env python3
"""Conditional first-round assignment re-randomization for Cai et al. (2015).

This is NOT a replacement for the original exposure-permutation code. It permutes
first-round intensive vs simple assignments among *first-round* households in
specified randomization strata, rebuilds second-round egos' exposures from
friend IDs, and refits nuisances + ICI for each draw.

Scientific caveats:
  * Exact randomization inference requires strata to reproduce the actual
    original assignment mechanism, not just a convenient approximation.
  * The conditional sharp null is no effect of the reassigned first-round
    intensity on outcomes of the fixed second-round no-information sample.
  * If unmatched friends are kept fixed, inference conditions on their observed
    assignments and is only a sensitivity analysis unless justified.
  * This does NOT establish which point estimate is closer to the unknown truth.

Usage: from the repository root:
  python real_data/run_cai_assignment_randomization.py \
      --src data/raw/cai2015 --audit-only

  # If verified exact randomization strata are available:
  python real_data/run_cai_assignment_randomization.py \
      --src data/raw/cai2015 --strata-cols village ORIGINAL_STRATUM \
      --reps 199 --out results/real_data/cai2015/assignment_ri

  # Only an approximation/sensitivity analysis (NOT exact design-based RI):
  python real_data/run_cai_assignment_randomization.py \
      --src data/raw/cai2015 --village-only-sensitivity \
      --allow-unmatched-fixed --reps 99 \
      --out results/real_data/cai2015/assignment_ri_sensitivity
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "real_data"))
from build_cai2015 import read  # type: ignore
from run_real_anchoring import build, run_split  # type: ignore


def keys(series: pd.Series) -> pd.Series:
    """Normalize numeric Stata IDs without merging missing IDs into a key."""
    out = series.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    return out.mask(out.isin(["", "<NA>", "nan", "None"]))


def choose_strata(args, roster):
    if args.strata_cols:
        cols = list(dict.fromkeys(["village", *args.strata_cols]))
        mode = "provided_strata_NOT_YET_VERIFIED_EXACT"
    elif args.village_only_sensitivity:
        cols = ["village"]
        mode = "village_only_sensitivity_NOT_EXACT_DESIGN"
    else:
        return None, "audit_only_no_randomization_strata"
    absent = [c for c in cols if c not in roster.columns]
    if absent:
        raise ValueError(f"Randomization stratum columns missing in 0422survey: {absent}")
    if roster[cols].isna().any().any():
        raise ValueError("Missing stratum values in roster; do not silently drop households")
    return cols, mode


def make_design(cfg, src: Path, args):
    survey = read(src, "0422survey")
    edges = read(src, "0422allinforawnet")
    edges = edges.loc[~((edges["network_missname"] == 1) & edges["network_id"].isna())].copy()

    for c in ["id", "delay", "intensive", "village"]:
        if c not in survey:
            raise ValueError(f"0422survey lacks required field {c}")
    for c in ["id", "network_id", "delay", "intensive"]:
        if c not in edges:
            raise ValueError(f"0422allinforawnet lacks required field {c}")
    survey["_key"] = keys(survey["id"])
    if survey["_key"].isna().any() or survey["_key"].duplicated().any():
        raise ValueError("Survey household IDs are missing or not unique")

    analysis_path = Path(args.analysis)
    if not analysis_path.is_absolute():
        analysis_path = ROOT / analysis_path
    if not analysis_path.exists():
        raise FileNotFoundError(
            f"{analysis_path} does not exist. First run: "
            f"python real_data/build_cai2015.py --src {src}"
        )
    analysis = pd.read_csv(analysis_path)
    data, clusters, sample = build(cfg, analysis)
    if "id" not in sample:
        raise ValueError("Analysis file lacks household id; cannot rebuild network exposure")
    sample = sample.copy()
    sample["_key"] = keys(sample["id"])
    if sample["_key"].isna().any() or sample["_key"].duplicated().any():
        raise ValueError("Analysis sample household IDs are missing or duplicated")
    sample_idx = pd.Series(np.arange(len(sample)), index=sample["_key"])

    edges["_ego"] = keys(edges["id"])
    edges["_friend"] = keys(edges["network_id"])
    edges = edges[edges["_ego"].isin(sample_idx.index)].copy()
    if edges.empty:
        raise ValueError("No friend rows match the second-round analysis sample")
    edges["_ego_pos"] = edges["_ego"].map(sample_idx).astype(int)
    edges["_preint"] = ((edges["delay"] == 0) & (edges["intensive"] == 1)).astype(int)

    roster = survey.set_index("_key", drop=False)
    friend_delay = edges["_friend"].map(roster["delay"])
    friend_intensive = edges["_friend"].map(roster["intensive"])
    matched = friend_delay.notna() & friend_intensive.notna()
    predicted_preint = ((friend_delay == 0) & (friend_intensive == 1)).astype(int)
    disagree = matched & (predicted_preint.to_numpy() != edges["_preint"].to_numpy())
    if disagree.any():
        examples = edges.loc[disagree, ["id", "network_id", "delay", "intensive"]].head(5)
        raise ValueError(
            f"{int(disagree.sum())} matched friend assignments conflict with survey roster. "
            f"Inspect ID mapping or raw source. Examples:\n{examples.to_string(index=False)}"
        )

    counts = np.bincount(edges["_ego_pos"], minlength=len(sample))
    numer = np.bincount(edges["_ego_pos"], weights=edges["_preint"], minlength=len(sample))
    if (counts == 0).any():
        raise ValueError("Some analysis egos have no named-friend rows")
    reconstructed = numer / counts
    observed = sample[cfg["exposure"]].to_numpy(float)
    max_diff = float(np.max(np.abs(reconstructed - observed)))
    if max_diff > 1e-8:
        raise ValueError(
            f"Rebuilt observed exposure disagrees with analysis CSV (max difference={max_diff:.6g}). "
            "Do not run RI until the network mapping is repaired."
        )

    strata_cols, mode = choose_strata(args, survey)
    first = survey.loc[(survey["delay"] == 0) & survey["intensive"].isin([0, 1])].copy()
    first = first.sort_values("_key").reset_index(drop=True)
    first_keys = pd.Series(np.arange(len(first)), index=first["_key"])
    edge_pos = edges["_friend"].map(first_keys).fillna(-1).astype(int).to_numpy()
    first_assign = first["intensive"].astype(int).to_numpy()
    edge_baseline = edges["_preint"].to_numpy(int)

    if strata_cols is None:
        blocks = []
        n_movable = 0
    else:
        # All first-round households, including those who are not named as friends,
        # must be included in the assignment mechanism.
        if first[strata_cols].isna().any().any():
            raise ValueError("Missing randomization stratum in first-round households")
        blocks = [np.asarray(idx, dtype=int) for idx in first.groupby(strata_cols, dropna=False, sort=True).indices.values()]
        n_movable = sum(len(idx) for idx in blocks if 0 < first_assign[idx].sum() < len(idx))

    report = {
        "n_survey": int(len(survey)),
        "n_first_round": int(len(first)),
        "n_second_round_analysis": int(len(sample)),
        "n_named_friend_edges": int(len(edges)),
        "n_unmatched_edges": int((~matched).sum()),
        "n_unmatched_first_round_intensive_edges": int(((~matched) & (edges["_preint"] == 1)).sum()),
        "n_first_round_friend_edges": int((edge_pos >= 0).sum()),
        "observed_exposure_max_abs_diff": max_diff,
        "strata_columns": strata_cols,
        "strata_mode": mode,
        "n_strata": len(blocks),
        "n_swappable_strata": int(sum(0 < first_assign[idx].sum() < len(idx) for idx in blocks)),
        "n_households_in_swappable_strata": int(n_movable),
        "n_sample_exposure_zero": int(np.isclose(observed, cfg["g_lo"]).sum()),
        "n_sample_exposure_target": int(np.isclose(observed, cfg["g_hi"]).sum()),
        "sample_exposure_sd": float(np.std(observed)),
    }
    return data, clusters, sample, edges, first_assign, edge_pos, edge_baseline, blocks, counts, report


def rerandomized_exposure(rng, first_assign, edge_pos, edge_baseline, blocks, ego_pos, counts):
    new_assign = first_assign.copy()
    for idx in blocks:
        new_assign[idx] = rng.permutation(first_assign[idx])
    edge_new = edge_baseline.copy()
    mask = edge_pos >= 0
    edge_new[mask] = new_assign[edge_pos[mask]]
    num = np.bincount(ego_pos, weights=edge_new, minlength=len(counts))
    return num / counts, new_assign


def get_stats(rows, picks, cfg, arm):
    raw = pd.DataFrame(rows)
    sel = pd.DataFrame(picks)
    ref = raw[(raw["estimator"] == "OA-HT") & np.isclose(raw["bandwidth"], cfg["reference_bandwidth"])]
    gd = sel[sel["rule"] == "design-guarded ICI"]
    if len(ref) != 1 or len(gd) != 1:
        raise RuntimeError(f"Unexpected number of OA-HT / guarded picks in arm={arm}")
    output = {}
    for name, rec in [("OA-HT", ref.iloc[0]), ("design-guarded ICI", gd.iloc[0])]:
        est = float(rec["estimate"])
        se = float(rec["se_cluster"])
        if not np.isfinite(est) or not np.isfinite(se) or se <= 0:
            raise ValueError(f"Invalid estimate or cluster SE for {name}, arm={arm}: {est}, {se}")
        output[name] = {"estimate": est, "se": se, "t": est / se}
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", default="data/raw/cai2015", help="Folder with 0422survey and 0422allinforawnet")
    p.add_argument("--config", default="real_data/cai2015.yaml")
    p.add_argument("--analysis", default="data/raw/cai2015/cai2015_analysis.csv")
    p.add_argument("--out", default="results/real_data/cai2015/assignment_ri")
    p.add_argument("--audit-only", action="store_true", help="Inspect IDs and assignment strata without permutations")
    p.add_argument("--strata-cols", nargs="+", help="Actual ORIGINAL assignment strata, plus village")
    p.add_argument("--village-only-sensitivity", action="store_true", help="Approximate village-only reallocation; NOT exact design RI")
    p.add_argument("--allow-unmatched-fixed", action="store_true", help="Keep unmatched friends' assignments fixed; conditional sensitivity")
    p.add_argument("--reps", type=int, default=199)
    p.add_argument("--seed", type=int, default=2027, help="Monte Carlo assignment RNG seed")
    p.add_argument("--split-seed", type=int, default=1000, help="Keep nuisance cross-fit split seed fixed across draws")
    p.add_argument("--arms", type=int, nargs="+", default=[0, 1])
    a = p.parse_args()
    if a.reps < 1:
        p.error("--reps must be positive")
    if a.strata_cols and a.village_only_sensitivity:
        p.error("Choose --strata-cols OR --village-only-sensitivity")

    src = Path(a.src)
    if not src.is_absolute(): src = ROOT / src
    cfgp = Path(a.config)
    if not cfgp.is_absolute(): cfgp = ROOT / cfgp
    cfg = yaml.safe_load(cfgp.read_text())
    (data, clusters, sample, edges, first_assign, edge_pos,
     edge_baseline, blocks, counts, report) = make_design(cfg, src, a)

    out = Path(a.out)
    if not out.is_absolute(): out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    (out / "audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("Available columns for checking original stratification:")
    print([c for c in read(src, "0422survey").columns if any(k in c.lower() for k in ("strat", "block", "rice", "agpop", "house", "village"))])
    if a.audit_only:
        print("AUDIT ONLY: no randomization or p-values calculated")
        return
    if not blocks:
        raise SystemExit("No randomization strata. Provide --strata-cols with verified original labels, or explicitly use --village-only-sensitivity")
    if report["n_swappable_strata"] == 0:
        raise SystemExit("No strata with both first-round intensive and simple assignments; no useful permutation")
    if report["n_unmatched_edges"] > 0 and not a.allow_unmatched_fixed:
        raise SystemExit(
            f"{report['n_unmatched_edges']} friend edges have IDs not found in the household roster. "
            "Resolve these before exact RI, or explicitly pass --allow-unmatched-fixed for a conditional sensitivity analysis."
        )
    if a.strata_cols:
        print("IMPORTANT: The user must independently verify these are the ACTUAL randomization strata.")
    if a.village_only_sensitivity:
        print("WARNING: Village-only reassignment ignores household-size/rice-area stratification; NOT an exact design p-value.")
    if a.allow_unmatched_fixed:
        print("WARNING: Unmatched friend assignments are held fixed; interpret conditionally.")

    rng = np.random.default_rng(a.seed)
    ego_pos = edges["_ego_pos"].to_numpy(int)
    obs = {}
    for arm in a.arms:
        r, s = run_split(data, clusters, cfg, arm, a.split_seed)
        obs[arm] = get_stats(r, s, cfg, arm)
    samples = []
    perm_g_sds = []
    for b in range(a.reps):
        Gp, new_assign = rerandomized_exposure(rng, first_assign, edge_pos, edge_baseline, blocks, ego_pos, counts)
        if not np.isfinite(Gp).all() or (Gp < 0).any() or (Gp > 1).any():
            raise RuntimeError("Invalid re-randomized exposure")
        # Each stratum preserves its exact original intensive count.
        if any(new_assign[idx].sum() != first_assign[idx].sum() for idx in blocks):
            raise RuntimeError("Assignment counts changed within a randomization stratum")
        d = dict(data)
        d["Gexp"] = Gp
        perm_g_sds.append(float(np.std(Gp)))
        for arm in a.arms:
            r, s = run_split(d, clusters, cfg, arm, a.split_seed)
            for method, stats in get_stats(r, s, cfg, arm).items():
                samples.append({"rep": b + 1, "arm": arm, "method": method,
                                **stats, "g_sd": float(np.std(Gp)),
                                "n_g_low": int(np.isclose(Gp, cfg["g_lo"]).sum()),
                                "n_g_high": int(np.isclose(Gp, cfg["g_hi"]).sum())})
        if (b + 1) % 25 == 0:
            print(f"Completed {b+1}/{a.reps} reassignments", flush=True)

    sims = pd.DataFrame(samples)
    sims.to_csv(out / "randomization_draws.csv", index=False)
    pvals = []
    for arm in a.arms:
        for method, ob in obs[arm].items():
            vals = sims[(sims.arm == arm) & (sims.method == method)]
            for statistic in ("estimate", "t"):
                pvalue = (1 + int((vals[statistic].abs() >= abs(ob[statistic])).sum())) / (1 + len(vals))
                pvals.append({"arm": arm, "method": method, "statistic": statistic,
                              "observed": ob[statistic], "p_value": pvalue,
                              "reps": len(vals), "randomization_mode": report["strata_mode"],
                              "unmatched_edges_fixed": bool(report["n_unmatched_edges"] > 0)})
    pd.DataFrame(pvals).to_csv(out / "pvalues.csv", index=False)
    print(pd.DataFrame(pvals).to_string(index=False))
    print(f"Saved: {out / 'audit.json'}, {out / 'randomization_draws.csv'}, {out / 'pvalues.csv'}")


if __name__ == "__main__":
    main()
