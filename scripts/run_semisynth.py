#!/usr/bin/env python
"""
Semi-synthetic / real-outcome experiment runner.

v10 changes (THIS REVISION) — venue submission readiness:

  1. --seeds 42,43,44,45,46 : run multiple seeds and aggregate.
     For each seed, the entire pipeline (cohort load → DR-DGNN) runs
     end-to-end. Results are saved per-seed AND aggregated into a single
     JSON with point-estimate mean/median/min/max across seeds.

     Without multi-seed results, ICLR/AAAI reviewers will reject. With
     5+ seeds plus the existing bandwidth/mask sensitivity sweep, the
     paper has 2–3 robustness axes — that's the bar.

  2. --placebo now uses PATIENT-LEVEL permutation, not per-step. The old
     per-step shuffle broke the time dependence and made placebo look
     artificially "clean". v10 permutes the patient axis ONCE, keeping
     each patient's full time-series intact but reassigning whose
     trajectory belongs to whom. This is the correct null.

  3. --mask-sens runs the same panel with 4 different mask coverages.
     Replaces the manual `--set ...` loop for the mask sensitivity figure.

  4. Per-seed results write to outputs/{name}_seed{seed}.json
     Aggregate writes to outputs/{name}_AGGREGATE.json
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
import yaml

from oa_drdgnn.data.mimic_loader import load_mimic_panel
from oa_drdgnn.estimators.baselines import run_baselines
from oa_drdgnn.estimators.conformal import sate_conformal
from oa_drdgnn.estimators.dr_estimator import run_dr_dgnn
from oa_drdgnn.evaluate.metrics import pretty_print_summary, summarize_estimates
from oa_drdgnn.utils.logging import Logger
from oa_drdgnn.data.exposure import exposure_mean
from oa_drdgnn.data.placebo import apply_placebo
from oa_drdgnn.data.overlap_policy import (
    compute_policy_targets_for_config,
    save_policy_targets,
    load_policy_targets,
)


def _deep_set(cfg: dict, path: str, value: str):
    keys = path.split(".")
    cur = cfg
    for k in keys[:-1]:
        cur = cur.setdefault(k, {})
    v = value
    if v.lower() in ("true", "false"):
        v = v.lower() == "true"
    elif (v.startswith("[") and v.endswith("]")) or (v.startswith("{") and v.endswith("}")):
        try:
            import json
            v = json.loads(v)
        except Exception:
            pass
    else:
        try:
            v = int(v)
        except ValueError:
            try:
                v = float(v)
            except ValueError:
                pass
    cur[keys[-1]] = v


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/semi_synthetic.yaml")
    p.add_argument("--set", action="append", nargs="+", default=[],
                   help="Override config values, e.g. --set data.mimic_path=/path")
    p.add_argument("--simulate-outcome", action="store_true",
                   help="Simulate outcome on top of real graph (M3).")
    p.add_argument("--real-outcome", action="store_true",
                   help="Use real HAI outcomes (M4).")
    p.add_argument("--bw-sens", action="store_true",
                   help="Run DR-DGNN at multiple kernel bandwidths.")
    p.add_argument("--bw-grid", type=str, default="0.5,1.0,2.0",
                   help="Comma-separated multipliers of base bandwidth.")
    p.add_argument("--placebo", action="store_true",
                   help="Patient-level treatment permutation (placebo test).")
    # v10 NEW:
    p.add_argument("--seeds", type=str, default="42",
                   help="Comma-separated list of run/model seeds. Default just runs seed=42. "
                        "For M3 these also define cohort seeds; for M4 the cohort can be fixed "
                        "with --fixed-cohort-seed or data.fixed_cohort_seed.")
    p.add_argument("--fixed-cohort-seed", type=int, default=None,
                   help="For real-outcome M4, keep the sampled cohort fixed at this data seed "
                        "while --seeds only changes model initialization and cross-fitting splits.")
    p.add_argument("--allow-real-stabilized-main", action="store_true",
                   help="By default M4 reports raw DR as the main estimate and keeps stabilized DR "
                        "only as diagnostics. Set this flag to preserve config-level stabilized "
                        "DR replacement for real-outcome runs.")
    p.add_argument("--placebo-type", default="patient_perm",
                   choices=["patient_perm", "future_treatment", "graph_randomized"],
                   help="Placebo transformation to apply when --placebo is set.")
    p.add_argument("--future-placebo-lag", type=int, default=1,
                   help="Lag for --placebo-type future_treatment.")
    p.add_argument("--save-policy-targets", default=None,
                   help="Save overlap-policy targets computed before placebo to this pickle file.")
    p.add_argument("--load-policy-targets", default=None,
                   help="Load locked overlap-policy targets from this pickle file.")
    p.add_argument("--lock-policy-targets", action="store_true",
                   help="Use loaded/saved policy targets for the run. Intended for real-vs-placebo comparability.")
    p.add_argument("--mask-sens", action="store_true",
                   help="Run with multiple mask coverages (for M4 robustness figure).")
    p.add_argument("--mask-grid", type=str, default="0.15,0.30,0.45,0.60",
                   help="Comma-separated mask coverage values.")
    return p.parse_args()


def _detect_binary_y(panel) -> bool:
    y = panel.Y.flatten()
    y = y[~torch.isnan(y)] if torch.is_tensor(y) else y
    if torch.is_tensor(y):
        uniq = torch.unique(y)
        return bool(torch.all((uniq.abs() < 1e-6) | (uniq.abs().sub(1).abs() < 1e-6)))
    return False


def _patient_level_placebo(panel) -> None:
    """
    v10: Patient-level placebo permutation.

    The previous implementation independently permuted A at each time step,
    which destroys both the causal-link (good) AND the within-patient time
    structure (bad — makes the placebo "too clean"). The correct null
    permutes the patient axis once, keeping each patient's entire time
    series intact but reassigning whose covariates pair with whose
    treatment trajectory.
    """
    print("\n[PLACEBO] Patient-level permutation of treatment trajectories...")
    perm = torch.randperm(panel.n_nodes)
    # Permute A across patients (keeping time structure intact)
    panel.A = panel.A[:, perm].clone()
    # Recompute g (exposure) — note that g is computed on the original
    # graph but with permuted A, so the causal link from X to A is broken
    # but the spatial structure (graph) and temporal structure (within
    # patient) are preserved.
    g_new = torch.zeros_like(panel.g)
    for t in range(panel.n_timesteps):
        g_new[t] = exposure_mean(panel.A[t], panel.edge_idx[t])
    panel.g = g_new
    print(f"[PLACEBO] Patient permutation applied. Time structure preserved.")
    print(f"[PLACEBO] Expected: DATE ≈ 0 within 2 SE for a properly calibrated estimator.\n")


def _run_bw_sensitivity(panel, cfg, multipliers):
    """Bandwidth sensitivity for DR-DGNN."""
    print("\n" + "=" * 72)
    print(f"[bw sensitivity] running DR-DGNN at {len(multipliers)} bandwidths")
    print("=" * 72)

    base_bw = cfg["estimator"].get("kernel_bandwidth", None)
    if base_bw is not None:
        base_bw = float(base_bw)
    else:
        g_obs = panel.g.flatten().numpy()
        g_obs = g_obs[~np.isnan(g_obs)]
        base_bw = max(0.10, 1.06 * np.std(g_obs) * len(g_obs) ** (-1 / 5))

    results = {}
    for m in multipliers:
        h = float(base_bw * m)
        print(f"\n[bw_sens] === bandwidth h = {h:.4f}  (×{m}) ===")
        cfg_local = copy.deepcopy(cfg)
        cfg_local["estimator"]["kernel_bandwidth"] = h
        est = run_dr_dgnn(panel, cfg_local)
        results[m] = {
            "h": h,
            "DATE": {gl: est.DATE[gl]["dr"] for gl in est.DATE},
            "TATE": est.TATE["dr"] if est.TATE else None,
        }
        del est

    print("\n  bw_mult |  bw    | " +
          " | ".join(f"g={gl:.2f}" for gl in sorted(results[multipliers[0]]["DATE"].keys())) +
          " |  TATE  ")
    for m in multipliers:
        r = results[m]
        row = f"   ×{m:.2f}  | {r['h']:.3f} | "
        row += " | ".join(f"{r['DATE'][gl]:+.4f}" for gl in sorted(r["DATE"].keys()))
        row += f" | {r['TATE']:+.4f}" if r['TATE'] is not None else " |   --  "
        print(row)
    return results


def _run_mask_sensitivity(panel, cfg, mask_values, simulate_outcome):
    """
    v10 NEW: Mask sensitivity — re-mask the panel at different coverages
    and re-run. This produces the robustness table that M4 needs.

    Implementation: we modify panel.mask by randomly setting (1-mc) fraction
    of cells to 0, then re-run baselines + DR-DGNN.
    """
    print("\n" + "=" * 72)
    print(f"[mask sensitivity] running at {len(mask_values)} mask coverages")
    print("=" * 72)

    original_mask = panel.mask.clone()
    rng = np.random.default_rng(int(cfg.get("model_seed", cfg["experiment"].get("model_seed", cfg["experiment"]["seed"]))))

    results = {}
    for mc in mask_values:
        print(f"\n[mask_sens] === target mask coverage = {mc:.2f} ===")
        # Start from the natural mask (admission window) and randomly drop
        # to hit the target coverage.
        natural_mask = original_mask.numpy()
        n_active = int(natural_mask.sum())
        n_target = int(mc * natural_mask.size)
        if n_target < n_active:
            # Need to drop (n_active - n_target) cells
            active_idx = np.argwhere(natural_mask > 0.5)
            drop_n = n_active - n_target
            drop_choice = rng.choice(len(active_idx), size=drop_n, replace=False)
            new_mask = natural_mask.copy()
            for di in drop_choice:
                t, n = active_idx[di]
                new_mask[t, n] = 0.0
            panel.mask = torch.from_numpy(new_mask.astype(np.float32))
        actual_mc = float(panel.mask.mean())
        print(f"[mask_sens] actual mask coverage = {actual_mc:.4f}")

        bl = run_baselines(panel, cfg["baselines"]["run"])
        est = run_dr_dgnn(panel, cfg)
        results[mc] = {
            "actual_coverage": actual_mc,
            "baselines": {k: {"DATE": v["DATE"], "se": v["se"]} for k, v in bl.items()},
            "DATE": {gl: {"dr": est.DATE[gl]["dr"], "se": est.DATE[gl]["se_dr"]}
                     for gl in est.DATE},
            "TATE": {"dr": est.TATE["dr"], "se": est.TATE["se_dr"]} if est.TATE else None,
        }
        del est

    panel.mask = original_mask  # restore

    print("\n  mask | " +
          " | ".join(f"DATE g={gl}" for gl in cfg["estimator"]["exposure_levels"]) +
          " |  TATE")
    for mc in mask_values:
        r = results[mc]
        row = f"  {mc:.2f} | "
        row += " | ".join(f"{r['DATE'][gl]['dr']:+.4f}" for gl in cfg["estimator"]["exposure_levels"])
        row += f" | {r['TATE']['dr']:+.4f}" if r['TATE'] is not None else " |   --  "
        print(row)
    return results



def _prepare_seeded_cfg(base_cfg: dict, args, run_seed: int, use_simulated: bool) -> dict:
    """
    Prepare one run configuration.

    M3 semi-synthetic:
        run_seed == data seed == model seed, because each seed is a legitimate
        robustness draw of the semi-synthetic cohort / outcome.

    M4 real-outcome:
        cohort seed must be fixed; run_seed only changes model initialization
        and cross-fitting splits. This prevents real-outcome multi-seed results
        from mixing different sampled cohorts.
    """
    cfg = copy.deepcopy(base_cfg)
    run_seed = int(run_seed)

    cfg.setdefault("experiment", {})
    cfg.setdefault("data", {})
    cfg.setdefault("estimator", {})

    if use_simulated:
        data_seed = run_seed
    else:
        if args.fixed_cohort_seed is not None:
            data_seed = int(args.fixed_cohort_seed)
        else:
            data_seed = int(
                cfg["data"].get(
                    "fixed_cohort_seed",
                    cfg["data"].get("seed", run_seed),
                )
            )
        cfg["data"]["fixed_cohort_seed"] = data_seed

        # In real-outcome M4, raw DR should be the reported main estimate.
        # Stabilized DR can still be computed and stored as diagnostic fields
        # (`dr_stabilized`, `dr_raw`) but should not replace `dr`, because
        # M4 has no oracle truth and g-computation can be miscalibrated.
        if not getattr(args, "allow_real_stabilized_main", False):
            st_cfg = cfg["estimator"].setdefault("stabilized_dr", {})
            if st_cfg:
                st_cfg["replace_dr"] = False

    model_seed = run_seed

    cfg["data"]["seed"] = int(data_seed)
    cfg["experiment"]["seed"] = int(model_seed)
    cfg["experiment"]["run_seed"] = int(run_seed)
    cfg["experiment"]["data_seed"] = int(data_seed)
    cfg["experiment"]["model_seed"] = int(model_seed)
    cfg["model_seed"] = int(model_seed)

    return cfg


def _run_single_seed(cfg, args, seed, use_simulated):
    """Run the entire pipeline for one run/model seed and return the results dict."""
    print(f"\n{'='*72}\nRUN seed = {seed}\n{'='*72}\n")
    cfg = _prepare_seeded_cfg(cfg, args, int(seed), use_simulated)

    run_seed = int(cfg["experiment"].get("run_seed", seed))
    data_seed = int(cfg["experiment"].get("data_seed", cfg["data"].get("seed", seed)))
    model_seed = int(cfg["experiment"].get("model_seed", cfg.get("model_seed", seed)))

    torch.manual_seed(model_seed)
    np.random.seed(model_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(model_seed)

    if use_simulated:
        print(f"[seed-control] M3: data_seed={data_seed}, model_seed={model_seed}")
    else:
        print(f"[seed-control] M4: fixed cohort data_seed={data_seed}, model_seed={model_seed}")
        st_cfg = cfg.get("estimator", {}).get("stabilized_dr", {}) or {}
        if st_cfg.get("enabled", False):
            print(f"[seed-control] M4 stabilized DR diagnostic mode: replace_dr={st_cfg.get('replace_dr', True)}")

    logger = Logger(
        use_wandb=cfg["experiment"].get("use_wandb", False),
        project=cfg["experiment"]["name"],
        name=f"{cfg['experiment']['name']}_seed{run_seed}",
        output_dir=cfg["experiment"]["output_dir"],
    )

    print("\n[1/3] Loading MIMIC-IV panel ...")
    panel = load_mimic_panel(cfg["data"], simulate_outcome=use_simulated)
    print(f"   panel: N={panel.n_nodes}, T={panel.n_timesteps}, d={panel.covariate_dim}")

    fixed_policy_targets = None
    if args.load_policy_targets:
        fixed_policy_targets = load_policy_targets(args.load_policy_targets)
        print(f"[policy-lock] loaded {len(fixed_policy_targets)} policy target(s) from {args.load_policy_targets}")

    # Save policy targets BEFORE placebo so real and placebo can estimate the same policy target.
    if args.save_policy_targets:
        targets_to_save = compute_policy_targets_for_config(
            panel.g.detach().cpu().numpy(),
            panel.mask.detach().cpu().numpy(),
            cfg.get("estimator", {}),
        )
        save_policy_targets(targets_to_save, args.save_policy_targets)
        print(f"[policy-lock] saved {len(targets_to_save)} policy target(s) to {args.save_policy_targets}")
        if args.lock_policy_targets and fixed_policy_targets is None:
            fixed_policy_targets = targets_to_save

    if args.lock_policy_targets and fixed_policy_targets is None:
        raise SystemExit("--lock-policy-targets requires --load-policy-targets or --save-policy-targets")

    if args.placebo:
        print(f"[PLACEBO] applying placebo_type={args.placebo_type}")
        apply_placebo(panel, placebo_type=args.placebo_type, seed=model_seed, future_lag=args.future_placebo_lag)

    is_binary = _detect_binary_y(panel)
    mask = panel.mask
    if torch.is_tensor(mask):
        y_masked = panel.Y[mask > 0.5]
        y_mean = float(y_masked.mean()) if y_masked.numel() > 0 else 0.0
        n_valid = int((mask > 0.5).sum())
        n_positive = int((panel.Y * mask).sum())
    else:
        y_mean = float(panel.Y.mean())
        n_valid = int(panel.Y.numel())
        n_positive = int(panel.Y.sum())
    y_mean_naive = float(panel.Y.flatten().mean())

    print(f"   y_mean(in mask) = {y_mean:.4f}  n_valid={n_valid}  n_positive={n_positive}")

    sanity_cfg = cfg.get("sanity", {})
    raise_on_oob = bool(sanity_cfg.get("raise_on_oob_for_binary_y", False))
    max_w_clip = float(cfg["estimator"].get("max_weight_clip", 20.0))

    print("\n[2/3] Running baselines ...")
    bl = run_baselines(panel, cfg["baselines"]["run"])
    for name, res in bl.items():
        print(f"   {name}: DATE={res['DATE']:.4f}  se={res['se']:.4f}")

    print("\n[3/3] Running DR-DGNN ...")
    if cfg["experiment"]["device"] == "cuda" and not torch.cuda.is_available():
        cfg["experiment"]["device"] = "cpu"
    est = run_dr_dgnn(panel, cfg, fixed_policy_targets=fixed_policy_targets)

    summary = summarize_estimates(
        {"DATE": est.DATE, "SATE": est.SATE, "TATE": est.TATE, "POLICY": getattr(est, "POLICY", {})},
        panel.ground_truth,
    )
    pretty_print_summary(
        summary, f"DR-DGNN (seed={run_seed}; data_seed={data_seed}; model_seed={model_seed})",
        y_kind="binary" if is_binary else "continuous",
        y_mean=y_mean,
        max_w_clip=max_w_clip,
        raise_on_violation=raise_on_oob and is_binary,
    )

    bw_sens_results = None
    if args.bw_sens:
        mults = [float(x) for x in args.bw_grid.split(",")]
        bw_sens_results = _run_bw_sensitivity(panel, cfg, mults)

    mask_sens_results = None
    if args.mask_sens:
        mvals = [float(x) for x in args.mask_grid.split(",")]
        mask_sens_results = _run_mask_sensitivity(panel, cfg, mvals, use_simulated)

    all_results = {
        "seed": int(run_seed),
        "run_seed": int(run_seed),
        "data_seed": int(data_seed),
        "model_seed": int(model_seed),
        "fixed_cohort_seed": int(data_seed) if not use_simulated else None,
        "baselines": bl,
        "dr_dgnn": {"DATE": est.DATE, "SATE": est.SATE, "TATE": est.TATE,
                    "POLICY": getattr(est, "POLICY", {}),
                    "summary": summary,
                    "diagnostics": getattr(est, "diagnostics", {})},
        "ground_truth": panel.ground_truth,
        "y_stats": {"is_binary": is_binary, "y_mean": y_mean,
                    "y_mean_naive": y_mean_naive,
                    "n_valid": n_valid, "n_positive": n_positive,
                    "mask_coverage": float(mask.mean())},
        "outcome_mode": 'SIMULATED (M3)' if use_simulated else 'REAL (M4)',
        "policy_targets": {
            "locked": bool(fixed_policy_targets is not None),
            "loaded_from": args.load_policy_targets,
            "saved_to": args.save_policy_targets,
            "placebo_type": args.placebo_type if args.placebo else None,
        },
    }
    if bw_sens_results is not None:
        all_results["bandwidth_sensitivity"] = bw_sens_results
    if mask_sens_results is not None:
        all_results["mask_sensitivity"] = mask_sens_results

    out_suffix = "M4" if not use_simulated else "M3"
    placebo_tag = "_placebo" if args.placebo else ""
    out_name = f"semisynth_{out_suffix}_results_seed{run_seed}{placebo_tag}.json"
    logger.save_results(all_results, out_name)
    logger.finish()
    return all_results


def _truth_lookup(container, key):
    if container is None:
        return None
    if key in container:
        return container[key]
    skey = str(key)
    if skey in container:
        return container[skey]
    try:
        fkey = float(key)
        if fkey in container:
            return container[fkey]
        if str(fkey) in container:
            return container[str(fkey)]
    except Exception:
        pass
    return None


def _aggregate_across_seeds(per_seed_results, use_simulated):
    """
    Aggregate multi-seed results using each seed's own ground truth.

    The earlier runner used the first seed's semi-synthetic truth for every
    seed. That is invalid when each seed draws a different patient cohort.
    This implementation computes bias, RMSE, and coverage per seed first and
    then averages them.
    """
    print("\n" + "=" * 72)
    print(f"[AGGREGATE] across {len(per_seed_results)} seeds")
    print("=" * 72)

    seeds = sorted([int(r["seed"]) for r in per_seed_results])
    g_levels = sorted(per_seed_results[0]["dr_dgnn"]["DATE"].keys(), key=float)
    agg = {"seeds": seeds, "DATE": {}, "SATE": {}, "TATE": {}, "baselines": {}}
    n_seeds = len(per_seed_results)

    def _entry(ests, ses, truths=None, extra=None):
        ests = np.asarray(ests, dtype=float)
        ses = np.asarray(ses, dtype=float)
        out = {
            "mean": float(np.nanmean(ests)),
            "median": float(np.nanmedian(ests)),
            "std_across_seeds": float(np.nanstd(ests, ddof=1)) if len(ests) > 1 else 0.0,
            "min": float(np.nanmin(ests)),
            "max": float(np.nanmax(ests)),
            "per_seed_estimates": ests.tolist(),
            "per_seed_ses": ses.tolist(),
            "mean_se": float(np.nanmean(ses)),
        }
        if truths is not None:
            truths = np.asarray(truths, dtype=float)
            bias = ests - truths
            covered = np.abs(bias) <= 1.96 * ses
            out.update({
                "per_seed_truths": truths.tolist(),
                "mean_truth": float(np.nanmean(truths)),
                "truth": float(np.nanmean(truths)),
                "per_seed_bias": bias.tolist(),
                "mean_bias": float(np.nanmean(bias)),
                "bias_mean": float(np.nanmean(bias)),
                "median_abs_bias": float(np.nanmedian(np.abs(bias))),
                "rmse": float(np.sqrt(np.nanmean(bias ** 2))),
                "coverage_95": float(np.nanmean(covered)),
                "bias_over_mean_se": float(abs(np.nanmean(bias)) / max(np.nanmean(ses), 1e-12)),
            })
        if extra:
            out.update(extra)
        return out

    # DATE
    for gl in g_levels:
        ests = [r["dr_dgnn"]["DATE"][gl]["dr"] for r in per_seed_results]
        ses = [r["dr_dgnn"]["DATE"][gl]["se_dr"] for r in per_seed_results]
        truths = None
        if use_simulated:
            truths = [_truth_lookup(r.get("ground_truth", {}).get("DATE", {}), gl) for r in per_seed_results]
        agg["DATE"][str(gl)] = _entry(ests, ses, truths)

    # TATE
    t_ests = [r["dr_dgnn"]["TATE"]["dr"] for r in per_seed_results]
    t_ses = [r["dr_dgnn"]["TATE"]["se_dr"] for r in per_seed_results]
    t_truths = [r.get("ground_truth", {}).get("TATE") for r in per_seed_results] if use_simulated else None
    agg["TATE"] = _entry(t_ests, t_ses, t_truths)

    # SATE
    sate_keys = list(per_seed_results[0]["dr_dgnn"].get("SATE", {}).keys())
    for sk in sate_keys:
        ests = [r["dr_dgnn"]["SATE"][sk]["dr"] for r in per_seed_results]
        ses = [r["dr_dgnn"]["SATE"][sk]["se_dr"] for r in per_seed_results]
        truths = None
        if use_simulated:
            truths = [_truth_lookup(r.get("ground_truth", {}).get("SATE", {}), sk) for r in per_seed_results]
        extras = {}
        if all("trimmed_dr" in r["dr_dgnn"]["SATE"][sk] for r in per_seed_results):
            extras["per_seed_trimmed_estimates"] = [r["dr_dgnn"]["SATE"][sk]["trimmed_dr"] for r in per_seed_results]
            extras["trimmed_mean"] = float(np.nanmean(extras["per_seed_trimmed_estimates"]))
            extras["trimmed_mean_se"] = float(np.nanmean([r["dr_dgnn"]["SATE"][sk].get("trimmed_se", np.nan) for r in per_seed_results]))
        agg["SATE"][sk] = _entry(ests, ses, truths, extras)

    # Overlap-adaptive policy estimands
    policy_keys = list(per_seed_results[0]["dr_dgnn"].get("POLICY", {}).keys())
    if policy_keys:
        agg["POLICY"] = {}
        for pk in policy_keys:
            ests = [r["dr_dgnn"]["POLICY"][pk]["dr"] for r in per_seed_results]
            ses = [r["dr_dgnn"]["POLICY"][pk]["se_dr"] for r in per_seed_results]
            truths = None
            if use_simulated:
                truths = [_truth_lookup(r.get("ground_truth", {}).get("POLICY", {}), pk) for r in per_seed_results]
            extras = {}
            # Carry policy metadata from the first seed for convenience.
            first_meta = per_seed_results[0]["dr_dgnn"]["POLICY"][pk].get("policy_metadata")
            if first_meta is not None:
                extras["policy_metadata_seed0"] = first_meta
            agg["POLICY"][pk] = _entry(ests, ses, truths, extras)

    # Baselines
    for bname in per_seed_results[0]["baselines"]:
        ests = [r["baselines"][bname]["DATE"] for r in per_seed_results]
        ses = [r["baselines"][bname]["se"] for r in per_seed_results]
        agg["baselines"][bname] = _entry(ests, ses)

    print("\n  DATE across seeds:")
    print(f"    {'g':>6} | {'mean':>10} | {'truth':>10} | {'bias':>10} | {'rmse':>10} | {'cov95':>7}")
    for gl in sorted(agg["DATE"].keys(), key=float):
        row = agg["DATE"][gl]
        truth = row.get("mean_truth")
        bias = row.get("mean_bias")
        rmse = row.get("rmse")
        cov = row.get("coverage_95")
        print(f"    {float(gl):>6.2f} | {row['mean']:>+10.4f} | "
              f"{truth if truth is not None else float('nan'):>10.4f} | "
              f"{bias if bias is not None else float('nan'):>+10.4f} | "
              f"{rmse if rmse is not None else float('nan'):>10.4f} | "
              f"{cov if cov is not None else float('nan'):>7.2f}")
    return agg


def main():
    args = parse_args()
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    flat_overrides = [kv for group in args.set for kv in group]
    for kv in flat_overrides:
        k, v = kv.split("=", 1)
        _deep_set(cfg, k, v)

    cfg.setdefault("data", {})["exposure_levels"] = list(
        cfg["estimator"]["exposure_levels"]
    )
    est_cfg = cfg["estimator"]
    if "sate_g_high" in est_cfg and "sate_g_low" in est_cfg:
        cfg["data"]["sate_pair"] = [
            float(est_cfg["sate_g_high"]),
            float(est_cfg["sate_g_low"]),
        ]
    if "tate_g_treat" in est_cfg and "tate_g_ctrl" in est_cfg:
        cfg["data"]["tate_pair"] = [
            float(est_cfg["tate_g_treat"]),
            float(est_cfg["tate_g_ctrl"]),
        ]
    if "overlap_policy" in est_cfg:
        cfg["data"]["overlap_policy"] = dict(est_cfg.get("overlap_policy", {}))
    if "overlap_policy_grid" in est_cfg:
        cfg["data"]["overlap_policy_grid"] = list(est_cfg.get("overlap_policy_grid", []) or [])

    print(yaml.safe_dump(cfg, sort_keys=False))

    use_simulated = args.simulate_outcome or not args.real_outcome
    if not args.simulate_outcome and not args.real_outcome:
        print("[info] defaulting to simulated outcome (M3).")
    mode_tag = 'SIMULATED (M3)' if use_simulated else 'REAL (M4)'
    print(f"[info] outcome mode: {mode_tag}")

    seeds = [int(s.strip()) for s in args.seeds.split(",")]
    print(f"[info] running {len(seeds)} seed(s): {seeds}")

    per_seed_results = []
    for seed in seeds:
        result = _run_single_seed(cfg, args, seed, use_simulated)
        per_seed_results.append(result)

    if len(seeds) > 1:
        aggregate = _aggregate_across_seeds(per_seed_results, use_simulated)
        # Save aggregate
        out_dir = Path(cfg["experiment"]["output_dir"])
        out_dir.mkdir(exist_ok=True, parents=True)
        suffix = "M4" if not use_simulated else "M3"
        placebo_tag = "_placebo" if args.placebo else ""
        agg_path = out_dir / f"semisynth_{suffix}_AGGREGATE{placebo_tag}.json"
        with open(agg_path, "w") as f:
            json.dump(aggregate, f, indent=2, default=str)
        print(f"\n[aggregate] saved to {agg_path}")


if __name__ == "__main__":
    main()