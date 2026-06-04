#!/usr/bin/env python
"""
Main entry point for the M1–M2 synthetic experiment.

Run:  python scripts/run_synthetic.py --config configs/synthetic.yaml
Override config keys directly on the CLI with --set key=value (Hydra-light syntax).
Example:  python scripts/run_synthetic.py --set data.n_nodes=500 model.hidden_dim=128
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Make src/ importable when running from repo root
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch
import yaml

from oa_drdgnn.data.synthetic import generate_synthetic_panel
from oa_drdgnn.estimators.baselines import run_baselines
from oa_drdgnn.estimators.conformal import sate_conformal
from oa_drdgnn.estimators.dr_estimator import run_dr_dgnn
from oa_drdgnn.evaluate.metrics import pretty_print_summary, summarize_estimates
from oa_drdgnn.utils.logging import Logger


def _deep_set(cfg: dict, path: str, value: str):
    """Helper for `--set foo.bar=baz` style overrides."""
    keys = path.split(".")
    cur = cfg
    for k in keys[:-1]:
        cur = cur.setdefault(k, {})
    # try to coerce numeric / bool
    v = value
    if v.lower() in ("true", "false"):
        v = v.lower() == "true"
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
    parser = argparse.ArgumentParser(description="Run synthetic DR-DGNN experiment.")
    parser.add_argument("--config", default="configs/synthetic.yaml")
    parser.add_argument("--set", nargs="*", default=[],
                        help="Override config keys, e.g. --set data.n_nodes=500")
    parser.add_argument("--skip-baselines", action="store_true",
                        help="Run only DR-DGNN, skip baselines.")
    parser.add_argument("--skip-drdgnn", action="store_true",
                        help="Run only baselines, skip DR-DGNN training.")
    return parser.parse_args()


def main():
    args = parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    for kv in args.set:
        if "=" not in kv:
            raise SystemExit(f"--set entries must look like key=value, got: {kv}")
        k, v = kv.split("=", 1)
        _deep_set(cfg, k, v)

    # Keep synthetic ground truth aligned with estimator targets.
    cfg.setdefault("data", {})["exposure_levels"] = list(cfg["estimator"]["exposure_levels"])
    est_cfg = cfg["estimator"]
    if "sate_g_high" in est_cfg and "sate_g_low" in est_cfg:
        cfg["data"]["sate_pair"] = [float(est_cfg["sate_g_high"]), float(est_cfg["sate_g_low"])]
    if "tate_g_treat" in est_cfg and "tate_g_ctrl" in est_cfg:
        cfg["data"]["tate_pair"] = [float(est_cfg["tate_g_treat"]), float(est_cfg["tate_g_ctrl"])]

    print("=" * 70)
    print("Configuration:")
    print(yaml.safe_dump(cfg, sort_keys=False, default_flow_style=False))
    print("=" * 70)

    output_dir = cfg["experiment"]["output_dir"]
    os.makedirs(output_dir, exist_ok=True)
    logger = Logger(
        use_wandb=cfg["experiment"].get("use_wandb", False),
        project=cfg["experiment"]["name"],
        name=cfg["experiment"]["name"],
        output_dir=output_dir,
    )

    # ------------------------------------------------------------------ #
    # 1. Generate synthetic panel
    # ------------------------------------------------------------------ #
    print("\n[1/4] Generating synthetic panel ...")
    panel = generate_synthetic_panel(cfg["data"], seed=cfg["experiment"]["seed"])
    print(f"   panel: N={panel.n_nodes}, T={panel.n_timesteps}, d={panel.covariate_dim}")
    print(f"   edges per snapshot (first 3): "
          f"{[panel.edge_idx[t].shape[1] // 2 for t in range(min(3, panel.n_timesteps))]}")
    print(f"   ground truth: DATE(0.5)={panel.ground_truth['DATE'][0.5]:.4f}, "
          f"TATE={panel.ground_truth['TATE']:.4f}")

    all_results = {"ground_truth": panel.ground_truth}

    # ------------------------------------------------------------------ #
    # 2. Run baselines (no GPU needed)
    # ------------------------------------------------------------------ #
    if not args.skip_baselines:
        print("\n[2/4] Running baselines ...")
        bl_results = run_baselines(panel, cfg["baselines"]["run"])
        for name, res in bl_results.items():
            print(f"   {name}: DATE={res['DATE']:.4f}  se={res['se']:.4f}")
            truth_avg = sum(panel.ground_truth["DATE"].values()) / len(panel.ground_truth["DATE"])
            print(f"     bias-vs-DATE_avg≈{res['DATE'] - truth_avg:+.4f}  (truth_avg={truth_avg:.4f})")
        all_results["baselines"] = bl_results

    # ------------------------------------------------------------------ #
    # 3. Run DR-DGNN
    # ------------------------------------------------------------------ #
    if not args.skip_drdgnn:
        print("\n[3/4] Running DR-DGNN ...")
        device_req = cfg["experiment"]["device"]
        if device_req == "cuda" and not torch.cuda.is_available():
            print("   [warn] CUDA unavailable; falling back to CPU.")
            cfg["experiment"]["device"] = "cpu"
        dr_estimates = run_dr_dgnn(panel, cfg)
        summary = summarize_estimates(
            {"DATE": dr_estimates.DATE, "SATE": dr_estimates.SATE, "TATE": dr_estimates.TATE},
            panel.ground_truth,
        )
        pretty_print_summary(summary, label="DR-DGNN")
        all_results["dr_dgnn"] = {
            "DATE": dr_estimates.DATE,
            "SATE": dr_estimates.SATE,
            "TATE": dr_estimates.TATE,
            "summary": summary,
        }

        # ------------------------------------------------------------------ #
        # 4. Conformal interval for SATE
        # ------------------------------------------------------------------ #
        print("\n[4/4] Computing conformal intervals for SATE ...")
        sate_conf = {}
        alpha = cfg["estimator"]["conformal_alpha"]
        # Reuse the influence-function arrays we saved in the estimator
        for a_val in (0, 1):
            psi1 = dr_estimates.influence.get("psi1_g=0.75" if a_val == 1 else "psi0_g=0.75")
            psi0 = dr_estimates.influence.get("psi1_g=0.0" if a_val == 1 else "psi0_g=0.0")
            if psi1 is None or psi0 is None:
                continue
            iv_w = sate_conformal(psi1, psi0, alpha=alpha, method="wald")
            iv_c = sate_conformal(psi1, psi0, alpha=alpha, method="split_conformal")
            sate_conf[f"a={a_val}"] = {"wald": iv_w, "split_conformal": iv_c}
            truth_key = f"a={a_val}_g1=0.75_g0=0.0"
            tr = panel.ground_truth["SATE"].get(truth_key)
            print(f"   SATE(a={a_val}; g1=0.75, g0=0.0):")
            print(f"     point={iv_w['point']:+.4f}  truth={tr:+.4f}" if tr is not None
                  else f"     point={iv_w['point']:+.4f}")
            print(f"     wald  90% CI = [{iv_w['lower']:+.4f}, {iv_w['upper']:+.4f}]")
            print(f"     split 90% CI = [{iv_c['lower']:+.4f}, {iv_c['upper']:+.4f}]")
        all_results["sate_conformal"] = sate_conf

    logger.save_results(all_results, "synthetic_results.json")
    logger.finish()
    print("\nDone.")


if __name__ == "__main__":
    main()
