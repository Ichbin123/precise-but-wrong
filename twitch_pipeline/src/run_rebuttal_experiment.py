#!/usr/bin/env python3
"""Run src/run_anchoring_resolution.py with optional rebuttal add-ons (twitch_pipeline/src/run_rebuttal_experiment.py).

From twitch_pipeline/:  PYTHONPATH=src python src/run_rebuttal_experiment.py [--taylor] [--cubic A3] \
    <all original arguments of run_anchoring_resolution.py, including --include-ta-ht>
--taylor  outcome-free Taylor-bound columns taylor_k1..k3 for every candidate (E3; analyse with analyze_taylor.py)
--cubic   add a3*(G-0.5)^3 to the semi-synthetic response, data and truth (E5 stress test)
Original estimators, folds and selections are unchanged (checked in the smoke test).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rebuttal_patches as X  # noqa: E402

pre = argparse.ArgumentParser(add_help=False)
pre.add_argument("--taylor", action="store_true")
pre.add_argument("--cubic", type=float, default=0.0)
ex, rest = pre.parse_known_args()
if ex.taylor:
    X.enable_taylor()
if ex.cubic:
    X.enable_cubic(ex.cubic)
import run_anchoring_resolution as R  # noqa: E402

R.estimate_all = X.A.estimate_all
sys.argv = [sys.argv[0]] + rest
if __name__ == "__main__":
    R.main()
