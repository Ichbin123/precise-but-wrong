#!/usr/bin/env python
"""
Quick sanity-check on a MIMIC-IV download, BEFORE running the full pipeline.

Verifies:
  1. All required CSV.gz files exist at the expected paths
  2. Each file has the columns the loader expects
  3. Estimates final cohort size given current min_los_hours threshold
  4. Reports approximate broad-spectrum antibiotic prevalence and
     hospital-onset positive culture prevalence

Use:
    python scripts/verify_mimic.py /path/to/mimic-iv-3.1 \
        [--min-los-hours 24] [--max-cohort-size 2000]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from oa_drdgnn.data.mimic_loader import (
    BROAD_SPECTRUM_RE,
    SKIN_FLORA_PATTERNS,
)

REQUIRED_FILES = {
    "hosp/patients.csv.gz":          ["subject_id", "anchor_age", "gender"],
    "hosp/admissions.csv.gz":        ["subject_id", "hadm_id", "admittime", "dischtime"],
    "hosp/transfers.csv.gz":         ["subject_id", "hadm_id", "careunit", "intime", "outtime"],
    "hosp/prescriptions.csv.gz":     ["hadm_id", "starttime", "stoptime", "drug"],
    "hosp/microbiologyevents.csv.gz":["hadm_id", "charttime", "chartdate", "org_name"],
    "hosp/labevents.csv.gz":         ["hadm_id", "itemid", "charttime", "valuenum"],
    "icu/icustays.csv.gz":           ["subject_id", "hadm_id", "stay_id", "intime", "outtime"],
    "icu/chartevents.csv.gz":        ["hadm_id", "itemid", "charttime", "valuenum"],
}

# Recommended (for manual itemid lookup) but not strictly needed by the loader.
OPTIONAL_FILES = {
    "hosp/d_labitems.csv.gz":        ["itemid", "label"],
    "icu/d_items.csv.gz":            ["itemid", "label"],
}


def check_files(mimic_path: str) -> int:
    """Return number of missing REQUIRED files."""
    print("\n[1/4] checking files ...")
    missing = 0
    for rel, _cols in REQUIRED_FILES.items():
        p = os.path.join(mimic_path, rel)
        if os.path.exists(p):
            sz_mb = os.path.getsize(p) / 1e6
            print(f"  ✓  {rel}  ({sz_mb:,.1f} MB)")
        else:
            print(f"  ✗  MISSING (required): {rel}")
            missing += 1
    for rel, _cols in OPTIONAL_FILES.items():
        p = os.path.join(mimic_path, rel)
        if os.path.exists(p):
            sz_mb = os.path.getsize(p) / 1e6
            print(f"  ✓  {rel}  ({sz_mb:,.2f} MB, optional)")
        else:
            print(f"  ·  not found (optional, only useful for manual itemid lookup): {rel}")
    return missing


def check_schemas(mimic_path: str) -> int:
    """Return number of files with missing required columns."""
    print("\n[2/4] checking schemas (header only) ...")
    bad = 0
    for rel, required in REQUIRED_FILES.items():
        p = os.path.join(mimic_path, rel)
        if not os.path.exists(p):
            continue
        try:
            head = pd.read_csv(p, nrows=1)
            cols = set(head.columns)
            missing_cols = [c for c in required if c not in cols]
            if missing_cols:
                print(f"  ✗  {rel}  missing columns: {missing_cols}")
                bad += 1
            else:
                print(f"  ✓  {rel}")
        except Exception as e:
            print(f"  ✗  {rel}  read error: {e}")
            bad += 1
    return bad


def estimate_cohort(mimic_path: str, min_los_hours: float, max_n: int):
    print(f"\n[3/4] estimating cohort (min_los_hours={min_los_hours}) ...")
    icu = pd.read_csv(
        os.path.join(mimic_path, "icu", "icustays.csv.gz"),
        usecols=["subject_id", "hadm_id", "intime", "outtime"],
        parse_dates=["intime", "outtime"],
    )
    pat = pd.read_csv(
        os.path.join(mimic_path, "hosp", "patients.csv.gz"),
        usecols=["subject_id", "anchor_age"],
    )
    df = icu.merge(pat, on="subject_id")
    df["los_h"] = (df["outtime"] - df["intime"]).dt.total_seconds() / 3600.0
    df = df[(df["anchor_age"] >= 18) & (df["los_h"] >= min_los_hours)]
    df = df.sort_values(["subject_id", "intime"]).drop_duplicates("subject_id", keep="first")
    print(f"  ICU adults with LOS ≥ {min_los_hours}h: {len(df):,}")
    print(f"  → loader will subsample down to max_cohort_size={max_n}")


def estimate_treatments(mimic_path: str):
    print("\n[4/4] sampling broad-spectrum antibiotics & HAI culture rates ...")
    # A streaming sample (~5M rows) of prescriptions to estimate prevalence
    n_total, n_match = 0, 0
    for chunk in pd.read_csv(
        os.path.join(mimic_path, "hosp", "prescriptions.csv.gz"),
        usecols=["drug"], chunksize=2_000_000,
    ):
        n_total += len(chunk)
        n_match += int(chunk["drug"].astype(str).str.contains(BROAD_SPECTRUM_RE, na=False).sum())
        if n_total >= 10_000_000:   # 10M-row cap is fine for an estimate
            break
    print(f"  prescriptions sampled: {n_total:,}, broad-spectrum hits: {n_match:,} "
          f"({100*n_match/max(1,n_total):.1f}%)")

    micro = pd.read_csv(
        os.path.join(mimic_path, "hosp", "microbiologyevents.csv.gz"),
        usecols=["hadm_id", "org_name"],
    )
    pos = micro["org_name"].notna()
    skin = micro["org_name"].fillna("").astype(str).str.contains(SKIN_FLORA_PATTERNS, na=False)
    print(f"  microbiology rows: {len(micro):,}")
    print(f"  positive cultures: {int(pos.sum()):,} "
          f"({100*pos.mean():.1f}%)")
    print(f"  skin-flora contaminants (excluded by HAI def): {int((pos & skin).sum()):,}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mimic_path", help="root of mimic-iv-3.1 directory")
    p.add_argument("--min-los-hours", type=float, default=24.0)
    p.add_argument("--max-cohort-size", type=int, default=2000)
    args = p.parse_args()

    print("=" * 70)
    print(f"Verifying MIMIC-IV at: {args.mimic_path}")
    print("=" * 70)

    if not os.path.isdir(args.mimic_path):
        print(f"\n✗  Directory does not exist: {args.mimic_path}")
        sys.exit(2)

    missing = check_files(args.mimic_path)
    if missing > 0:
        print(f"\n✗  {missing} file(s) missing. Check your credentialed PhysioNet MIMIC-IV v3.1 export:")
        print("    https://physionet.org/content/mimiciv/3.1/")
        sys.exit(2)

    bad = check_schemas(args.mimic_path)
    if bad > 0:
        print(f"\n✗  {bad} file(s) have schema mismatches. Are you using a supported MIMIC-IV v3.1 export?")
        sys.exit(2)

    estimate_cohort(args.mimic_path, args.min_los_hours, args.max_cohort_size)
    estimate_treatments(args.mimic_path)

    print("\n" + "=" * 70)
    print("✓  All checks passed. You can now run:")
    print(f"    python -m scripts.run_semisynth \\")
    print(f"        --config configs/semi_synthetic.yaml \\")
    print(f"        --simulate-outcome \\")
    print(f"        --set data.mimic_path={args.mimic_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
