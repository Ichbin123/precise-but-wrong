#!/usr/bin/env python3
"""Create a non-destructive Cai survey copy with reconstructed median strata.

This is a sensitivity reconstruction, not a claim that the original assignment
strata have been exactly recovered. It uses within-natural-village (address)
medians of household size (agpop) and per-capita rice area
(ricearea_2010 / agpop), computed over the full survey roster with observed
covariates. `--tie high` assigns observations equal to either median to the
high category; `--tie low` assigns them to the low category.

The script writes a new folder containing 0422survey.dta (with stratum4 added)
and a copy of 0422allinforawnet. It never modifies the source folder.
"""
from __future__ import annotations
import argparse
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd


def find_file(src: Path, stem: str) -> Path:
    hits = [p for ext in (".dta", ".tab") for p in src.rglob(stem + ext)]
    if not hits:
        raise FileNotFoundError(f"Cannot find {stem}.dta or {stem}.tab under {src}")
    if len(hits) > 1:
        # Prefer the shallowest path, then deterministic lexical order.
        hits.sort(key=lambda p: (len(p.parts), str(p)))
    return hits[0]


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".dta":
        return pd.read_stata(path, convert_categoricals=False)
    return pd.read_csv(path, sep="\t")


def norm_id(s: pd.Series) -> pd.Series:
    out = s.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    return out.mask(out.isin(["", "<NA>", "nan", "None"]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default="data/raw/cai2015", help="Folder with original 0422survey and 0422allinforawnet")
    ap.add_argument("--out", default="data/raw/cai2015_natural_median_ge", help="New output folder; source is not modified")
    ap.add_argument("--tie", choices=["high", "low"], default="high", help="Where observations equal to either within-address median are assigned")
    a = ap.parse_args()
    src = Path(a.src).expanduser().resolve()
    out = Path(a.out).expanduser().resolve()
    if not src.is_dir():
        raise SystemExit(f"Source directory does not exist: {src}")
    if out == src or src in out.parents:
        raise SystemExit("Output must be a separate folder, not the source folder or a subfolder of it")

    survey_path = find_file(src, "0422survey")
    network_path = find_file(src, "0422allinforawnet")
    df = read_table(survey_path)
    required = ["id", "village", "address", "delay", "intensive", "agpop", "ricearea_2010"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SystemExit(f"0422survey is missing required columns: {missing}")

    df = df.copy()
    df["_id_key"] = norm_id(df["id"])
    if df["_id_key"].isna().any() or df["_id_key"].duplicated().any():
        raise SystemExit("Survey IDs are missing or duplicated; cannot safely attach strata")

    first = df[(df["delay"] == 0) & df["intensive"].isin([0, 1])]
    if first[["village", "address"]].isna().any().any():
        raise SystemExit("First-round households have missing village/address; resolve before constructing strata")

    # Household-level per-capita rice area; zero/nonpositive household size is invalid.
    df["_rice_pc"] = df["ricearea_2010"] / df["agpop"]
    valid = df.dropna(subset=["address", "agpop", "_rice_pc"]).copy()
    valid = valid[valid["agpop"] > 0]
    if valid.empty:
        raise SystemExit("No households with valid address, household size, and per-capita rice area")

    med = valid.groupby("address", sort=True)[["agpop", "_rice_pc"]].transform("median")
    if a.tie == "high":
        high_hh = valid["agpop"] >= med["agpop"]
        high_rice = valid["_rice_pc"] >= med["_rice_pc"]
    else:
        high_hh = valid["agpop"] > med["agpop"]
        high_rice = valid["_rice_pc"] > med["_rice_pc"]

    labels = np.select(
        [high_hh & high_rice, high_hh & ~high_rice, ~high_hh & high_rice],
        ["HH", "HL", "LH"], default="LL"
    )
    label_map = pd.Series(labels, index=valid["_id_key"].astype(str))
    df["stratum4"] = df["_id_key"].astype(str).map(label_map)
    missing_cov = df["stratum4"].isna()
    # Keep households with missing stratification covariates fixed as singleton strata.
    df.loc[missing_cov, "stratum4"] = "MISSING_" + df.loc[missing_cov, "_id_key"].astype(str)

    # Compute the exact counts the assignment script will see: village × address × stratum4.
    first = df[(df["delay"] == 0) & df["intensive"].isin([0, 1])].copy()
    if first[["village", "address", "stratum4"]].isna().any().any():
        raise SystemExit("Missing assignment-stratum values remain in first-round roster")
    group_cols = ["village", "address", "stratum4"]
    groups = list(first.groupby(group_cols, dropna=False, sort=True).indices.values())
    assignment = first["intensive"].astype(int).to_numpy()
    swappable = [np.asarray(idx, dtype=int) for idx in groups if 0 < assignment[idx].sum() < len(idx)]
    n_movable = int(sum(len(idx) for idx in swappable))

    out.mkdir(parents=True, exist_ok=True)
    save_survey = df.drop(columns=["_id_key", "_rice_pc"])
    survey_out = out / "0422survey.dta"
    save_survey.to_stata(survey_out, write_index=False, version=118)
    network_out = out / network_path.name
    shutil.copy2(network_path, network_out)

    manifest = {
        "tie_rule": a.tie,
        "median_scope": "full survey roster, within natural village address",
        "variables": {"household_size": "agpop", "per_capita_rice_area": "ricearea_2010/agpop"},
        "equal_to_median_assignment": "high" if a.tie == "high" else "low",
        "n_survey": int(len(df)),
        "n_first_round": int(len(first)),
        "n_missing_stratification_covariate_households": int(missing_cov.sum()),
        "n_strata_village_address_stratum4": int(len(groups)),
        "n_swappable_strata": int(len(swappable)),
        "n_households_in_swappable_strata": n_movable,
        "source_survey": str(survey_path),
        "source_network": str(network_path),
        "output_survey": str(survey_out),
        "output_network": str(network_out),
        "status": "reconstructed sensitivity strata; NOT VERIFIED AS THE EXACT ORIGINAL RANDOMIZATION STRATA"
    }
    (out / "strata_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    print("\nNext run audit-only with:")
    print(f"python real_data/run_cai_assignment_randomization.py --src {out} --analysis data/raw/cai2015/cai2015_analysis.csv --strata-cols address stratum4 --audit-only --out results/real_data/cai2015/{out.name}_audit")

if __name__ == "__main__":
    main()
