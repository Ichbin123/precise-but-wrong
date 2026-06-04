"""
Synthesize a tiny fake MIMIC-IV directory tree with v3.1-compatible schemas.

Used by tests/test_mimic_loader.py to verify the loader plumbing works without
requiring credentialed access. The fake data is intentionally small and only
covers the columns/itemids the loader actually reads.

Usage:
    fixtures_root = build_fake_mimic(n_patients=50, n_timesteps=10, seed=0,
                                     out_dir="/tmp/fake-mimic-iv")
    cfg["data"]["mimic_path"] = fixtures_root
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

# Itemids must match those in mimic_loader.CHART_ITEMIDS / LAB_ITEMIDS
CHART_HR    = 220045
CHART_RR    = 220210
CHART_SPO2  = 220277
CHART_TEMPC = 223762
CHART_MAP   = 220052
LAB_WBC     = 51301
LAB_LACT    = 50813
LAB_CREAT   = 50912


def build_fake_mimic(
    n_patients: int = 50,
    n_days: int = 10,
    seed: int = 0,
    out_dir: str = "/tmp/fake-mimic-iv-3.1",
    n_careunits: int = 4,
) -> str:
    """Build a fake MIMIC-IV directory and return its path."""
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    (out / "hosp").mkdir(parents=True)
    (out / "icu").mkdir(parents=True)

    # ---------- patients.csv.gz ----------
    subject_ids = np.arange(10000, 10000 + n_patients)
    patients = pd.DataFrame({
        "subject_id":   subject_ids,
        "gender":       rng.choice(["M", "F"], size=n_patients),
        "anchor_age":   rng.integers(20, 90, size=n_patients),
        "anchor_year":  np.full(n_patients, 2150),
        "anchor_year_group": np.full(n_patients, "2017 - 2019"),
        "dod":          [pd.NaT] * n_patients,
    })
    patients.to_csv(out / "hosp" / "patients.csv.gz", index=False, compression="gzip")

    # ---------- admissions.csv.gz ----------
    hadm_ids = np.arange(20000000, 20000000 + n_patients)
    admittimes = pd.to_datetime("2150-01-01") + pd.to_timedelta(rng.integers(0, 365, size=n_patients), unit="D")
    dischtimes = admittimes + pd.to_timedelta(rng.integers(2, 30, size=n_patients), unit="D")
    admissions = pd.DataFrame({
        "subject_id":  subject_ids,
        "hadm_id":     hadm_ids,
        "admittime":   admittimes,
        "dischtime":   dischtimes,
        "deathtime":   [pd.NaT] * n_patients,
        "admission_type":     "URGENT",
        "admission_location": "EMERGENCY ROOM",
        "discharge_location": "HOME",
        "insurance": "Other", "language": "ENGLISH", "marital_status": "SINGLE",
        "race": "WHITE", "edregtime": [pd.NaT]*n_patients, "edouttime": [pd.NaT]*n_patients,
        "hospital_expire_flag": 0,
    })
    admissions.to_csv(out / "hosp" / "admissions.csv.gz", index=False, compression="gzip")

    # ---------- icustays.csv.gz ----------
    icu_intimes = admittimes + pd.to_timedelta(rng.integers(0, 24, size=n_patients), unit="h")
    icu_outtimes = icu_intimes + pd.to_timedelta(
        rng.integers(n_days * 24 - 12, n_days * 24 + 36, size=n_patients), unit="h"
    )
    stay_ids = np.arange(30000000, 30000000 + n_patients)
    icustays = pd.DataFrame({
        "subject_id":      subject_ids,
        "hadm_id":         hadm_ids,
        "stay_id":         stay_ids,
        "first_careunit":  rng.choice([f"ICU-{i}" for i in range(n_careunits)], size=n_patients),
        "last_careunit":   rng.choice([f"ICU-{i}" for i in range(n_careunits)], size=n_patients),
        "intime":          icu_intimes,
        "outtime":         icu_outtimes,
        "los":             (icu_outtimes - icu_intimes).total_seconds() / 86400.0,
    })
    icustays.to_csv(out / "icu" / "icustays.csv.gz", index=False, compression="gzip")

    # ---------- transfers.csv.gz ----------
    tr_rows = []
    for sid, hid, t_in, t_out in zip(subject_ids, hadm_ids, icu_intimes, icu_outtimes):
        # split the stay into 1-3 segments, each in some careunit
        n_seg = int(rng.integers(1, 4))
        cuts = sorted(rng.uniform(0, 1, size=n_seg - 1).tolist()) if n_seg > 1 else []
        boundaries = [t_in] + [
            t_in + (t_out - t_in) * c for c in cuts
        ] + [t_out]
        for k in range(n_seg):
            tr_rows.append({
                "subject_id": sid, "hadm_id": hid, "transfer_id": int(rng.integers(1, 1_000_000)),
                "eventtype": "transfer", "careunit": f"ICU-{int(rng.integers(0, n_careunits))}",
                "intime": boundaries[k], "outtime": boundaries[k+1],
            })
    transfers = pd.DataFrame(tr_rows)
    transfers.to_csv(out / "hosp" / "transfers.csv.gz", index=False, compression="gzip")

    # ---------- prescriptions.csv.gz ----------
    drugs_pool = [
        "Vancomycin", "Piperacillin-Tazobactam", "Meropenem", "Ceftriaxone",
        "Cefepime", "Levofloxacin", "Ciprofloxacin",
        "Acetaminophen", "Aspirin", "Insulin",   # non-target drugs (should NOT match)
    ]
    rx_rows = []
    for sid, hid, t_in, t_out in zip(subject_ids, hadm_ids, icu_intimes, icu_outtimes):
        n_rx = int(rng.integers(0, 6))
        for _ in range(n_rx):
            drug = drugs_pool[int(rng.integers(0, len(drugs_pool)))]
            day_off = int(rng.integers(0, n_days))
            start = t_in + pd.Timedelta(days=day_off, hours=int(rng.integers(0, 23)))
            stop  = start + pd.Timedelta(days=int(rng.integers(1, 4)))
            rx_rows.append({
                "subject_id": sid, "hadm_id": hid,
                "starttime": start, "stoptime": stop, "drug": drug,
            })
    prescriptions = pd.DataFrame(rx_rows) if rx_rows else pd.DataFrame(
        columns=["subject_id", "hadm_id", "starttime", "stoptime", "drug"]
    )
    prescriptions.to_csv(out / "hosp" / "prescriptions.csv.gz", index=False, compression="gzip")

    # ---------- chartevents.csv.gz ----------
    chart_specs = {
        CHART_HR:    (75,  15),     # mean, sd
        CHART_RR:    (16,  4),
        CHART_SPO2:  (96,  3),
        CHART_TEMPC: (37,  0.7),
        CHART_MAP:   (78,  12),
    }
    chart_rows = []
    for sid, hid, t_in in zip(subject_ids, hadm_ids, icu_intimes):
        for d in range(n_days):
            for itemid, (mu, sd) in chart_specs.items():
                # ~3 measurements per day, perturbed
                for _ in range(3):
                    chart_rows.append({
                        "subject_id": sid, "hadm_id": hid, "stay_id": -1,
                        "caregiver_id": np.nan,
                        "charttime": t_in + pd.Timedelta(days=d, hours=int(rng.integers(0, 23))),
                        "storetime": pd.NaT,
                        "itemid": itemid,
                        "value": "",
                        "valuenum": float(rng.normal(mu, sd)),
                        "valueuom": "",
                        "warning": 0,
                    })
    chartevents = pd.DataFrame(chart_rows)
    chartevents.to_csv(out / "icu" / "chartevents.csv.gz", index=False, compression="gzip")

    # ---------- labevents.csv.gz ----------
    lab_specs = {
        LAB_WBC:   (10, 4),
        LAB_LACT:  (1.5, 0.8),
        LAB_CREAT: (1.0, 0.5),
    }
    lab_rows = []
    for sid, hid, t_in in zip(subject_ids, hadm_ids, icu_intimes):
        for d in range(n_days):
            for itemid, (mu, sd) in lab_specs.items():
                if rng.uniform() < 0.7:    # ~70% of patient-days have a lab
                    lab_rows.append({
                        "labevent_id": int(rng.integers(1, 10_000_000)),
                        "subject_id": sid, "hadm_id": hid,
                        "specimen_id": int(rng.integers(1, 10_000_000)),
                        "itemid": itemid,
                        "charttime": t_in + pd.Timedelta(days=d, hours=int(rng.integers(0, 23))),
                        "storetime": pd.NaT,
                        "value": "", "valuenum": float(max(0.1, rng.normal(mu, sd))),
                        "valueuom": "", "ref_range_lower": np.nan, "ref_range_upper": np.nan,
                        "flag": "", "priority": "ROUTINE", "comments": "",
                    })
    labevents = pd.DataFrame(lab_rows)
    labevents.to_csv(out / "hosp" / "labevents.csv.gz", index=False, compression="gzip")

    # ---------- microbiologyevents.csv.gz ----------
    micro_rows = []
    for sid, hid, t_admit in zip(subject_ids, hadm_ids, admittimes):
        # ~30% of patients get a positive culture, ~70% sterile
        if rng.uniform() < 0.3:
            org = rng.choice([
                "ESCHERICHIA COLI",
                "STAPHYLOCOCCUS AUREUS",
                "CLOSTRIDIUM DIFFICILE",
                "PSEUDOMONAS AERUGINOSA",
                "COAG NEG STAPH",   # skin flora — should be FILTERED OUT
            ])
            ct = t_admit + pd.Timedelta(days=int(rng.integers(3, 8)))   # > 48h post-admit
        else:
            org = None
            ct = t_admit + pd.Timedelta(days=int(rng.integers(1, 5)))
        micro_rows.append({
            "microevent_id": int(rng.integers(1, 10_000_000)),
            "subject_id": sid, "hadm_id": hid,
            "micro_specimen_id": int(rng.integers(1, 10_000_000)),
            "chartdate": ct.normalize(),
            "charttime": ct,
            "spec_type_desc": "BLOOD", "test_name": "BLOOD CULTURE",
            "org_name": org,
            "ab_name": None, "interpretation": None, "comments": None,
        })
    microbio = pd.DataFrame(micro_rows)
    microbio.to_csv(out / "hosp" / "microbiologyevents.csv.gz", index=False, compression="gzip")

    print(f"[fixtures] built fake MIMIC at {out}  "
          f"({n_patients} patients, {n_days} days)")
    return str(out)
