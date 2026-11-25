from __future__ import annotations

import hashlib
from pathlib import Path
import numpy as np
import pandas as pd


def stable_seed(*items) -> int:
    blob = "|".join(map(str, items)).encode("utf-8")
    return int(hashlib.sha256(blob).hexdigest()[:8], 16)


def parse_seed_spec(spec: str) -> list[int]:
    """Accept '0:5', '0,1,2', or an integer N meaning 0..N-1."""
    spec = str(spec).strip()
    if ":" in spec:
        a, b = spec.split(":", 1)
        return list(range(int(a), int(b)))
    if "," in spec:
        return [int(x.strip()) for x in spec.split(",") if x.strip()]
    n = int(spec)
    return list(range(n)) if n > 1 else [0]


def save_rows(rows: list[dict], path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


def print_aggregate(df: pd.DataFrame, group_cols=("method", "budget")):
    if df.empty:
        return
    agg = df.groupby(list(group_cols), dropna=False).agg(
        n=("estimate", "size"),
        rmse=("squared_error", lambda s: float(np.sqrt(np.mean(s)))),
        mean_bias=("bias", "mean"),
        coverage=("covered", "mean"),
        mean_ci_width=("ci_width", "mean"),
        mean_realized_budget=("budget_realized", "mean"),
    ).reset_index()
    print("\nAggregate summary:\n")
    print(agg.to_string(index=False, float_format=lambda z: f"{z:.4f}"))
