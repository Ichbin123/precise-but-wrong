from __future__ import annotations

import json
from pathlib import Path
import warnings

import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse

_DOMAIN_ALIASES = {
    "DE": ("DE",),
    "EN": ("EN", "ENGB"),
    "ENGB": ("ENGB", "EN"),
    "ES": ("ES",),
    "FR": ("FR",),
    "PT": ("PT", "PTBR"),
    "PTBR": ("PTBR", "PT"),
    "RU": ("RU",),
}


def _domain_candidates(base: Path, domain: str) -> list[Path]:
    aliases = _DOMAIN_ALIASES.get(domain.upper(), (domain,))
    candidates: list[Path] = []
    for alias in aliases:
        candidates.extend([base / alias, base / "twitch" / alias])
    for alias in aliases:
        candidates.extend(base.glob(f"*/{alias}"))
        candidates.extend(base.glob(f"*/*/{alias}"))
    out, seen = [], set()
    for p in candidates:
        try:
            key = p.resolve()
        except FileNotFoundError:
            key = p
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def _find_domain_dir(base: Path, domain: str) -> Path:
    for p in _domain_candidates(base, domain):
        if p.is_dir():
            return p
    aliases = ", ".join(_DOMAIN_ALIASES.get(domain.upper(), (domain,)))
    visible = []
    if base.exists():
        visible = sorted(str(p.relative_to(base)) for p in base.glob("**/*") if p.is_dir())[:40]
    hint = "\n  ".join(visible) if visible else "(no subdirectories found)"
    raise FileNotFoundError(
        f"Could not find Twitch domain {domain!r} (accepted aliases: {aliases}) under {base.resolve()}.\n"
        f"Visible directories include:\n  {hint}\nRun: bash scripts/inspect_twitch.sh"
    )


def _pick_file(d: Path, patterns: tuple[str, ...], kind: str) -> Path:
    for pattern in patterns:
        matches = sorted(p for p in d.glob(pattern) if p.is_file())
        if matches:
            return matches[0]
    found = "\n  ".join(sorted(p.name for p in d.iterdir() if p.is_file()))
    raise FileNotFoundError(
        f"Could not find the {kind} file in {d.resolve()}.\n"
        f"Tried patterns: {patterns}\nFiles actually present:\n  {found if found else '(none)'}"
    )


def _load_feature_json(d: Path, raw_domain: str) -> tuple[Path, dict]:
    preferred = [
        f"musae_{raw_domain}_features.json",
        f"*{raw_domain}*features.json",
        "*features.json",
        f"musae_{raw_domain}.json",
    ]
    for pattern in preferred:
        matches = sorted(p for p in d.glob(pattern) if p.is_file())
        if matches:
            path = matches[0]
            with path.open("r", encoding="utf-8") as f:
                return path, json.load(f)
    json_files = sorted(p for p in d.glob("*.json") if p.is_file())
    if len(json_files) == 1:
        path = json_files[0]
        warnings.warn(f"Using {path.name} as feature JSON.", RuntimeWarning)
        with path.open("r", encoding="utf-8") as f:
            return path, json.load(f)
    found = "\n  ".join(p.name for p in sorted(d.iterdir()) if p.is_file())
    raise FileNotFoundError(
        f"Could not identify Twitch feature JSON in {d.resolve()}.\n"
        f"Files actually present:\n  {found if found else '(none)'}"
    )


def _binary_target(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_bool_dtype(series):
        return series.astype(int).to_numpy()
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(int).to_numpy()
    s = series.astype(str).str.strip().str.lower()
    mapping = {"true": 1, "false": 0, "1": 1, "0": 0, "yes": 1, "no": 0}
    bad = sorted(set(s) - set(mapping))
    if bad:
        raise ValueError(f"Could not parse binary target values: {bad[:10]}")
    return s.map(mapping).astype(int).to_numpy()


def load_twitch_domain(root: str, domain: str, nmax: int | None = None, *, verbose: bool = True):
    """Load one SNAP Twitch language domain using a shared 32-D random projection."""
    base = Path(root)
    d = _find_domain_dir(base, domain)
    raw_domain = d.name.upper()
    edgef = _pick_file(d, ("*edges.csv", "*edge*.csv"), "edge CSV")
    targetf = _pick_file(d, ("*target.csv", "*targets.csv"), "target CSV")
    featf, feats = _load_feature_json(d, raw_domain)

    edges = pd.read_csv(edgef)
    target = pd.read_csv(targetf)
    if edges.shape[1] < 2:
        raise ValueError(f"Edge file {edgef} must contain at least two columns")

    id_col = "new_id" if "new_id" in target.columns else target.columns[0]
    label_col = "mature" if "mature" in target.columns else target.columns[-1]
    target_ids_all = pd.to_numeric(target[id_col], errors="raise").astype(int).to_numpy()
    labels = _binary_target(target[label_col])

    target_ids = target_ids_all.copy()
    if nmax is not None and len(target_ids) > nmax:
        rng = np.random.default_rng(12345)
        target_ids = rng.choice(target_ids, nmax, replace=False)

    idset = set(map(int, target_ids))
    e0, e1 = edges.columns[:2]
    edges[e0] = pd.to_numeric(edges[e0], errors="raise").astype(int)
    edges[e1] = pd.to_numeric(edges[e1], errors="raise").astype(int)
    edges = edges[edges[e0].isin(idset) & edges[e1].isin(idset)]

    G = nx.from_pandas_edgelist(edges, e0, e1)
    G.add_nodes_from(target_ids)
    ids = np.array(sorted(G.nodes()), dtype=int)
    idx = {int(v): i for i, v in enumerate(ids)}

    feat_keys = set()
    for k in feats.keys():
        try:
            feat_keys.add(int(k))
        except (TypeError, ValueError):
            continue
    new_ids_all = set(pd.to_numeric(target[id_col], errors="raise").astype(int))
    original_id_col = "id" if "id" in target.columns else None
    orig_ids_all = (
        set(pd.to_numeric(target[original_id_col], errors="coerce").dropna().astype(int))
        if original_id_col else set()
    )
    use_original_keys = bool(orig_ids_all) and len(feat_keys & orig_ids_all) > len(feat_keys & new_ids_all)
    if use_original_keys:
        orig_to_new = dict(zip(
            pd.to_numeric(target[original_id_col], errors="raise").astype(int),
            pd.to_numeric(target[id_col], errors="raise").astype(int),
        ))
        remapped: dict[str, list] = {}
        for k, v in feats.items():
            try:
                old = int(k)
            except (TypeError, ValueError):
                continue
            if old in orig_to_new:
                remapped[str(orig_to_new[old])] = v
        feats = remapped

    rows: list[int] = []
    cols: list[int] = []
    max_feature = -1
    for node in ids:
        vals = feats.get(str(int(node)), feats.get(int(node), []))
        if isinstance(vals, dict):
            vals = list(vals.keys())
        if vals is None:
            vals = []
        for f in vals:
            fi = int(f)
            if fi < 0:
                continue
            rows.append(idx[int(node)])
            cols.append(fi)
            max_feature = max(max_feature, fi)
    if max_feature < 0:
        raise ValueError(f"Feature JSON {featf.name} did not match graph node ids")

    Xsp = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)),
        shape=(len(ids), max_feature + 1),
    )
    rng = np.random.default_rng(0)
    proj = rng.normal(size=(Xsp.shape[1], 32)).astype(np.float32) / np.sqrt(32)
    X = np.asarray(Xsp @ proj, dtype=np.float32)

    ymap = dict(zip(pd.to_numeric(target[id_col], errors="raise").astype(int), labels))
    y_obs = np.array([ymap.get(int(i), 0) for i in ids], dtype=float)
    if verbose:
        print(
            f"[load_twitch_domain] requested={domain} raw={raw_domain} "
            f"nodes={len(ids)} edges={G.number_of_edges()} features={Xsp.shape[1]} "
            f"files=({edgef.name}, {targetf.name}, {featf.name})"
        )
    return G, ids, X, y_obs


def make_synthetic_domain(n: int, domain_index: int, seed: int):
    """Fast synthetic stand-in used only for smoke tests and CI."""
    rng = np.random.default_rng(seed + 7919 * domain_index)
    m = 2 + (domain_index % 4)
    G = nx.barabasi_albert_graph(n, m, seed=seed + domain_index)
    ids = np.arange(n, dtype=int)
    mean_shift = (domain_index - 2.5) * 0.12
    X = rng.normal(loc=mean_shift, scale=1.0, size=(n, 32)).astype(np.float32)
    y_obs = np.zeros(n, dtype=float)
    return G, ids, X, y_obs
