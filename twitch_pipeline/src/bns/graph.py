from __future__ import annotations

from collections import deque
import networkx as nx
import numpy as np
from scipy import sparse


def adjacency_matrix(G: nx.Graph, ids: np.ndarray) -> sparse.csr_matrix:
    idx = {int(v): i for i, v in enumerate(ids)}
    rows, cols = [], []
    for u, v in G.edges():
        iu, iv = idx.get(int(u)), idx.get(int(v))
        if iu is None or iv is None or iu == iv:
            continue
        rows.extend([iu, iv])
        cols.extend([iv, iu])
    data = np.ones(len(rows), dtype=np.float64)
    return sparse.csr_matrix((data, (rows, cols)), shape=(len(ids), len(ids)))


def graph_exposure(G: nx.Graph, ids: np.ndarray, A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Neighbor treatment fraction; isolated nodes use exposure 0 plus an isolate indicator."""
    adj = adjacency_matrix(G, ids)
    deg = np.asarray(adj.sum(axis=1)).ravel()
    num = np.asarray(adj @ A).ravel()
    g = np.divide(num, deg, out=np.zeros_like(num, dtype=float), where=deg > 0)
    return g, (deg == 0).astype(float)


def graph_baseline_features(G: nx.Graph, ids: np.ndarray, X: np.ndarray, n_neighbor_features: int = 4):
    adj = adjacency_matrix(G, ids)
    deg = np.asarray(adj.sum(axis=1)).ravel()
    logdeg = np.log1p(deg)
    degz = (logdeg - logdeg.mean()) / (logdeg.std() + 1e-8)
    isolate = (deg == 0).astype(float)
    k = min(n_neighbor_features, X.shape[1])
    neigh_sum = np.asarray(adj @ X[:, :k])
    neigh_mean = np.divide(
        neigh_sum, deg[:, None], out=np.zeros_like(neigh_sum, dtype=float), where=deg[:, None] > 0
    )
    return {"degree": deg, "degree_z": degz, "isolate": isolate, "neighbor_x": neigh_mean}


def bfs_graph_clusters(G: nx.Graph, ids: np.ndarray, target_size: int = 120, seed: int = 0) -> np.ndarray:
    """Legacy connected BFS blocks retained for reproducibility."""
    rng = np.random.default_rng(seed)
    idset = set(map(int, ids))
    unassigned = set(idset)
    labels = {}
    cid = 0
    starts = list(ids.astype(int))
    rng.shuffle(starts)
    for start in starts:
        start = int(start)
        if start not in unassigned:
            continue
        q = deque([start])
        labels[start] = cid
        unassigned.remove(start)
        count = 1
        while q and count < target_size:
            u = q.popleft()
            nbrs = [int(v) for v in G.neighbors(u) if int(v) in unassigned]
            rng.shuffle(nbrs)
            for v in nbrs:
                labels[v] = cid
                unassigned.remove(v)
                q.append(v)
                count += 1
                if count >= target_size:
                    break
        cid += 1
    for node in list(unassigned):
        labels[int(node)] = cid
        cid += 1
    return np.array([labels[int(v)] for v in ids], dtype=int)


def louvain_graph_clusters(
    G: nx.Graph,
    ids: np.ndarray,
    resolution: float = 2.0,
    seed: int = 0,
    isolate_chunk: int = 120,
) -> np.ndarray:
    H = G.subgraph([int(x) for x in ids]).copy()
    isolates = set(nx.isolates(H))
    Hn = H.copy()
    Hn.remove_nodes_from(isolates)
    communities = []
    if Hn.number_of_nodes():
        communities = list(nx.community.louvain_communities(Hn, seed=seed, resolution=resolution))
    communities = sorted(communities, key=lambda c: (-len(c), min(c) if c else -1))
    labels = {}
    cid = 0
    for c in communities:
        for v in c:
            labels[int(v)] = cid
        cid += 1
    iso = sorted(map(int, isolates))
    chunk = max(1, int(isolate_chunk))
    for k in range(0, len(iso), chunk):
        for v in iso[k:k + chunk]:
            labels[v] = cid
        cid += 1
    for v in map(int, ids):
        if v not in labels:
            labels[v] = cid
            cid += 1
    return np.array([labels[int(v)] for v in ids], dtype=int)


def cluster_folds(cluster_labels: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """Assign whole graph communities to folds."""
    labels = np.asarray(cluster_labels)
    unique = np.unique(labels)
    if len(unique) < n_folds:
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(labels))
        out = np.empty(len(labels), dtype=int)
        out[order] = np.arange(len(labels)) % n_folds
        return out
    rng = np.random.default_rng(seed)
    u = unique.copy()
    rng.shuffle(u)
    cmap = {int(c): i % n_folds for i, c in enumerate(u)}
    return np.array([cmap[int(c)] for c in labels], dtype=int)


def cluster_diagnostics(G: nx.Graph, ids: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    labels = np.asarray(labels)
    uniq, counts = np.unique(labels, return_counts=True)
    lab = {int(v): int(labels[i]) for i, v in enumerate(ids)}
    cross = 0
    considered = 0
    idset = set(map(int, ids))
    for u, v in G.edges():
        if int(u) in idset and int(v) in idset:
            considered += 1
            cross += int(lab[int(u)] != lab[int(v)])
    return {
        "cluster_count": float(len(uniq)),
        "cluster_size_min": float(np.min(counts)) if len(counts) else np.nan,
        "cluster_size_median": float(np.median(counts)) if len(counts) else np.nan,
        "cluster_size_max": float(np.max(counts)) if len(counts) else np.nan,
        "cross_cluster_edge_fraction": float(cross / considered) if considered else 0.0,
    }


def graph_diagnostics(G: nx.Graph, ids: np.ndarray, exposure: np.ndarray) -> dict[str, float]:
    n = len(ids)
    m = G.number_of_edges()
    deg = np.array([G.degree(int(i)) for i in ids], dtype=float)
    largest = max((len(c) for c in nx.connected_components(G)), default=0)
    clustering = nx.average_clustering(G) if n else np.nan
    return {
        "n_nodes": float(n),
        "n_edges": float(m),
        "mean_degree": float(deg.mean()) if n else np.nan,
        "median_degree": float(np.median(deg)) if n else np.nan,
        "density": float(nx.density(G)) if n > 1 else np.nan,
        "isolated_fraction": float(np.mean(deg == 0)) if n else np.nan,
        "largest_component_fraction": float(largest / n) if n else np.nan,
        "avg_clustering": float(clustering),
        "exposure_mean": float(np.mean(exposure)),
        "exposure_sd": float(np.std(exposure)),
        "nonisolated_nodes": float(np.sum(deg > 0)),
    }


def precompute_distance_pairs(
    G: nx.Graph,
    ids: np.ndarray,
    max_distance: int = 3,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Precompute unordered node pairs at exact graph distance 1..L.

    The implementation is intentionally domain-at-a-time: pair arrays are held only for
    the current graph, so the runner can reuse them across Monte-Carlo seeds without
    storing six dense 4000x4000 distance matrices.
    """
    if max_distance < 1:
        return {}
    idx = {int(v): i for i, v in enumerate(ids)}
    H = G.subgraph([int(v) for v in ids])
    left: dict[int, list[int]] = {d: [] for d in range(1, max_distance + 1)}
    right: dict[int, list[int]] = {d: [] for d in range(1, max_distance + 1)}
    for ii, node in enumerate(ids):
        lengths = nx.single_source_shortest_path_length(H, int(node), cutoff=max_distance)
        for other, d in lengths.items():
            if d == 0:
                continue
            jj = idx[int(other)]
            if jj <= ii:
                continue
            left[d].append(ii)
            right[d].append(jj)
    return {
        d: (np.asarray(left[d], dtype=np.int32), np.asarray(right[d], dtype=np.int32))
        for d in range(1, max_distance + 1)
    }


def distance_pair_diagnostics(pairs: dict[int, tuple[np.ndarray, np.ndarray]], n: int) -> dict[str, float]:
    out = {}
    for d, (i, j) in pairs.items():
        out[f"hac_pairs_d{d}"] = float(len(i))
        out[f"hac_pair_fraction_d{d}"] = float(len(i) / max(n * (n - 1) / 2, 1.0))
    return out
