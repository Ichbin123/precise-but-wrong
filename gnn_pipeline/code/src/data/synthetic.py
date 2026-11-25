"""
Synthetic data generation for time-varying network interference experiments.

Produces a panel dataset (i, t) where:
  - G_t = (V, E_t) is a time-varying adjacency
  - X_{i,t} ∈ R^d is a covariate trajectory
  - A_{i,t} ∈ {0,1} is treatment, drawn from a known propensity
  - g_{i,t} = exposure-mapping(neighbor treatments)
  - Y_{i,t+τ} ∈ {0,1} is outcome, drawn from a known structural model
    so that ground-truth DATE / SATE / TATE are analytically known.

This module supports the M1–M2 experiments in the research proposal,
and is what the DR-DGNN estimator is evaluated against.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import torch


# ----------------------------- Data containers ----------------------------- #

@dataclass
class SyntheticPanel:
    """
    A single synthetic dataset.

    Tensor shapes:
      X:        (T, N, d)   — covariates
      A:        (T, N)      — treatments
      g:        (T, N)      — exposure mapping (neighbor treatment summary)
      Y:        (T, N)      — observed outcomes (already shifted by τ)
      mask:     (T, N)      — 1 if (i, t) is valid (admitted), 0 otherwise
      edge_idx: List[(2, E_t)] of length T — per-step edge_index tensors
    """
    X: torch.Tensor
    A: torch.Tensor
    g: torch.Tensor
    Y: torch.Tensor
    mask: torch.Tensor
    edge_idx: List[torch.Tensor]
    # ground-truth oracle:
    ground_truth: Dict[str, float] = field(default_factory=dict)
    config: Dict = field(default_factory=dict)

    @property
    def n_nodes(self) -> int:
        return self.X.shape[1]

    @property
    def n_timesteps(self) -> int:
        return self.X.shape[0]

    @property
    def covariate_dim(self) -> int:
        return self.X.shape[2]


# ----------------------------- Graph generators ---------------------------- #

def _initial_graph(graph_type: str, n: int, p_or_m: float, rng: np.random.Generator) -> nx.Graph:
    """Generate the initial graph G_0 according to a chosen random-graph model."""
    seed = int(rng.integers(0, 2**31 - 1))
    if graph_type == "erdos_renyi":
        return nx.erdos_renyi_graph(n, p_or_m, seed=seed)
    if graph_type == "barabasi_albert":
        # Treat p_or_m as the m parameter (rounded, at least 1)
        m = max(1, int(round(p_or_m * n)) if p_or_m < 1 else int(p_or_m))
        return nx.barabasi_albert_graph(n, m, seed=seed)
    if graph_type == "configuration":
        # power-law degree sequence, even sum
        degrees = (rng.zipf(2.5, n).clip(1, n // 2)).astype(int)
        if degrees.sum() % 2 == 1:
            degrees[0] += 1
        G = nx.configuration_model(degrees, seed=seed)
        G = nx.Graph(G)  # remove parallel edges
        G.remove_edges_from(nx.selfloop_edges(G))
        return G
    raise ValueError(f"Unknown graph_type: {graph_type}")


def _rewire_graph(G: nx.Graph, rewire_prob: float, rng: np.random.Generator) -> nx.Graph:
    """
    Per-step rewiring: with probability `rewire_prob`, each edge is replaced by
    a random non-edge. Models ward transfers / changes in shared providers.
    """
    G_new = G.copy()
    edges = list(G_new.edges())
    n = G_new.number_of_nodes()
    nodes = list(G_new.nodes())
    if not edges:
        return G_new
    n_rewire = rng.binomial(len(edges), rewire_prob)
    if n_rewire == 0:
        return G_new
    edge_idx = rng.choice(len(edges), size=n_rewire, replace=False)
    for ei in edge_idx:
        u, v = edges[ei]
        G_new.remove_edge(u, v)
        # try a few times to find a non-edge
        for _ in range(10):
            a, b = rng.choice(nodes, size=2, replace=False)
            if a != b and not G_new.has_edge(a, b):
                G_new.add_edge(int(a), int(b))
                break
    return G_new


def _to_edge_index(G: nx.Graph, n_nodes: int) -> torch.Tensor:
    """Convert a NetworkX graph to a (2, E) torch edge_index, undirected (both directions)."""
    if G.number_of_edges() == 0:
        return torch.zeros(2, 0, dtype=torch.long)
    src, dst = [], []
    for u, v in G.edges():
        src.append(u); dst.append(v)
        src.append(v); dst.append(u)
    return torch.tensor([src, dst], dtype=torch.long)


def _neighbor_mean(values: np.ndarray, G: nx.Graph) -> np.ndarray:
    """Per-node mean of `values` over neighbors in G; isolated nodes get 0."""
    n = len(values)
    out = np.zeros(n, dtype=np.float64)
    for v in range(n):
        nbrs = list(G.neighbors(v))
        if nbrs:
            out[v] = float(np.mean(values[nbrs]))
    return out


# ----------------------------- Main generator ----------------------------- #

def generate_synthetic_panel(cfg: Dict, seed: int = 0) -> SyntheticPanel:
    """
    Simulate a panel dataset matching the proposal's structural model.

    Structural equations (linear-logit form, kept simple for transparent ground truth):

        X_{i,t}         ~ AR(1) Gaussian (independent across i)
        propensity      π_{i,t} = σ( w_X · X_{i,t} + w_g · g_{i,t-1} + w_A · A_{i,t-1} )
        A_{i,t}         ~ Bernoulli(π_{i,t})
        g_{i,t}         = mean_{j ∈ N_t(i)} A_{j,t}
        Y_{i,t+τ}       ~ Bernoulli( σ( η_{i,t} ) ),
            where  η_{i,t} = β_A · A_{i,t} + β_g · g_{i,t} + β_X · (sum X_{i,t}) + ε

    Ground truth (under the linear-logit specification, computed by oracle Monte Carlo):
        DATE(g) = E[ σ(β_A + β_g g + β_X X) − σ(β_g g + β_X X) ]
        SATE(a; g1, g0) = E[ σ(β_A a + β_g g1 + β_X X) − σ(β_A a + β_g g0 + β_X X) ]
        TATE = E[ σ(β_A + β_g · ḡ_1 + β_X X) − σ(β_g · ḡ_0 + β_X X) ]
            where ḡ_1, ḡ_0 are population-level exposures under the everyone-treat /
            everyone-control policies.
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    n      = int(cfg["n_nodes"])
    T      = int(cfg["n_timesteps"])
    d      = int(cfg["covariate_dim"])
    p_or_m = float(cfg["edge_prob"])
    rewire = float(cfg["rewire_prob"])
    tau    = int(cfg.get("outcome_horizon", 1))

    beta_A = float(cfg["beta_treat"])
    beta_g = float(cfg["beta_spillover"])
    beta_X = float(cfg["beta_covariate"])

    # --- (NEW, calibration condition C1) Optional unmeasured/time-varying confounder U.
    # U enters BOTH treatment assignment and the outcome, but is never written into X,
    # so the estimator cannot adjust for it. Because U is persistent (AR(1)), future
    # treatment stays correlated with the current outcome -> the future-treatment placebo
    # fires. All effects default OFF (w_U = beta_U = 0), preserving default behavior.
    lc = dict(cfg.get("latent_confounder", {}) or {})
    lc_on = bool(lc.get("enabled", False))
    w_U = float(lc.get("w_treatment", 1.2)) if lc_on else 0.0    # U -> treatment logit
    beta_U = float(lc.get("beta_outcome", 1.5)) if lc_on else 0.0  # U -> outcome logit
    rho_U = float(lc.get("rho", 0.8))                            # AR(1) persistence of U

    # --- (NEW, calibration condition C2) Optional latent spillover graph.
    # When enabled, the OUTCOME's spillover flows through an independent latent graph,
    # while the estimator still only ever sees the observed graph. A randomised graph is
    # then no worse than the observed one at explaining the outcome -> the
    # graph-randomized placebo fires. Default OFF -> spillover flows through observed graph.
    lsg = dict(cfg.get("latent_spillover_graph", {}) or {})
    lsg_on = bool(lsg.get("enabled", False))

    # --- Build temporal graph sequence (OBSERVED graph; this is what the estimator sees) ---
    G0 = _initial_graph(cfg["graph_type"], n, p_or_m, rng)
    graphs: List[nx.Graph] = [G0]
    for _ in range(T - 1):
        graphs.append(_rewire_graph(graphs[-1], rewire, rng))
    edge_idxs = [_to_edge_index(G, n) for G in graphs]

    # --- (NEW) Latent spillover-graph sequence (used ONLY to generate the outcome). ---
    if lsg_on:
        G0_star = _initial_graph(cfg["graph_type"], n, p_or_m, rng)
        graphs_star: List[nx.Graph] = [G0_star]
        for _ in range(T - 1):
            graphs_star.append(_rewire_graph(graphs_star[-1], rewire, rng))
    else:
        graphs_star = graphs  # outcome spillover flows through the observed graph

    # --- Simulate covariates X_{i,t} as independent AR(1) per coordinate ---
    X = np.zeros((T, n, d), dtype=np.float32)
    X[0] = rng.standard_normal((n, d)).astype(np.float32)
    phi = 0.7
    for t in range(1, T):
        X[t] = phi * X[t - 1] + math.sqrt(1 - phi**2) * rng.standard_normal((n, d)).astype(np.float32)

    # --- (NEW) Latent confounder trajectory U_{i,t} as AR(1); all-zeros when disabled. ---
    U = np.zeros((T, n), dtype=np.float64)
    if lc_on:
        U[0] = rng.standard_normal(n)
        for t in range(1, T):
            U[t] = rho_U * U[t - 1] + math.sqrt(max(1e-8, 1.0 - rho_U ** 2)) * rng.standard_normal(n)

    # propensity weights (fixed, known to the simulator only)
    w_X = rng.standard_normal(d).astype(np.float32) * 0.4
    w_g = 0.8
    w_A = 0.5

    A = np.zeros((T, n), dtype=np.float32)
    g_obs = np.zeros((T, n), dtype=np.float32)

    for t in range(T):
        # logits depending on covariates + lagged exposure / treatment
        x_term = X[t] @ w_X
        if t == 0:
            logits = x_term
        else:
            logits = x_term + w_g * g_obs[t - 1] + w_A * A[t - 1]
        logits = logits + w_U * U[t]  # (NEW) unmeasured confounder enters treatment assignment
        prop = 1.0 / (1.0 + np.exp(-logits))
        A[t] = (rng.uniform(size=n) < prop).astype(np.float32)
        g_obs[t] = _neighbor_mean(A[t], graphs[t]).astype(np.float32)

    # --- Simulate observed outcome Y_{i,t} from the structural model ---
    # Outcome is observed at time t (already shifted) so Y[t] aligns with (A[t], g[t]).
    # In real data this would be a τ-step-ahead binary indicator.
    X_sum = X.sum(axis=2)  # (T, N)
    # (NEW) The spillover term in the OUTCOME uses graphs_star (== observed graph unless
    # latent_spillover_graph.enabled). The estimator still only sees `edge_idxs`.
    if lsg_on:
        g_for_outcome = np.zeros((T, n), dtype=np.float32)
        for t in range(T):
            g_for_outcome[t] = _neighbor_mean(A[t], graphs_star[t]).astype(np.float32)
    else:
        g_for_outcome = g_obs
    eta = beta_A * A + beta_g * g_for_outcome + beta_X * X_sum + beta_U * U  # (NEW: + beta_U U)
    p_y = 1.0 / (1.0 + np.exp(-eta))
    Y = (rng.uniform(size=(T, n)) < p_y).astype(np.float32)

    mask = np.ones((T, n), dtype=np.float32)

    # ---- Compute oracle ground truth via Monte Carlo over (X, g) marginal --
    # For DATE(g): E_X [ σ(β_A + β_g g + β_X ΣX) − σ(β_g g + β_X ΣX) ]
    flat_X_sum = X_sum.reshape(-1)  # (T*N,)
    flat_U = U.reshape(-1)          # (NEW) realized confounder; averaged over in the oracle
    def _sigmoid(z): return 1.0 / (1.0 + np.exp(-z))

    g_levels = [0.0, 0.25, 0.5, 0.75]
    gt_DATE = {}
    gt_SATE = {}
    for gl in g_levels:
        y1 = _sigmoid(beta_A + beta_g * gl + beta_X * flat_X_sum + beta_U * flat_U)
        y0 = _sigmoid(beta_g * gl + beta_X * flat_X_sum + beta_U * flat_U)
        gt_DATE[gl] = float((y1 - y0).mean())
    # SATE at a=0: σ(β_g g1 + β_X X + β_U U) − σ(β_g g0 + β_X X + β_U U)
    g1, g0 = 0.75, 0.0
    y_g1_a0 = _sigmoid(beta_g * g1 + beta_X * flat_X_sum + beta_U * flat_U)
    y_g0_a0 = _sigmoid(beta_g * g0 + beta_X * flat_X_sum + beta_U * flat_U)
    gt_SATE[(0, g1, g0)] = float((y_g1_a0 - y_g0_a0).mean())
    y_g1_a1 = _sigmoid(beta_A + beta_g * g1 + beta_X * flat_X_sum + beta_U * flat_U)
    y_g0_a1 = _sigmoid(beta_A + beta_g * g0 + beta_X * flat_X_sum + beta_U * flat_U)
    gt_SATE[(1, g1, g0)] = float((y_g1_a1 - y_g0_a1).mean())

    # TATE: contrast of two policies (everyone-treat vs. everyone-control).
    # Under everyone-treat, every neighbor is treated, so g(1) ≡ 1; under everyone-
    # control, g(0) ≡ 0. (We ignore isolated nodes for simplicity.)
    y_all1 = _sigmoid(beta_A + beta_g * 1.0 + beta_X * flat_X_sum + beta_U * flat_U)
    y_all0 = _sigmoid(0.0  + beta_g * 0.0 + beta_X * flat_X_sum + beta_U * flat_U)
    gt_TATE = float((y_all1 - y_all0).mean())

    panel = SyntheticPanel(
        X=torch.from_numpy(X),
        A=torch.from_numpy(A),
        g=torch.from_numpy(g_obs),
        Y=torch.from_numpy(Y),
        mask=torch.from_numpy(mask),
        edge_idx=edge_idxs,
        ground_truth={
            "DATE": gt_DATE,
            "SATE": {f"a={a}_g1={g1}_g0={g0}": v for (a, g1, g0), v in gt_SATE.items()},
            "TATE": gt_TATE,
        },
        config=dict(cfg),
    )
    return panel


# ----------------------------- Quick self-check ---------------------------- #

if __name__ == "__main__":
    cfg = dict(
        graph_type="erdos_renyi",
        n_nodes=200,
        n_timesteps=8,
        edge_prob=0.05,
        rewire_prob=0.1,
        covariate_dim=4,
        outcome_horizon=1,
        beta_treat=0.8,
        beta_spillover=0.6,
        beta_covariate=0.5,
    )
    panel = generate_synthetic_panel(cfg, seed=0)
    print(f"X: {tuple(panel.X.shape)}, A: {tuple(panel.A.shape)}, "
          f"g: {tuple(panel.g.shape)}, Y: {tuple(panel.Y.shape)}")
    print(f"#edges per snapshot (first 3): "
          f"{[panel.edge_idx[t].shape[1] // 2 for t in range(3)]}")
    print(f"Ground-truth DATE(0.5)  = {panel.ground_truth['DATE'][0.5]:.4f}")
    print(f"Ground-truth TATE       = {panel.ground_truth['TATE']:.4f}")
