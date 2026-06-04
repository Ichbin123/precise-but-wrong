"""
DR-DGNN model: outcome head + joint propensity head over (a, g).

Fix log (v7.1 — THIS REVISION):

  The v7 diagnostic revealed that the GNN+GRU encoder produces H that is
  LESS informative than raw X at early training stages. A simple MLP on
  (X, A, g) achieves Brier=0.166, while the full DR-DGNN only reaches
  0.223 after 60 epochs. The encoder's lagged input (A_{t-1}, g_{t-1})
  combined with a GRU that hasn't converged means H ≈ noise early on.

  v7.1 adds a SKIP CONNECTION from raw X_{i,t} to the outcome head:

      H_combined = [H_encoder ; X_proj]     (concatenation)

  where X_proj = Linear(X_{i,t}, skip_dim). This ensures:
    - The outcome head always has access to the raw covariate signal
    - The encoder's contribution is ADDITIVE — if it helps, great; if
      not, the head can fall back to (X_proj, A, g) ≈ the MLP baseline
    - Training converges faster because the head gets useful features
      from epoch 0 instead of waiting for the encoder to learn

  This is the same principle as ResNet/DenseNet skip connections, applied
  at the module level between encoder and head.

  Additionally:
    - Removed the shared g_embed (v7 fix retained: separate embeddings)
    - Removed 0.1× τ̂ initialization (v7 fix retained: Xavier uniform)
    - The use_x_skip parameter defaults to True for outcome models

Fix log (v6/v7, retained): R-Learner head, separate g_embed, Xavier init.
Fix log (v4, retained): causal lag.
Fix log (v3, retained): return_H.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .st_gnn import STGNNEncoder


# --------------------------------------------------------------------------- #
# Outcome heads
# --------------------------------------------------------------------------- #

class SimpleOutcomeHead(nn.Module):
    """v4 head: μ̂ = MLP([h, a, g]). Kept for backwards compatibility."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim + 2, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, H: torch.Tensor, a: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        z = torch.cat([H, a.unsqueeze(-1), g.unsqueeze(-1)], dim=-1)
        return self.mlp(z).squeeze(-1)


class RLearnerOutcomeHead(nn.Module):
    """
    v7.1 head: μ̂(h, a, g) = μ̂_base(h, g) + a · τ̂(h, g).

    Where h is the COMBINED representation [H_encoder ; X_proj] when
    use_x_skip=True, or just H_encoder when False.
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        g_emb_dim = max(8, hidden_dim // 4)

        self.g_embed_base = nn.Sequential(
            nn.Linear(1, g_emb_dim),
            nn.ELU(),
            nn.Linear(g_emb_dim, g_emb_dim),
        )
        self.g_embed_tau = nn.Sequential(
            nn.Linear(1, g_emb_dim),
            nn.ELU(),
            nn.Linear(g_emb_dim, g_emb_dim),
        )

        in_dim = hidden_dim + g_emb_dim

        self.base = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.tau = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self._init_weights()

    def _init_weights(self):
        for module in [self.base, self.tau, self.g_embed_base, self.g_embed_tau]:
            for m in module.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    def forward(self, H: torch.Tensor, a: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        g_unsq = g.unsqueeze(-1)

        g_emb_b = self.g_embed_base(g_unsq)
        z_base = torch.cat([H, g_emb_b], dim=-1)
        base = self.base(z_base).squeeze(-1)

        g_emb_t = self.g_embed_tau(g_unsq)
        z_tau = torch.cat([H, g_emb_t], dim=-1)
        tau = self.tau(z_tau).squeeze(-1)

        return base + a * tau


class StructuralSpilloverOutcomeHead(nn.Module):
    """
    Structured outcome head for direct/spillover decomposition.

    Logit model:
        eta(h, a, g) = base(h) + tau_a(h) * a
                       + tau_g(h) * (g - g_center)
                       + tau_ag(h) * a * (g - g_center)
                       + residual(h, a, g)

    The previous R-learner head allowed g to enter only through generic MLP
    embeddings. In M3 this learned DATE well but nearly erased SATE because the
    outcome loss is dominated by covariates and the direct effect. This head
    makes the spillover channel explicit, so SATE is no longer represented as a
    small difference between two generic MLP evaluations.
    """

    def __init__(self, hidden_dim: int, g_center: float = 0.3, residual_scale: float = 0.10):
        super().__init__()
        self.g_center = float(g_center)
        self.residual_scale = float(residual_scale)

        def block(out_dim: int = 1) -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ELU(),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ELU(),
                nn.Linear(hidden_dim // 2, out_dim),
            )

        self.base = block(1)
        self.tau_a = block(1)
        self.tau_g = block(1)
        self.tau_ag = block(1)
        self.residual = nn.Sequential(
            nn.Linear(hidden_dim + 2, hidden_dim // 2),
            nn.ELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self._init_weights()

    def _init_weights(self):
        for module in [self.base, self.tau_a, self.tau_g, self.tau_ag, self.residual]:
            for m in module.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

        # Mild positive initialization for the global spillover channel.
        # This is not a fixed constraint: the network can learn negative or zero
        # spillover if supported by the data. It only prevents the tiny SATE
        # signal from being erased at initialization.
        last_tau_g = self.tau_g[-1]
        if isinstance(last_tau_g, nn.Linear) and last_tau_g.bias is not None:
            nn.init.constant_(last_tau_g.bias, 0.30)
        last_tau_ag = self.tau_ag[-1]
        if isinstance(last_tau_ag, nn.Linear) and last_tau_ag.bias is not None:
            nn.init.constant_(last_tau_ag.bias, 0.05)

    def forward(self, H: torch.Tensor, a: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        g_c = g - self.g_center
        base = self.base(H).squeeze(-1)
        tau_a = self.tau_a(H).squeeze(-1)
        tau_g = self.tau_g(H).squeeze(-1)
        tau_ag = self.tau_ag(H).squeeze(-1)

        residual_in = torch.cat([H, a.unsqueeze(-1), g_c.unsqueeze(-1)], dim=-1)
        residual = self.residual(residual_in).squeeze(-1)

        return (
            base
            + tau_a * a
            + tau_g * g_c
            + tau_ag * a * g_c
            + self.residual_scale * residual
        )


def _make_outcome_head(hidden_dim: int, head_type: str = "simple") -> nn.Module:
    head_type = (head_type or "simple").lower()
    if head_type == "simple":
        return SimpleOutcomeHead(hidden_dim)
    if head_type in ("r_learner", "rlearner", "decomposed"):
        return RLearnerOutcomeHead(hidden_dim)
    if head_type in ("structural_spillover", "spillover", "direct_spillover"):
        return StructuralSpilloverOutcomeHead(hidden_dim)
    raise ValueError(
        f"Unknown outcome_head_type: {head_type!r}. "
        f"Choose one of: 'simple', 'r_learner', 'structural_spillover'."
    )


# --------------------------------------------------------------------------- #
# Propensity head
# --------------------------------------------------------------------------- #

class PropensityHead(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.bernoulli_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.beta_head = nn.Sequential(
            nn.Linear(hidden_dim + 1, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ELU(),
            nn.Linear(hidden_dim // 2, 2),
        )

    def forward(self, H: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logit_a = self.bernoulli_head(H).squeeze(-1)
        beta_inp = torch.cat([H, a.unsqueeze(-1)], dim=-1)
        ab = self.beta_head(beta_inp)
        alpha = F.softplus(ab[..., 0]) + 1e-3
        beta = F.softplus(ab[..., 1]) + 1e-3
        return logit_a, alpha, beta


# --------------------------------------------------------------------------- #
# Causal-lag helper
# --------------------------------------------------------------------------- #

def _causal_lag(z: torch.Tensor) -> torch.Tensor:
    pad = torch.zeros_like(z[:1])
    return torch.cat([pad, z[:-1]], dim=0)


# --------------------------------------------------------------------------- #
# Full model
# --------------------------------------------------------------------------- #

class DRDGNN(nn.Module):
    """
    Single-purpose DR-DGNN model.

    v7.1 NEW: use_x_skip=True adds a skip connection from raw X to the
    outcome head. The head sees [H_encoder ; X_proj] instead of just
    H_encoder, ensuring it can always leverage the raw covariate signal
    while the encoder catches up.
    """

    def __init__(
        self,
        covariate_dim: int,
        hidden_dim: int = 64,
        n_gnn_layers: int = 2,
        gnn_type: str = "gat",
        temporal_type: str = "gru",
        dropout: float = 0.1,
        role: str = "outcome",
        outcome_head_type: str = "simple",
        use_x_skip: bool = False,
    ):
        super().__init__()
        if role not in ("outcome", "propensity"):
            raise ValueError(f"Unknown role: {role}")
        self.role = role
        self.outcome_head_type = outcome_head_type
        self.use_x_skip = use_x_skip and (role == "outcome")
        self._covariate_dim = covariate_dim

        self.encoder = STGNNEncoder(
            input_dim=covariate_dim + 2,
            hidden_dim=hidden_dim,
            n_gnn_layers=n_gnn_layers,
            gnn_type=gnn_type,
            temporal_type=temporal_type,
            dropout=dropout,
        )

        # v7.1: skip-connection projection from raw X to a lower-dim space
        if self.use_x_skip:
            skip_dim = max(16, hidden_dim // 4)
            self.x_skip_proj = nn.Sequential(
                nn.Linear(covariate_dim, skip_dim),
                nn.ELU(),
                nn.Linear(skip_dim, skip_dim),
            )
            head_input_dim = hidden_dim + skip_dim
        else:
            self.x_skip_proj = None
            head_input_dim = hidden_dim

        if role == "outcome":
            self.head = _make_outcome_head(head_input_dim, outcome_head_type)
        else:
            self.head = PropensityHead(hidden_dim)

    def encode_for_head(
        self,
        X: torch.Tensor,
        A: torch.Tensor,
        g: torch.Tensor,
        edge_index_list: List[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode the observed history once and return both representations.

        Returns:
            H_encoder: raw encoder representation, used by the propensity head.
            H_head: representation consumed by the outcome head. For outcome
                models with `use_x_skip=True`, this is [H_encoder ; X_proj].
        """
        A_lag = _causal_lag(A)
        g_lag = _causal_lag(g)
        H_encoder = self.encoder(X, A_lag, g_lag, edge_index_list)
        if self.use_x_skip and self.x_skip_proj is not None:
            X_proj = self.x_skip_proj(X)
            H_head = torch.cat([H_encoder, X_proj], dim=-1)
        else:
            H_head = H_encoder
        return H_encoder, H_head

    def outcome_logits_from_rep(
        self,
        H_head: torch.Tensor,
        a_eval: torch.Tensor,
        g_eval: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate the outcome head on a cached head representation."""
        if self.role != "outcome":
            raise RuntimeError("outcome_logits_from_rep is only valid for outcome models")
        return self.head(H_head, a_eval, g_eval)

    def forward(
        self,
        X: torch.Tensor,
        A: torch.Tensor,
        g: torch.Tensor,
        edge_index_list: List[torch.Tensor],
        a_eval: torch.Tensor = None,
        g_eval: torch.Tensor = None,
        return_H: bool = False,
    ) -> Dict[str, torch.Tensor]:
        H_encoder, H_head = self.encode_for_head(X, A, g, edge_index_list)

        a_use = A if a_eval is None else a_eval
        g_use = g if g_eval is None else g_eval

        if self.role == "outcome":
            logit = self.outcome_logits_from_rep(H_head, a_use, g_use)
            out = {"y_logit": logit}
        else:
            logit_a, alpha, beta = self.head(H_encoder, a_use)
            out = {"a_logit": logit_a, "g_alpha": alpha, "g_beta": beta}
        if return_H:
            out["H"] = H_encoder
            out["H_head"] = H_head
        return out

    def compute_g_comp(
        self,
        X: torch.Tensor,
        A: torch.Tensor,
        g: torch.Tensor,
        edge_index_list: List[torch.Tensor],
        g_eval_values: List[float] = None,
        mask: torch.Tensor = None,
    ) -> Dict[float, float]:
        if self.role != "outcome":
            return {}
        if g_eval_values is None:
            g_eval_values = [0.0, 0.2, 0.4, 0.6, 0.8]

        self.eval()
        with torch.no_grad():
            _, H = self.encode_for_head(X, A, g, edge_index_list)

            result = {}
            for gv in g_eval_values:
                g_star = torch.full_like(g, gv)
                a1 = torch.ones_like(A)
                a0 = torch.zeros_like(A)
                logit1 = self.head(H, a1, g_star)
                logit0 = self.head(H, a0, g_star)
                p1 = torch.sigmoid(logit1)
                p0 = torch.sigmoid(logit0)
                diff = p1 - p0
                if mask is not None:
                    m = mask.to(diff.device).float()
                    result[gv] = float((diff * m).sum() / m.sum().clamp(min=1.0))
                else:
                    result[gv] = float(diff.mean())
        return result
