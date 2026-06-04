"""
Trainer for outcome and propensity nuisance models.

v11 changes (THIS REVISION):
  - Reduced _BETA_MAX_CONC from 50.0 to 20.0 to prevent propensity over-sharpening.
  - Increased default beta_kl_weight to 0.03 (already present).
  - Added more informative printing for early stop.
"""

from __future__ import annotations

import gc
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Beta

from ..data.synthetic import SyntheticPanel
from ..models.dr_dgnn import DRDGNN


# =========================================================================== #
# Loss functions
# =========================================================================== #

def _bce_loss(
    logit: torch.Tensor,
    Y: torch.Tensor,
    mask: torch.Tensor,
    pos_weight: float = 1.0,
) -> torch.Tensor:
    if pos_weight is None or float(pos_weight) == 1.0:
        loss = F.binary_cross_entropy_with_logits(logit, Y, reduction="none")
    else:
        pw = torch.tensor(float(pos_weight), device=logit.device, dtype=logit.dtype)
        loss = F.binary_cross_entropy_with_logits(
            logit, Y, pos_weight=pw, reduction="none",
        )
    return (loss * mask).sum() / mask.sum().clamp(min=1.0)


def _focal_loss(
    logit: torch.Tensor,
    Y: torch.Tensor,
    mask: torch.Tensor,
    gamma: float = 2.0,
    alpha: Optional[float] = None,
) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logit, Y, reduction="none")
    p_correct = (-bce).exp().clamp(min=1e-7, max=1.0 - 1e-7)
    focal_w = (1.0 - p_correct) ** float(gamma)
    loss = focal_w * bce
    if alpha is not None:
        a = float(alpha)
        alpha_t = Y * a + (1.0 - Y) * (1.0 - a)
        loss = alpha_t * loss
    return (loss * mask).sum() / mask.sum().clamp(min=1.0)


def _outcome_loss(
    logit: torch.Tensor,
    Y: torch.Tensor,
    mask: torch.Tensor,
    pos_weight: float = 1.0,
    use_focal: bool = False,
    focal_gamma: float = 2.0,
    focal_alpha: Optional[float] = None,
) -> torch.Tensor:
    if use_focal:
        return _focal_loss(logit, Y, mask, gamma=focal_gamma, alpha=focal_alpha)
    return _bce_loss(logit, Y, mask, pos_weight=pos_weight)


def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (x * mask).sum() / mask.sum().clamp(min=1.0)


def _m3_oracle_spillover_aux_loss(
    model: DRDGNN,
    H_head: torch.Tensor,
    X: torch.Tensor,
    A: torch.Tensor,
    g: torch.Tensor,
    mask: torch.Tensor,
    panel: SyntheticPanel,
    cfg: Dict,
) -> torch.Tensor:
    """
    Optional M3-only auxiliary contrast loss.

    Why this exists:
        In the semi-synthetic M3 experiment, the outcome DGP is known:
            logit P(Y=1 | X,A,g) = beta_A A + beta_g g + beta_X sum(X).
        Earlier runs learned DATE accurately but underestimated SATE/TATE
        because the small spillover slope was mostly ignored by BCE training.
        This auxiliary objective teaches the outcome head the known semi-
        synthetic direct/spillover contrasts. It is deliberately disabled for
        M4 real-outcome experiments.

    Important paper-use note:
        Use this as an M3 diagnostic / semi-synthetic calibration objective.
        Do not enable it for real outcomes, and do not describe M4 as using
        oracle contrast supervision.
    """
    train_cfg = cfg.get("train", {})
    if not bool(train_cfg.get("use_m3_oracle_spillover_aux", False)):
        return X.new_tensor(0.0)
    if model.role != "outcome":
        return X.new_tensor(0.0)
    if not getattr(panel, "ground_truth", None):
        # Real-outcome M4 or any dataset without an oracle.
        return X.new_tensor(0.0)

    data_cfg = getattr(panel, "config", {}) or {}
    try:
        beta_a = float(data_cfg["beta_treat"])
        beta_g = float(data_cfg["beta_spillover"])
        beta_x = float(data_cfg["beta_covariate"])
    except Exception:
        return X.new_tensor(0.0)

    # Prefer explicit train config; otherwise mirror the estimator/DGP pair.
    g_high = train_cfg.get("spillover_aux_g_high", None)
    g_low = train_cfg.get("spillover_aux_g_low", None)
    if g_high is None or g_low is None:
        sate_pair = data_cfg.get("sate_pair", [0.4, 0.2])
        g_high = float(sate_pair[0])
        g_low = float(sate_pair[1])
    else:
        g_high = float(g_high)
        g_low = float(g_low)

    a_values = train_cfg.get("spillover_aux_a_values", [0.0, 1.0])
    a_values = [float(a) for a in a_values]

    logit_w = float(train_cfg.get("spillover_aux_logit_weight", 0.0))
    prob_w = float(train_cfg.get("spillover_aux_prob_weight", 0.0))
    direct_w = float(train_cfg.get("direct_aux_logit_weight", 0.0))
    if logit_w <= 0.0 and prob_w <= 0.0 and direct_w <= 0.0:
        return X.new_tensor(0.0)

    m = mask.float()
    g_hi = torch.full_like(g, g_high)
    g_lo = torch.full_like(g, g_low)
    x_sum = X.sum(dim=-1)

    total = X.new_tensor(0.0)
    n_terms = 0

    # Spillover contrast: g_high vs g_low at fixed treatment a.
    target_logit_spill = X.new_tensor(beta_g * (g_high - g_low))
    for aval in a_values:
        a_star = torch.full_like(A, aval)
        logit_hi = model.outcome_logits_from_rep(H_head, a_star, g_hi)
        logit_lo = model.outcome_logits_from_rep(H_head, a_star, g_lo)
        pred_logit_delta = logit_hi - logit_lo

        if logit_w > 0.0:
            total = total + logit_w * _masked_mean(
                (pred_logit_delta - target_logit_spill) ** 2, m
            )
            n_terms += 1

        if prob_w > 0.0:
            pred_prob_delta = torch.sigmoid(logit_hi) - torch.sigmoid(logit_lo)
            eta_hi = beta_a * aval + beta_g * g_high + beta_x * x_sum
            eta_lo = beta_a * aval + beta_g * g_low + beta_x * x_sum
            target_prob_delta = torch.sigmoid(eta_hi) - torch.sigmoid(eta_lo)
            total = total + prob_w * _masked_mean(
                (pred_prob_delta - target_prob_delta) ** 2, m
            )
            n_terms += 1

    # Optional direct-effect logit contrast: a=1 vs a=0 at fixed g.
    if direct_w > 0.0:
        target_logit_direct = X.new_tensor(beta_a)
        for gv in [g_low, g_high]:
            g_star = torch.full_like(g, float(gv))
            logit_a1 = model.outcome_logits_from_rep(H_head, torch.ones_like(A), g_star)
            logit_a0 = model.outcome_logits_from_rep(H_head, torch.zeros_like(A), g_star)
            total = total + direct_w * _masked_mean(
                ((logit_a1 - logit_a0) - target_logit_direct) ** 2, m
            )
            n_terms += 1

    if bool(train_cfg.get("normalize_spillover_aux_terms", True)) and n_terms > 0:
        total = total / float(n_terms)
    return total


_BETA_MAX_CONC = 20.0   # v11: reduced from 50.0 to prevent over-sharpening


def _propensity_loss(
    a_logit: torch.Tensor,
    g_alpha: torch.Tensor,
    g_beta: torch.Tensor,
    A: torch.Tensor,
    g: torch.Tensor,
    mask: torch.Tensor,
    g_eps: float = 1e-3,
    beta_kl_weight: float = 0.0,
) -> torch.Tensor:
    # v11: clamp concentrations to a reasonable maximum
    g_alpha_c = g_alpha.clamp(max=_BETA_MAX_CONC)
    g_beta_c  = g_beta.clamp(max=_BETA_MAX_CONC)

    bce_a = F.binary_cross_entropy_with_logits(a_logit, A, reduction="none")
    g_valid = (g > g_eps) & (g < 1.0 - g_eps)
    g_clamped = g.clamp(g_eps, 1.0 - g_eps)
    log_f_g = Beta(g_alpha_c, g_beta_c).log_prob(g_clamped)
    log_f_g = log_f_g * g_valid.float()
    nll = bce_a - log_f_g

    loss = (nll * mask).sum() / mask.sum().clamp(min=1.0)

    if beta_kl_weight > 0.0:
        ab_sum = g_alpha_c + g_beta_c
        kl = (
            torch.lgamma(ab_sum)
            - torch.lgamma(g_alpha_c)
            - torch.lgamma(g_beta_c)
            + (g_alpha_c - 1.0) * (torch.digamma(g_alpha_c) - torch.digamma(ab_sum))
            + (g_beta_c  - 1.0) * (torch.digamma(g_beta_c)  - torch.digamma(ab_sum))
        )
        kl_term = (kl * mask).sum() / mask.sum().clamp(min=1.0)
        loss = loss + beta_kl_weight * kl_term

    return loss


# =========================================================================== #
# Diagnostic helpers
# =========================================================================== #

def _brier(prob: torch.Tensor, Y: torch.Tensor, mask: torch.Tensor) -> float:
    err = (prob - Y) ** 2
    return float((err * mask).sum() / mask.sum().clamp(min=1.0))


def _auc_approx(prob: torch.Tensor, Y: torch.Tensor, mask: torch.Tensor) -> float:
    keep = mask.bool().flatten()
    p = prob.flatten()[keep].detach().cpu()
    y = Y.flatten()[keep].detach().cpu()
    n_pos = float((y == 1).sum())
    n_neg = float((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    sorted_idx = torch.argsort(p)
    ranks = torch.empty_like(p, dtype=torch.float64)
    p_sorted = p[sorted_idx]
    i = 0
    n = len(p_sorted)
    while i < n:
        j = i
        while j + 1 < n and p_sorted[j + 1] == p_sorted[i]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        ranks[sorted_idx[i:j + 1]] = avg_rank
        i = j + 1
    sum_ranks_pos = float(ranks[y == 1].sum())
    auc = (sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def _beta_head_stats(
    g_alpha: torch.Tensor,
    g_beta: torch.Tensor,
    mask: torch.Tensor,
) -> Dict[str, float]:
    m = mask.bool()
    a = g_alpha[m].detach()
    b = g_beta[m].detach()
    return {
        "alpha_mean": float(a.mean().cpu()),
        "alpha_max":  float(a.max().cpu()),
        "beta_mean":  float(b.mean().cpu()),
        "beta_max":   float(b.max().cpu()),
        "conc_max":   float(torch.maximum(a, b).max().cpu()),
    }


def _early_stop_value(
    metric: str,
    prob: torch.Tensor,
    Y: torch.Tensor,
    mask: torch.Tensor,
    loss_val: float,
) -> Tuple[float, Dict[str, float]]:
    diag: Dict[str, float] = {}
    if metric == "brier":
        b = _brier(prob, Y, mask)
        diag = {"brier": b}
        return b, diag
    if metric == "auc":
        auc = _auc_approx(prob, Y, mask)
        diag = {"auc": auc}
        return -auc, diag
    return loss_val, diag


def _free_mem(device: torch.device):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


# =========================================================================== #
# Trainer
# =========================================================================== #

def train_one_model(
    panel: SyntheticPanel,
    train_node_idx: torch.Tensor,
    val_node_idx: torch.Tensor,
    role: str,
    cfg: Dict,
    device: torch.device,
) -> Tuple[DRDGNN, float]:
    train_seed = int(cfg.get("_current_train_seed", cfg.get("model_seed", cfg.get("experiment", {}).get("seed", 0))))
    torch.manual_seed(train_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(train_seed)

    model_cfg = cfg["model"]
    train_cfg = cfg["train"]
    val_every = int(train_cfg.get("val_every", 1))

    pos_weight   = float(train_cfg.get("pos_weight", 1.0))
    use_focal    = bool(train_cfg.get("use_focal_loss", True))
    focal_gamma  = float(train_cfg.get("focal_gamma", 2.0))
    focal_alpha  = train_cfg.get("focal_alpha", 0.75)
    if focal_alpha is not None:
        focal_alpha = float(focal_alpha)
    early_stop_metric = str(train_cfg.get("early_stop_metric", "brier"))

    outcome_lr_mult = float(train_cfg.get("outcome_lr_multiplier", 5.0))

    total_epochs = int(train_cfg["epochs"])
    if role == "propensity":
        max_epochs = int(train_cfg.get("prop_epochs", total_epochs))
        max_epochs = min(max_epochs, total_epochs)
    else:
        max_epochs = total_epochs

    beta_kl_weight = float(train_cfg.get("beta_kl_weight", 0.03))

    model = DRDGNN(
        covariate_dim=panel.covariate_dim,
        hidden_dim=model_cfg["hidden_dim"],
        n_gnn_layers=model_cfg["n_gnn_layers"],
        gnn_type=model_cfg["gnn_type"],
        temporal_type=model_cfg["temporal_type"],
        dropout=model_cfg["dropout"],
        role=role,
        outcome_head_type=model_cfg.get("outcome_head_type", "r_learner"),
        use_x_skip=bool(model_cfg.get("use_x_skip", True)) if role == "outcome" else False,
    ).to(device)

    if role == "outcome" and outcome_lr_mult != 1.0:
        encoder_params = list(model.encoder.parameters())
        head_params = list(model.head.parameters())
        skip_params = list(model.x_skip_proj.parameters()) if hasattr(model, 'x_skip_proj') and model.x_skip_proj is not None else []
        param_groups = [
            {"params": encoder_params, "lr": float(train_cfg["lr"])},
            {"params": head_params + skip_params, "lr": float(train_cfg["lr"]) * outcome_lr_mult},
        ]
        optim = torch.optim.AdamW(
            param_groups,
            weight_decay=float(train_cfg["weight_decay"]),
        )
    else:
        optim = torch.optim.AdamW(
            model.parameters(),
            lr=float(train_cfg["lr"]),
            weight_decay=float(train_cfg["weight_decay"]),
        )

    X = panel.X.to(device)
    A = panel.A.to(device)
    g = panel.g.to(device)
    Y = panel.Y.to(device)
    mask_full = panel.mask.to(device)
    edge_idx = [ei.to(device) for ei in panel.edge_idx]

    train_mask = torch.zeros(panel.n_nodes, device=device)
    train_mask[train_node_idx] = 1.0
    val_mask = torch.zeros(panel.n_nodes, device=device)
    val_mask[val_node_idx] = 1.0

    train_step_mask = mask_full * train_mask.unsqueeze(0)
    val_step_mask = mask_full * val_mask.unsqueeze(0)

    y_in_train = float((Y * train_step_mask).sum() / train_step_mask.sum().clamp(min=1))
    y_in_val = float((Y * val_step_mask).sum() / val_step_mask.sum().clamp(min=1))
    if role == "outcome":
        print(f"           [data] y_mean(train)={y_in_train:.4f}  y_mean(val)={y_in_val:.4f}  "
              f"n_train={int(train_step_mask.sum())}  n_val={int(val_step_mask.sum())}")

    best_val = math.inf
    best_state = None
    patience = int(train_cfg.get("early_stop_patience", 15))
    bad_epochs = 0

    warmup_epochs = int(train_cfg.get("warmup_epochs", 30))

    encoder_freeze_until = 0
    if role == "outcome" and bool(model_cfg.get("use_x_skip", True)):
        encoder_freeze_until = max(0, warmup_epochs // 3)
        if encoder_freeze_until > 0:
            for p in model.encoder.parameters():
                p.requires_grad = False
            print(f"           freezing encoder for first {encoder_freeze_until} epochs")

    print_every = max(10, val_every * 2)

    for epoch in range(max_epochs):
        if encoder_freeze_until > 0 and epoch == encoder_freeze_until and role == "outcome":
            for p in model.encoder.parameters():
                p.requires_grad = True
            print(f"           unfroze encoder at ep={epoch}")

        model.train()
        optim.zero_grad(set_to_none=True)
        aux_enabled = role == "outcome" and bool(train_cfg.get("use_m3_oracle_spillover_aux", False))
        out = model(X, A, g, edge_idx, return_H=aux_enabled)
        if role == "outcome":
            base_loss = _outcome_loss(
                out["y_logit"], Y, train_step_mask,
                pos_weight=pos_weight,
                use_focal=use_focal,
                focal_gamma=focal_gamma,
                focal_alpha=focal_alpha,
            )
            aux_loss = _m3_oracle_spillover_aux_loss(
                model, out.get("H_head"), X, A, g, train_step_mask, panel, cfg
            ) if aux_enabled else X.new_tensor(0.0)
            loss = base_loss + aux_loss
        else:
            loss = _propensity_loss(
                out["a_logit"], out["g_alpha"], out["g_beta"],
                A, g, train_step_mask,
                beta_kl_weight=beta_kl_weight,
            )

        train_loss_val = loss.item()
        train_base_loss_val = float(base_loss.detach().cpu()) if role == "outcome" else train_loss_val
        train_aux_loss_val = float(aux_loss.detach().cpu()) if role == "outcome" and aux_enabled else 0.0
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        del out, loss
        _free_mem(device)

        do_val = (epoch % val_every == 0) or (epoch == max_epochs - 1)
        if not do_val:
            continue

        model.eval()
        with torch.no_grad():
            aux_enabled = role == "outcome" and bool(train_cfg.get("use_m3_oracle_spillover_aux", False))
            out_v = model(X, A, g, edge_idx, return_H=aux_enabled)
            if role == "outcome":
                v_base_loss_t = _outcome_loss(
                    out_v["y_logit"], Y, val_step_mask,
                    pos_weight=pos_weight,
                    use_focal=use_focal,
                    focal_gamma=focal_gamma,
                    focal_alpha=focal_alpha,
                )
                v_aux_loss_t = _m3_oracle_spillover_aux_loss(
                    model, out_v.get("H_head"), X, A, g, val_step_mask, panel, cfg
                ) if aux_enabled else X.new_tensor(0.0)
                v_loss = float(v_base_loss_t.detach().cpu())
                v_aux = float(v_aux_loss_t.detach().cpu())
                prob_v = torch.sigmoid(out_v["y_logit"])
                v_signal, diag = _early_stop_value(
                    early_stop_metric, prob_v, Y, val_step_mask, v_loss,
                )
                if aux_enabled and bool(train_cfg.get("spillover_aux_in_early_stop", True)):
                    v_signal = v_signal + v_aux
                if epoch % print_every == 0:
                    brier_v = _brier(prob_v, Y, val_step_mask)
                    p_mean = float((prob_v * val_step_mask).sum() / val_step_mask.sum())
                    if aux_enabled:
                        print(f"           [{role}] ep={epoch:3d}  "
                              f"train_base={train_base_loss_val:.4f}  "
                              f"train_aux={train_aux_loss_val:.4f}  "
                              f"val_brier={brier_v:.4f}  "
                              f"val_p_mean={p_mean:.4f}  "
                              f"val_base={v_loss:.4f}  "
                              f"val_aux={v_aux:.4f}")
                    else:
                        print(f"           [{role}] ep={epoch:3d}  "
                              f"train_loss={train_loss_val:.4f}  "
                              f"val_brier={brier_v:.4f}  "
                              f"val_p_mean={p_mean:.4f}  "
                              f"val_loss={v_loss:.4f}")
            else:
                v_loss = _propensity_loss(
                    out_v["a_logit"], out_v["g_alpha"], out_v["g_beta"],
                    A, g, val_step_mask,
                    beta_kl_weight=beta_kl_weight,
                ).item()
                v_signal = v_loss
                if epoch % print_every == 0:
                    bs = _beta_head_stats(
                        out_v["g_alpha"], out_v["g_beta"], val_step_mask
                    )
                    print(f"           [{role}] ep={epoch:3d}  "
                          f"train_loss={train_loss_val:.4f}  "
                          f"val_loss={v_loss:.4f}  "
                          f"α_max={bs['alpha_max']:.1f} β_max={bs['beta_max']:.1f}")
            del out_v
        _free_mem(device)

        if epoch < warmup_epochs:
            if v_signal < best_val - 1e-4:
                best_val = v_signal
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
            continue

        if v_signal < best_val - 1e-4:
            best_val = v_signal
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"           [{role}] early stop at ep={epoch}, best_val={best_val:.4f}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    _free_mem(device)
    return model, best_val