#!/usr/bin/env python
"""
Diagnostic script: isolate why the outcome model isn't learning.

Run AFTER placing the v7 fixed files. This script:
  1. Builds the panel (from cache if available)
  2. Creates a TINY outcome model (same architecture, small dims)
  3. Trains for 50 epochs logging TRAIN loss, val brier, gradient norms
  4. Checks whether the model beats the constant predictor

This helps distinguish:
  A) Architecture bug (model CAN'T learn) — Brier stays at ~0.25
  B) Optimization bug (model COULD learn but doesn't converge) — 
     train loss drops but val doesn't
  C) Data issue (Y has no signal from A, g) — even oracle can't predict
"""
from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from oa_drdgnn.data.mimic_loader import load_mimic_panel


def _brier(logit, Y, mask):
    p = torch.sigmoid(logit)
    return float(((p - Y)**2 * mask).sum() / mask.sum())


def main():
    # Load config
    cfg_path = ROOT / "configs" / "semi_synthetic.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    # Override for quick test
    cfg["data"]["mimic_path"] = sys.argv[1] if len(sys.argv) > 1 else cfg["data"]["mimic_path"]

    print("=" * 60)
    print("DIAGNOSTIC: Outcome model learning check")
    print("=" * 60)

    panel = load_mimic_panel(cfg["data"], simulate_outcome=False)
    device = torch.device("cpu")

    X = panel.X.to(device)
    A = panel.A.to(device)
    g = panel.g.to(device)
    Y = panel.Y.to(device)
    mask = panel.mask.to(device)

    T, N, d = X.shape
    y_mean = float((Y * mask).sum() / mask.sum())
    brier_constant = y_mean * (1 - y_mean)
    print(f"\nPanel: T={T}, N={N}, d={d}")
    print(f"y_mean = {y_mean:.4f}")
    print(f"Brier(constant predictor) = {brier_constant:.4f}")
    print(f"mean(A) = {float(A.mean()):.4f}")
    print(f"mean(g) = {float(g.mean()):.4f}")
    print(f"g percentiles: {np.percentile(g.numpy().flatten(), [0,25,50,75,100])}")

    # ---- Test 1: Can a simple logistic regression beat constant? ----
    print("\n--- Test 1: Logistic regression on flattened (X, A, g) → Y ---")
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss

    Xf = X.numpy().reshape(-1, d)
    Af = A.numpy().reshape(-1, 1)
    gf = g.numpy().reshape(-1, 1)
    Yf = Y.numpy().reshape(-1)
    mf = mask.numpy().reshape(-1) > 0.5

    features = np.concatenate([Xf[mf], Af[mf], gf[mf]], axis=1)
    labels = Yf[mf]
    
    # Train/val split
    n = len(labels)
    idx = np.random.default_rng(42).permutation(n)
    train_idx = idx[:int(0.8*n)]
    val_idx = idx[int(0.8*n):]

    lr = LogisticRegression(max_iter=1000, C=1.0)
    lr.fit(features[train_idx], labels[train_idx])
    
    p_train = lr.predict_proba(features[train_idx])[:, 1]
    p_val = lr.predict_proba(features[val_idx])[:, 1]
    
    brier_lr_train = brier_score_loss(labels[train_idx], p_train)
    brier_lr_val = brier_score_loss(labels[val_idx], p_val)
    print(f"  Brier(LR, train) = {brier_lr_train:.4f}")
    print(f"  Brier(LR, val)   = {brier_lr_val:.4f}")
    print(f"  Brier(constant)  = {brier_constant:.4f}")
    
    if brier_lr_val >= brier_constant * 0.95:
        print("  ⚠ LR can't beat constant → Y has very weak signal from (X, A, g)")
        print("    This is EXPECTED for real HAI outcomes (M4) — the DGP is unknown")
        print("    and HAI may not be strongly predicted by these covariates.")
    else:
        print(f"  ✓ LR beats constant by {(1 - brier_lr_val/brier_constant)*100:.1f}%")

    # Check A coefficient
    a_coef = lr.coef_[0][-2]
    g_coef = lr.coef_[0][-1]
    print(f"  LR coefficient for A: {a_coef:.4f}")
    print(f"  LR coefficient for g: {g_coef:.4f}")

    # ---- Test 2: What Y distribution do different A/g subgroups have? ----
    print("\n--- Test 2: Y rates by (A, g) subgroups ---")
    a_flat = A.numpy().flatten()[mf.flatten()]
    g_flat = g.numpy().flatten()[mf.flatten()]
    y_flat = Y.numpy().flatten()[mf.flatten()]

    # A=0 vs A=1
    print(f"  P(Y=1 | A=0) = {y_flat[a_flat==0].mean():.4f}  (n={int((a_flat==0).sum())})")
    print(f"  P(Y=1 | A=1) = {y_flat[a_flat==1].mean():.4f}  (n={int((a_flat==1).sum())})")
    
    # g quartiles
    g_q = np.percentile(g_flat, [25, 50, 75])
    for lo, hi, label in [(0, g_q[0], "Q1"), (g_q[0], g_q[1], "Q2"),
                          (g_q[1], g_q[2], "Q3"), (g_q[2], 1.01, "Q4")]:
        sel = (g_flat >= lo) & (g_flat < hi)
        if sel.sum() > 0:
            print(f"  P(Y=1 | g∈[{lo:.2f},{hi:.2f})) = {y_flat[sel].mean():.4f}  (n={int(sel.sum())})")

    # ---- Test 3: Simple MLP (no GNN) on same data ----
    print("\n--- Test 3: Simple MLP on (X_t, A_t, g_t) → Y_t (no graph) ---")
    
    class SimpleMLP(torch.nn.Module):
        def __init__(self, d_in, d_hid=64):
            super().__init__()
            self.net = torch.nn.Sequential(
                torch.nn.Linear(d_in, d_hid),
                torch.nn.ELU(),
                torch.nn.Linear(d_hid, d_hid),
                torch.nn.ELU(),
                torch.nn.Linear(d_hid, 1),
            )
        def forward(self, x):
            return self.net(x).squeeze(-1)
    
    feats_t = torch.tensor(features, dtype=torch.float32)
    labels_t = torch.tensor(labels, dtype=torch.float32)
    train_f = feats_t[train_idx]
    train_y = labels_t[train_idx]
    val_f = feats_t[val_idx]
    val_y = labels_t[val_idx]
    
    mlp = SimpleMLP(d_in=features.shape[1])
    opt = torch.optim.Adam(mlp.parameters(), lr=1e-3)
    
    for ep in range(200):
        mlp.train()
        logit = mlp(train_f)
        loss = F.binary_cross_entropy_with_logits(logit, train_y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        
        if ep % 50 == 0 or ep == 199:
            mlp.eval()
            with torch.no_grad():
                p_val_mlp = torch.sigmoid(mlp(val_f))
                brier_mlp = float(((p_val_mlp - val_y)**2).mean())
            print(f"  epoch {ep:3d}: train_loss={loss.item():.4f}  val_brier={brier_mlp:.4f}")

    print(f"  Brier(constant) = {brier_constant:.4f}")
    
    # ---- Test 4: Check mask validity ----
    print("\n--- Test 4: Mask statistics ---")
    print(f"  mask sum = {float(mask.sum())}")
    print(f"  mask mean = {float(mask.mean()):.4f}")
    print(f"  Y * mask sum = {float((Y * mask).sum())}")
    print(f"  Positives in masked data = {int((Y * mask).sum())}")
    
    # Check if Y is meaningful within the mask
    y_in_mask = Y[mask > 0.5]
    print(f"  Y values in mask: mean={float(y_in_mask.mean()):.4f}, "
          f"unique={torch.unique(y_in_mask).tolist()}")

    print("\n" + "=" * 60)
    print("DIAGNOSIS COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
