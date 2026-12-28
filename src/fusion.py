"""Sample-level alignment, dimension-balanced normalization, and M1-M4 (+ Attention) fusion."""

from __future__ import annotations

import copy
import time
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


def verify_sample_alignment(
    sample_ids: np.ndarray,
    *branch_arrays: np.ndarray,
) -> None:
    """Guarantee strict row-by-row sample alignment across all feature extraction branches."""
    n = len(sample_ids)
    assert np.array_equal(sample_ids, np.arange(n, dtype=sample_ids.dtype)), (
        "Sample IDs are not monotonically aligned!"
    )
    for idx, arr in enumerate(branch_arrays):
        assert arr.ndim == 2 and arr.shape[0] == n, (
            f"Branch {idx} shape {arr.shape} misaligned with N={n} samples!"
        )
        assert np.all(np.isfinite(arr)), f"Branch {idx} contains NaN/Inf values!"


def normalize_branch_train_only(
    emb: np.ndarray,
    train_idx: np.ndarray,
    dimension_balance: bool = True,
) -> np.ndarray:
    """
    Standardize branch embeddings using ONLY train_idx statistics, then apply 1/sqrt(D)
    dimension-balanced scaling so high-dim LLM vectors (768-d) do not drown out TCN (32-d).
    """
    scaler = StandardScaler()
    scaler.fit(emb[train_idx])
    out = scaler.transform(emb).astype(np.float32)
    if dimension_balance:
        out = (out / np.float32(np.sqrt(float(out.shape[1])))).astype(np.float32)
    return out


class GatedAttentionFusionNet(nn.Module):
    """
    Optional Attention-Based Tri-Modal Fusion (Assignment Section 4/5 bonus):
    Projects RoBERTa, TCN, and TabLLM into a shared d_proj token space, applies Multi-Head
    Self-Attention across modalities, and learns sample-adaptive modality gates (alpha_1..3).
    """

    def __init__(
        self,
        d_rob: int,
        d_tcn: int,
        d_tab: int,
        proj_dim: int = 64,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.proj_rob = nn.Sequential(nn.Linear(d_rob, proj_dim), nn.LayerNorm(proj_dim), nn.GELU())
        self.proj_tcn = nn.Sequential(nn.Linear(d_tcn, proj_dim), nn.LayerNorm(proj_dim), nn.GELU())
        self.proj_tab = nn.Sequential(nn.Linear(d_tab, proj_dim), nn.LayerNorm(proj_dim), nn.GELU())

        self.attn = nn.MultiheadAttention(
            embed_dim=proj_dim, num_heads=num_heads, dropout=0.1, batch_first=True
        )
        self.norm = nn.LayerNorm(proj_dim)
        self.gate = nn.Sequential(
            nn.Linear(proj_dim * 3, 3),
            nn.Softmax(dim=-1),
        )
        # Auxiliary training head (used strictly on train_idx, discarded after encoding)
        self.aux_head = nn.Linear(proj_dim * 3, 1)

    def encode(
        self, r: torch.Tensor, t: torch.Tensor, l: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        tokens = torch.stack(
            [self.proj_rob(r), self.proj_tcn(t), self.proj_tab(l)], dim=1
        )  # (B, 3, P)
        attn_out, _ = self.attn(tokens, tokens, tokens)
        contextual = self.norm(tokens + attn_out)  # (B, 3, P)
        flat = contextual.reshape(contextual.size(0), -1)  # (B, 3*P)
        gates = self.gate(flat)  # (B, 3) modality importance weights
        weighted = (contextual * gates.unsqueeze(-1)).reshape(contextual.size(0), -1)
        return weighted, gates

    def forward(
        self, r: torch.Tensor, t: torch.Tensor, l: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        fused, gates = self.encode(r, t, l)
        logits = self.aux_head(fused).squeeze(-1)
        return fused, logits, gates


def build_fused_variants(
    sample_ids: np.ndarray,
    roberta_emb: np.ndarray,
    tcn_emb: np.ndarray,
    tabllm_emb: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    fusion_cfg: Dict[str, object],
    device: torch.device,
    include_attention_bonus: bool = True,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, float]]]:
    """
    Construct aligned, train-only normalized feature matrices for mandatory experiments
    M1, M2, M3, M4 and optional bonus M4_Attn.
    """
    verify_sample_alignment(sample_ids, roberta_emb, tcn_emb, tabllm_emb)

    r_norm = normalize_branch_train_only(roberta_emb, train_idx, dimension_balance=True)
    t_norm = normalize_branch_train_only(tcn_emb, train_idx, dimension_balance=True)
    l_norm = normalize_branch_train_only(tabllm_emb, train_idx, dimension_balance=True)

    variants: Dict[str, np.ndarray] = {
        "M1": np.concatenate([r_norm, t_norm], axis=1),            # RoBERTa + TCN (Baseline)
        "M2": np.concatenate([r_norm, l_norm], axis=1),            # RoBERTa + TabLLM
        "M3": np.concatenate([t_norm, l_norm], axis=1),            # TCN + TabLLM
        "M4": np.concatenate([r_norm, t_norm, l_norm], axis=1),    # RoBERTa + TCN + TabLLM
    }

    meta: Dict[str, Dict[str, float]] = {
        k: {"fused_dim": float(v.shape[1]), "fusion_overhead_ms_per_sample": 0.0}
        for k, v in variants.items()
    }

    if include_attention_bonus:
        attn_cfg = dict(fusion_cfg.get("attention_fusion", {}))
        proj_dim = int(attn_cfg.get("proj_dim", 64))
        num_heads = int(attn_cfg.get("num_heads", 4))
        epochs = int(attn_cfg.get("epochs", 50))
        batch_size = int(attn_cfg.get("batch_size", 128))
        lr = float(attn_cfg.get("learning_rate", 0.001))

        net = GatedAttentionFusionNet(
            d_rob=r_norm.shape[1],
            d_tcn=t_norm.shape[1],
            d_tab=l_norm.shape[1],
            proj_dim=proj_dim,
            num_heads=num_heads,
        ).to(device)

        y_tr = y[train_idx].astype(np.float32)
        pos_w = torch.tensor(
            [max(1.0, float(np.sum(y_tr == 0)) / max(1.0, float(np.sum(y_tr == 1))))],
            device=device,
        )
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)

        ds = TensorDataset(
            torch.from_numpy(r_norm[train_idx]),
            torch.from_numpy(t_norm[train_idx]),
            torch.from_numpy(l_norm[train_idx]),
            torch.from_numpy(y_tr),
        )
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

        r_val = torch.from_numpy(r_norm[val_idx]).to(device)
        t_val = torch.from_numpy(t_norm[val_idx]).to(device)
        l_val = torch.from_numpy(l_norm[val_idx]).to(device)
        y_val = torch.from_numpy(y[val_idx].astype(np.float32)).to(device)

        best_loss = float("inf")
        best_state = copy.deepcopy(net.state_dict())

        for _ in range(epochs):
            net.train()
            for rb, tb, lb, yb in loader:
                rb, tb, lb, yb = rb.to(device), tb.to(device), lb.to(device), yb.to(device)
                opt.zero_grad()
                _, logits, _ = net(rb, tb, lb)
                loss = criterion(logits, yb)
                loss.backward()
                opt.step()

            if len(val_idx) == 0:
                continue
            net.eval()
            with torch.no_grad():
                _, v_logits, _ = net(r_val, t_val, l_val)
                v_loss = float(criterion(v_logits, y_val).item())
                if v_loss < best_loss:
                    best_loss = v_loss
                    best_state = copy.deepcopy(net.state_dict())

        if len(val_idx) > 0:
            net.load_state_dict(best_state)
        net.eval()

        fused_all = np.zeros((len(sample_ids), proj_dim * 3), dtype=np.float32)
        gates_all = np.zeros((len(sample_ids), 3), dtype=np.float32)
        t0 = time.perf_counter()
        with torch.no_grad():
            for s in range(0, len(sample_ids), batch_size):
                rb = torch.from_numpy(r_norm[s : s + batch_size]).to(device)
                tb = torch.from_numpy(t_norm[s : s + batch_size]).to(device)
                lb = torch.from_numpy(l_norm[s : s + batch_size]).to(device)
                f_b, g_b = net.encode(rb, tb, lb)
                fused_all[s : s + batch_size] = f_b.cpu().numpy()
                gates_all[s : s + batch_size] = g_b.cpu().numpy()
        overhead_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(sample_ids))

        variants["M4_Attn"] = fused_all
        mean_gates = gates_all.mean(axis=0)
        meta["M4_Attn"] = {
            "fused_dim": float(fused_all.shape[1]),
            "fusion_overhead_ms_per_sample": float(overhead_ms),
            "mean_gate_roberta": float(mean_gates[0]),
            "mean_gate_tcn": float(mean_gates[1]),
            "mean_gate_tabllm": float(mean_gates[2]),
        }

    return variants, meta


def build_adapter_ablation_variants(
    sample_ids: np.ndarray,
    roberta_raw: np.ndarray,
    roberta_adapted: np.ndarray,
    tcn_emb: np.ndarray,
    tabllm_raw: np.ndarray,
    tabllm_adapted: np.ndarray,
    train_idx: np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    Adapter-fairness ablation. In M2-M4 the TabLLM branch passes through a label-supervised,
    train-only bottleneck adapter, whereas RoBERTa enters M1 as raw frozen embeddings. To separate
    "TabLLM information" from "supervised adapter", we add:
      A1  RoBERTa(adapter) + TCN                       -> M1 with the same adapter on RoBERTa
      A4  RoBERTa(adapter) + TCN + TabLLM(adapter)     -> M4 with adapters on both LLM branches
      R2  RoBERTa + TabLLM(raw, no adapter)            -> M2 without TabLLM adapter
      R3  TCN + TabLLM(raw, no adapter)                -> M3 without TabLLM adapter
      R4  RoBERTa + TCN + TabLLM(raw, no adapter)      -> M4 without TabLLM adapter
    Fair TabLLM gain = A4 - A1 (both sides adapted) and R4 - M1 (neither side adapted).
    """
    verify_sample_alignment(sample_ids, roberta_raw, roberta_adapted, tcn_emb, tabllm_raw, tabllm_adapted)
    r = normalize_branch_train_only(roberta_raw, train_idx)
    ra = normalize_branch_train_only(roberta_adapted, train_idx)
    t = normalize_branch_train_only(tcn_emb, train_idx)
    lr_ = normalize_branch_train_only(tabllm_raw, train_idx)
    la = normalize_branch_train_only(tabllm_adapted, train_idx)
    return {
        "A1": np.concatenate([ra, t], axis=1),
        "A4": np.concatenate([ra, t, la], axis=1),
        "R2": np.concatenate([r, lr_], axis=1),
        "R3": np.concatenate([t, lr_], axis=1),
        "R4": np.concatenate([r, t, lr_], axis=1),
    }
