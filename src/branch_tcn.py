"""Branch 2: Causal Temporal Convolutional Network (TCN) for sequential vehicular/network flows."""

from __future__ import annotations

import copy
import time
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class CausalConv1dBlock(nn.Module):
    """Dilated causal 1D convolution block with residual connection (no future leakage)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.causal_pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size=kernel_size, dilation=dilation, padding=0
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size=kernel_size, dilation=dilation, padding=0
        )
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.downsample = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def _pad_left(self, x: torch.Tensor) -> torch.Tensor:
        if self.causal_pad == 0:
            return x
        return nn.functional.pad(x, (self.causal_pad, 0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.downsample(x)
        out = self._pad_left(x)
        out = self.drop(self.act(self.bn1(self.conv1(out))))
        out = self._pad_left(out)
        out = self.drop(self.act(self.bn2(self.conv2(out))))
        return self.act(out + residual)


class TCNEncoderModel(nn.Module):
    """3-layer causal TCN encoder producing 32-d temporal embeddings + train-only auxiliary head."""

    def __init__(
        self,
        in_features: int,
        hidden_channels: int = 64,
        embedding_dim: int = 32,
        num_layers: int = 3,
        kernel_size: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        blocks = []
        for i in range(num_layers):
            c_in = in_features if i == 0 else hidden_channels
            blocks.append(
                CausalConv1dBlock(
                    c_in,
                    hidden_channels,
                    kernel_size=kernel_size,
                    dilation=2**i,
                    dropout=dropout,
                )
            )
        self.network = nn.Sequential(*blocks)
        self.proj = nn.Sequential(
            nn.Linear(hidden_channels, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
        )
        # Auxiliary head used ONLY during train_idx representation learning; discarded at inference
        self.aux_head = nn.Linear(embedding_dim, 1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        feat_seq = self.network(x)  # (B, C_hid, W)
        last_step = feat_seq[:, :, -1]  # Causal readout at current timestamp t
        return self.proj(last_step)  # (B, D_emb)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        emb = self.encode(x)
        logits = self.aux_head(emb).squeeze(-1)
        return emb, logits


def fit_and_extract_tcn_embeddings(
    windows: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    cfg: Dict[str, object],
    device: torch.device,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Train the TCN on the windows and labels of train_idx only. Under the record-level split a training
    window can still contain feature values (never labels) of earlier test records of the same sequence;
    the session-disjoint split avoids this. Without a validation subset (empty val_idx)
    the final-epoch weights are used; otherwise the epoch with the lowest validation loss is kept.
    and extract aligned (N, 32) temporal embeddings for all samples.
    """
    in_features = int(windows.shape[1])
    hidden_channels = int(cfg.get("hidden_channels", 64))
    embedding_dim = int(cfg.get("embedding_dim", 32))
    num_layers = int(cfg.get("num_layers", 3))
    kernel_size = int(cfg.get("kernel_size", 3))
    dropout = float(cfg.get("dropout", 0.1))
    epochs = int(cfg.get("epochs", 50))
    batch_size = int(cfg.get("batch_size", 128))
    lr = float(cfg.get("learning_rate", 0.001))

    model = TCNEncoderModel(
        in_features=in_features,
        hidden_channels=hidden_channels,
        embedding_dim=embedding_dim,
        num_layers=num_layers,
        kernel_size=kernel_size,
        dropout=dropout,
    ).to(device)

    y_train = y[train_idx].astype(np.float32)
    n_pos = float(np.sum(y_train == 1))
    n_neg = float(np.sum(y_train == 0))
    pos_weight = torch.tensor([max(1.0, n_neg / max(1.0, n_pos))], device=device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    train_ds = TensorDataset(
        torch.from_numpy(windows[train_idx]),
        torch.from_numpy(y_train),
    )
    # BatchNorm cannot be trained on a last batch with a single record
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, drop_last=len(train_ds) % batch_size == 1
    )
    use_val = len(val_idx) > 0

    X_val_t = torch.from_numpy(windows[val_idx]).to(device)
    y_val_t = torch.from_numpy(y[val_idx].astype(np.float32)).to(device)

    best_val_loss = float("inf") if use_val else float("nan")
    best_state = copy.deepcopy(model.state_dict())

    t_train0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            _, logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

        if not use_val:
            continue
        model.eval()
        with torch.no_grad():
            _, val_logits = model(X_val_t)
            val_loss = float(criterion(val_logits, y_val_t).item())
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = copy.deepcopy(model.state_dict())
    train_sec = time.perf_counter() - t_train0

    if use_val:
        model.load_state_dict(best_state)
    model.eval()

    all_embs = np.zeros((len(windows), embedding_dim), dtype=np.float32)
    t_inf0 = time.perf_counter()
    with torch.no_grad():
        for start in range(0, len(windows), batch_size):
            xb = torch.from_numpy(windows[start : start + batch_size]).to(device)
            all_embs[start : start + batch_size] = model.encode(xb).cpu().numpy()
    inf_ms_per_sample = ((time.perf_counter() - t_inf0) * 1000.0) / max(1, len(windows))

    stats = {
        "embedding_dim": float(embedding_dim),
        "train_sec": float(train_sec),
        "best_val_bce": float(best_val_loss),
        "inference_ms_per_sample": float(inf_ms_per_sample),
    }
    return all_embs, stats
