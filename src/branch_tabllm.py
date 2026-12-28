"""
Branch 3: TabLLM Intermediate Representation Extractor (Hegselmann et al., 2023 adaptation).

Technical Note (addressing assignment specification):
Original TabLLM prompts an encoder-decoder T5/T0 LLM with `(serialize(F, x), p)` and maps
decoder output verbalizer probabilities ('Yes'/'No') to discrete class labels.
In our feature-fusion extension, we retain TabLLM's `Text Template` serialization + task prompt
(`(serialize(F, x), p)`), strictly excluding target labels, and extract dense intermediate
semantic embeddings by applying attention-mask-weighted mean pooling over the final hidden
layer of the pretrained T5/Flan-T5 encoder (`T5EncoderModel`), bypassing verbalizer decoding.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, T5EncoderModel


TASK_PROMPTS = {
    "ton_iot": "Task: Analyze this IoT network telemetry record for anomalous intrusion activity.",
    "veremi_ext": "Task: Analyze this vehicular V2X beacon telemetry record for misbehavior or spoofing.",
}


class TabLLMBranchExtractor:
    """Extracts intermediate encoder representations from Text-Template serialized tabular rows."""

    def __init__(
        self,
        model_name: str = "google/flan-t5-small",
        max_length: int = 512,
        batch_size: int = 64,
        device: torch.device | None = None,
        prompt_position: str = "suffix",
    ) -> None:
        self.model_name = model_name
        # "suffix" appends the task prompt after the serialized row, as in TabLLM; "prefix" puts it first.
        # Run scripts/check_tokenization.py to verify that no text exceeds max_length.
        assert prompt_position in {"suffix", "prefix"}
        self.prompt_position = prompt_position
        self.max_length = max_length
        self.batch_size = batch_size
        self.device = device or torch.device("cpu")
        local_candidate = Path(__file__).resolve().parents[1] / "models" / model_name.split("/")[-1]
        load_source = str(local_candidate) if (local_candidate / "model.safetensors").exists() else model_name
        self.tokenizer = AutoTokenizer.from_pretrained(load_source)
        self.encoder = T5EncoderModel.from_pretrained(load_source).to(self.device)
        self.encoder.eval()
        self.embedding_dim = int(self.encoder.config.d_model)

    def build_prompted_inputs(self, serialized_rows: List[str], dataset_name: str) -> List[str]:
        """Combine `serialize(F, x)` with task-specific context prompt `p` (without verbalizer answer)."""
        prompt = TASK_PROMPTS.get(dataset_name, "Task: Identify anomalous network behavior.")
        if self.prompt_position == "prefix":
            return [f"{prompt} {s}" for s in serialized_rows]
        return [f"{s} {prompt}" for s in serialized_rows]

    @torch.no_grad()
    def _encode_batch(self, prompted_texts: List[str]) -> np.ndarray:
        encoded = self.tokenizer(
            prompted_texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        outputs = self.encoder(
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
        )
        hidden = outputs.last_hidden_state  # (B, L, d_model)
        mask = encoded["attention_mask"].unsqueeze(-1).float()
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        return pooled.cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def extract_all(
        self,
        serialized_rows: List[str],
        dataset_name: str,
        benchmark_samples: int = 128,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Extract intermediate TabLLM encoder embeddings (N, d_model) and measure latency."""
        prompted = self.build_prompted_inputs(serialized_rows, dataset_name)
        unique_texts, inverse_idx = np.unique(np.array(prompted, dtype=object), return_inverse=True)
        unique_list = [str(t) for t in unique_texts]

        lengths = [len(ids) for ids in self.tokenizer(unique_list, truncation=False)["input_ids"]]
        n_cut = sum(n > self.max_length for n in lengths)
        if n_cut:
            print(f"    WARNING: {n_cut}/{len(lengths)} unique TabLLM texts exceed {self.max_length} tokens and are truncated")

        chunks: List[np.ndarray] = []
        t0 = time.perf_counter()
        total_batches = (len(unique_list) + self.batch_size - 1) // self.batch_size
        for b_idx, start in enumerate(range(0, len(unique_list), self.batch_size)):
            batch = unique_list[start : start + self.batch_size]
            chunks.append(self._encode_batch(batch))
            if (b_idx + 1) % 25 == 0 or (b_idx + 1) == total_batches:
                print(f"    [TabLLM] batch {b_idx + 1}/{total_batches} ({time.perf_counter() - t0:.1f}s)")
        wall_sec = time.perf_counter() - t0

        unique_embs = np.vstack(chunks)
        full_embs = unique_embs[inverse_idx].astype(np.float32)

        # Measure true uncached online inference latency (ms/sample)
        n_bench = min(benchmark_samples, len(prompted))
        bench_slice = prompted[:n_bench]
        t_bench0 = time.perf_counter()
        for start in range(0, n_bench, min(self.batch_size, 32)):
            _ = self._encode_batch(bench_slice[start : start + min(self.batch_size, 32)])
        ms_per_sample = ((time.perf_counter() - t_bench0) * 1000.0) / max(1, n_bench)

        stats = {
            "embedding_dim": float(self.embedding_dim),
            "unique_serialized_rows": float(len(unique_list)),
            "total_samples": float(len(prompted)),
            "max_tokens": float(max(lengths)),
            "truncated_unique_texts": float(n_cut),
            "extraction_wall_sec": float(wall_sec),
            "inference_ms_per_sample": float(ms_per_sample),
        }
        return full_embs, stats


class TabLLMIntermediateAdapter(nn.Module):
    """
    Lightweight parameter-efficient adapter over frozen Flan-T5 encoder states
    (mirroring TabLLM's T-Few adaptation on training examples), exposing the
    penultimate intermediate representation (64-d) while discarding the label head.
    """

    def __init__(self, in_dim: int = 512, hidden_dim: int = 128, out_dim: int = 64) -> None:
        super().__init__()
        self.adapter = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )
        self.aux_head = nn.Linear(out_dim, 1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.adapter(x)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        logits = self.aux_head(z).squeeze(-1)
        return z, logits


def adapt_embeddings_train_only(
    raw_tab_emb: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    device: torch.device,
    out_dim: int = 64,
    epochs: int = 50,
    batch_size: int = 128,
    lr: float = 0.001,
) -> Tuple[np.ndarray, float]:
    """
    Adapt frozen TabLLM encoder states strictly on train_idx (ZERO test_idx access; final-epoch weights
    if val_idx is empty, otherwise the epoch with the lowest validation loss) and extract penultimate intermediate embeddings (N, out_dim).
    """
    mean_tr = raw_tab_emb[train_idx].mean(axis=0, keepdims=True)
    std_tr = raw_tab_emb[train_idx].std(axis=0, keepdims=True) + 1e-6
    X_norm = ((raw_tab_emb - mean_tr) / std_tr).astype(np.float32)

    net = TabLLMIntermediateAdapter(in_dim=X_norm.shape[1], hidden_dim=128, out_dim=out_dim).to(device)
    y_tr = y[train_idx].astype(np.float32)
    pos_w = torch.tensor(
        [max(1.0, float(np.sum(y_tr == 0)) / max(1.0, float(np.sum(y_tr == 1))))],
        device=device,
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_norm[train_idx]), torch.from_numpy(y_tr)),
        batch_size=batch_size,
        shuffle=True,
    )
    X_val_t = torch.from_numpy(X_norm[val_idx]).to(device)
    y_val_t = torch.from_numpy(y[val_idx].astype(np.float32)).to(device)

    best_loss = float("inf")
    best_state = copy.deepcopy(net.state_dict())

    for _ in range(epochs):
        net.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            _, logits = net(xb)
            loss = criterion(logits, yb)
            loss.backward()
            opt.step()

        if len(val_idx) == 0:
            continue
        net.eval()
        with torch.no_grad():
            _, v_logits = net(X_val_t)
            v_loss = float(criterion(v_logits, y_val_t).item())
            if v_loss < best_loss:
                best_loss = v_loss
                best_state = copy.deepcopy(net.state_dict())

    if len(val_idx) > 0:
        net.load_state_dict(best_state)
    net.eval()

    adapted = np.zeros((len(X_norm), out_dim), dtype=np.float32)
    t0 = time.perf_counter()
    with torch.no_grad():
        for s in range(0, len(X_norm), batch_size):
            xb = torch.from_numpy(X_norm[s : s + batch_size]).to(device)
            adapted[s : s + batch_size] = net.encode(xb).cpu().numpy()
    adapter_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(X_norm))
    return adapted, float(adapter_ms)


# Backward-compatible name; the adapter is generic and is also applied to RoBERTa in the
# adapter-fairness ablation (A1/A4).
adapt_tabllm_embeddings_train_only = adapt_embeddings_train_only
