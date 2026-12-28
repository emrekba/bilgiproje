"""Branch 1: Pretrained RoBERTa contextual embedding extractor for textual logs."""

from __future__ import annotations

import time
from typing import Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


class RoBERTaBranchExtractor:
    """Extracts mean-pooled last-hidden-state embeddings (768-d) from RoBERTa."""

    def __init__(
        self,
        model_name: str = "roberta-base",
        max_length: int = 512,
        batch_size: int = 64,
        device: torch.device | None = None,
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.device = device or torch.device("cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        self.embedding_dim = int(self.model.config.hidden_size)

    @torch.no_grad()
    def _encode_batch(self, texts: List[str]) -> np.ndarray:
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        outputs = self.model(**encoded)
        hidden = outputs.last_hidden_state  # (B, L, D)
        mask = encoded["attention_mask"].unsqueeze(-1).float()  # (B, L, 1)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        return pooled.cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def extract_all(self, texts: List[str], benchmark_samples: int = 128) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        Extract deterministic embeddings for all N samples (deduplicating identical log strings
        for speed) and benchmark true uncached per-sample inference latency (ms/sample).
        """
        unique_texts, inverse_idx = np.unique(np.array(texts, dtype=object), return_inverse=True)
        unique_list = [str(t) for t in unique_texts]

        lengths = [len(ids) for ids in self.tokenizer(unique_list, truncation=False)["input_ids"]]
        n_cut = sum(n > self.max_length for n in lengths)
        if n_cut:
            print(f"    WARNING: {n_cut}/{len(lengths)} unique RoBERTa texts exceed {self.max_length} tokens and are truncated")

        chunks: List[np.ndarray] = []
        t0 = time.perf_counter()
        for start in range(0, len(unique_list), self.batch_size):
            batch = unique_list[start : start + self.batch_size]
            chunks.append(self._encode_batch(batch))
        wall_sec = time.perf_counter() - t0

        unique_embs = np.vstack(chunks)
        full_embs = unique_embs[inverse_idx].astype(np.float32)

        # Measure true uncached online inference latency on a representative sample slice
        n_bench = min(benchmark_samples, len(texts))
        bench_slice = texts[:n_bench]
        t_bench0 = time.perf_counter()
        for start in range(0, n_bench, min(self.batch_size, 32)):
            _ = self._encode_batch(bench_slice[start : start + min(self.batch_size, 32)])
        ms_per_sample = ((time.perf_counter() - t_bench0) * 1000.0) / max(1, n_bench)

        stats = {
            "embedding_dim": float(self.embedding_dim),
            "unique_texts": float(len(unique_list)),
            "total_samples": float(len(texts)),
            "max_tokens": float(max(lengths)),
            "truncated_unique_texts": float(n_cut),
            "extraction_wall_sec": float(wall_sec),
            "inference_ms_per_sample": float(ms_per_sample),
        }
        return full_embs, stats
