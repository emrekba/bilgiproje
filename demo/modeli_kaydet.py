"""
Train M1-M4 on both datasets for one seed with the project's own functions and save every fitted part to
demo/modeller/<dataset>_<model>.pth, so that demo.py can run on a computer without a GPU and without training.

Run once on the training computer:  python demo/modeli_kaydet.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import umap
from sklearn.preprocessing import StandardScaler

import src.branch_tabllm as tabllm
import src.branch_tcn as tcn
import src.downstream_acids as acids
from scripts.run_experiments import get_split, load_bundle
from src.fusion import build_fused_variants
from src.preprocessing import build_causal_temporal_windows
from src.utils import get_device, load_config, set_global_seed

SEED = 42  # first seed of the experiments
OUT = ROOT / "demo" / "modeller"
LAST: dict = {}


def remember(cls, method: str, key: str) -> None:
    """Keep the last fitted object of a class; the project functions return only its outputs."""
    original = getattr(cls, method)

    def wrapped(self, *args, **kwargs):
        LAST[key] = self
        return original(self, *args, **kwargs)

    setattr(cls, method, wrapped)


def scaler_values(emb: np.ndarray, train_idx: np.ndarray) -> dict:
    s = StandardScaler().fit(emb[train_idx])
    return {"mean": s.mean_, "scale": s.scale_}


def cpu_state(net: torch.nn.Module) -> dict:
    return {k: v.detach().cpu() for k, v in net.state_dict().items()}


def save_dataset(ds: str, cfg: dict, device: torch.device) -> None:
    n = int(cfg["max_samples_per_dataset"])
    proc = ROOT / "data" / "processed" / f"{ds}_{n}"
    bundle = load_bundle(ds, ROOT / "data" / "raw", n, int(cfg["seeds"][0]))
    sp = get_split(bundle, proc, "paper", SEED, cfg)
    tr, va, te = sp["train_idx"], sp["val_idx"], sp["test_idx"]
    rob, tab = np.load(proc / "roberta_emb.npy"), np.load(proc / "tabllm_emb.npy")
    saved_runs = load_config(ROOT / "results" / f"checkpoint_paper_{ds}.json")["seed_runs"]


    set_global_seed(SEED)
    windows = build_causal_temporal_windows(
        bundle.raw_numeric, bundle.sequence_ids, tr, int(cfg["tcn_branch"]["window_size"])
    )
    tcn_emb, _ = tcn.fit_and_extract_tcn_embeddings(windows, bundle.y, tr, va, cfg["tcn_branch"], device)
    set_global_seed(SEED)
    adapted, _ = tabllm.adapt_embeddings_train_only(
        tab, bundle.y, tr, va, device, out_dim=64, epochs=int(cfg["tabllm_branch"]["adapter_epochs"])
    )
    variants, _ = build_fused_variants(
        bundle.sample_ids, rob, tcn_emb, adapted, bundle.y, tr, va, cfg["fusion"], device,
        include_attention_bonus=False,
    )
    shared = {
        "dataset": ds, "seed": SEED, "config": cfg, "n_features": int(windows.shape[1]),
        "tcn": cpu_state(LAST["tcn"]), "adapter": cpu_state(LAST["adapter"]),
        "tabllm_mean": tab[tr].mean(axis=0, keepdims=True), "tabllm_std": tab[tr].std(axis=0, keepdims=True) + 1e-6,
        "scale_roberta": scaler_values(rob, tr), "scale_tcn": scaler_values(tcn_emb, tr),
        "scale_tabllm": scaler_values(adapted, tr),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ("M1", "M2", "M3", "M4"):
        out = acids.run_fixed_acids_downstream(variants[name], bundle.y, tr, va, te, cfg["downstream_acids"], SEED, device)
        pred, y = out["test_preds"], bundle.y[te]
        cm = {"tn": int(((pred == 0) & (y == 0)).sum()), "fp": int(((pred == 1) & (y == 0)).sum()),
              "fn": int(((pred == 0) & (y == 1)).sum()), "tp": int(((pred == 1) & (y == 1)).sum())}
        ref = next(r for r in saved_runs[name] if r["seed"] == SEED)["confusion_matrix"]
        same = all(cm[k] == int(ref[k]) for k in cm)
        path = OUT / f"{ds}_{name}.pth"
        torch.save({
            **shared, "model": name, "umap": LAST["umap"], "vae": cpu_state(LAST["vae"]),
            "vae_scaler": {"mean": LAST["vae_scaler"].mean_, "scale": LAST["vae_scaler"].scale_},
            "topk": np.asarray(out["topk_latent_indices"]), "feif": LAST["feif"],
            "threshold": float(out["val_threshold"]), "test_scores": out["test_scores"],
            "test_confusion": cm,
        }, path)
        print(f"{path.name}: {path.stat().st_size / 1e6:.0f} MB | {cm} | results/ ile ayni: {same}", flush=True)


def main() -> None:
    remember(tcn.TCNEncoderModel, "encode", "tcn")
    remember(tabllm.TabLLMIntermediateAdapter, "encode", "adapter")
    remember(acids.ACIDSVariationalAutoencoder, "encode", "vae")
    remember(acids.FineGrainedExtendedIsolationForest, "fit", "feif")
    remember(umap.UMAP, "fit", "umap")
    remember(StandardScaler, "fit", "vae_scaler")
    cfg, device = load_config(ROOT / "configs" / "default_config.json"), get_device()
    for ds in cfg["datasets"]:
        save_dataset(ds, cfg, device)


if __name__ == "__main__":
    main()
