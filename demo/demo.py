"""
Savunma gosterimi: egitilmis modeli .pth dosyasindan yukler ve test kayitlarini bastan sona isler.
Egitim YAPMAZ; GPU ve internet gerekmez.

  python demo/demo.py                       VeReMi, M4, 10 test kaydi
  python demo/demo.py --veri ton_iot        ToN-IoT
  python demo/demo.py --model M1 --adet 6   M1, 6 kayit (M1, M2, M3, M4)
  python demo/demo.py --tohum 7             baska kayitlar
  python demo/demo.py --tam                 13.158 test kaydinin tamami (dil modeli ciktilari hazir dosyadan)
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # yalnizca islemci
os.environ["HF_HUB_OFFLINE"] = "1"
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import warnings

warnings.filterwarnings("ignore")

import numpy as np
import torch
from transformers.utils import logging as hf_logging

from scripts.run_experiments import get_split, load_bundle
from src.branch_roberta import RoBERTaBranchExtractor
from src.branch_tabllm import TabLLMBranchExtractor, TabLLMIntermediateAdapter
from src.branch_tcn import TCNEncoderModel
from src.downstream_acids import ACIDSVariationalAutoencoder
from src.preprocessing import build_causal_temporal_windows

MODELS = ROOT / "demo" / "modeller"
CPU = torch.device("cpu")


def branch_scale(emb: np.ndarray, s: dict) -> np.ndarray:
    """Egitim verisinin ortalama/sapmasi ile olcekle, sonra 1/kok(boyut) ile carp."""
    return (((emb - s["mean"]) / s["scale"]) / np.sqrt(emb.shape[1])).astype(np.float32)


def tcn_features(m: dict, windows: np.ndarray) -> np.ndarray:
    c = m["config"]["tcn_branch"]
    net = TCNEncoderModel(m["n_features"], int(c["hidden_channels"]), int(c["embedding_dim"]),
                          int(c["num_layers"]), int(c["kernel_size"]), float(c["dropout"]))
    net.load_state_dict(m["tcn"])
    net.eval()
    with torch.no_grad():
        return net.encode(torch.from_numpy(windows)).numpy()


def adapter_features(m: dict, tab: np.ndarray) -> np.ndarray:
    net = TabLLMIntermediateAdapter(in_dim=tab.shape[1], hidden_dim=128, out_dim=64)
    net.load_state_dict(m["adapter"])
    net.eval()
    with torch.no_grad():
        return net.encode(torch.from_numpy(((tab - m["tabllm_mean"]) / m["tabllm_std"]).astype(np.float32))).numpy()


def detect(m: dict, fused: np.ndarray) -> np.ndarray:
    """UMAP -> VAE -> FEIF; anomali puanlarini dondurur."""
    z = m["umap"].transform(fused)
    z = ((z - m["vae_scaler"]["mean"]) / m["vae_scaler"]["scale"]).astype(np.float32)
    v = m["config"]["downstream_acids"]["vae"]
    net = ACIDSVariationalAutoencoder(z.shape[1], int(v["hidden_dim"]), int(v["latent_dim"]))
    net.load_state_dict(m["vae"])
    net.eval()
    with torch.no_grad():
        mu, _ = net.encode(torch.from_numpy(z))
    return m["feif"].anomaly_score(mu.numpy()[:, m["topk"]])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["M1", "M2", "M3", "M4"], default="M4")
    ap.add_argument("--veri", choices=["veremi", "ton_iot"], default="veremi")
    ap.add_argument("--adet", type=int, default=10)
    ap.add_argument("--tohum", type=int, default=1)
    ap.add_argument("--tam", action="store_true")
    a = ap.parse_args()
    ds = "veremi_ext" if a.veri == "veremi" else "ton_iot"
    use_rob, use_tcn, use_tab = a.model != "M3", a.model != "M2", a.model != "M1"
    hf_logging.set_verbosity_error()
    hf_logging.disable_progress_bar()

    print(f"[1] Egitilmis model yukleniyor: {ds}_{a.model}.pth (egitim yok, yalnizca islemci)", flush=True)
    m = torch.load(MODELS / f"{ds}_{a.model}.pth", map_location="cpu", weights_only=False)
    cfg = m["config"]
    n = int(cfg["max_samples_per_dataset"])
    print(f"[2] Ham {ds} kayitlari okunuyor", flush=True)
    b = load_bundle(ds, ROOT / "data" / "raw", n, int(cfg["seeds"][0]))
    proc = ROOT / "data" / "processed" / f"{ds}_{n}"
    sp = get_split(b, proc, "paper", m["seed"], cfg)
    te = sp["test_idx"]
    windows = build_causal_temporal_windows(b.raw_numeric, b.sequence_ids, sp["train_idx"],
                                            int(cfg["tcn_branch"]["window_size"]))
    if a.tam:
        pick = te
        print(f"[3] {len(te)} test kaydi; RoBERTa/TabLLM ciktilari hazir dosyadan", flush=True)
        rob = np.load(proc / "roberta_emb.npy", mmap_mode="r")[pick] if use_rob else None
        tab = np.load(proc / "tabllm_emb.npy", mmap_mode="r")[pick] if use_tab else None
    else:
        rng = np.random.default_rng(a.tohum)
        half = a.adet // 2
        pick = rng.permutation(np.concatenate([
            rng.choice(te[b.y[te] == 1], half, replace=False),
            rng.choice(te[b.y[te] == 0], a.adet - half, replace=False),
        ]))
        print(f"[3] {a.adet} test kaydi secildi (yarisi saldiri); dil modelleri calisiyor", flush=True)
        rob = tab = None
        if use_rob:
            print("\n    Ilk kayit, RoBERTa'nin okudugu metin:\n      " + b.roberta_texts[pick[0]])
            rob = RoBERTaBranchExtractor(str(MODELS / "roberta-base"), int(cfg["roberta_branch"]["max_length"]),
                                         device=CPU)._encode_batch([b.roberta_texts[i] for i in pick])
        if use_tab:
            print("\n    Ilk kayit, TabLLM'in okudugu cumleler:\n      " + b.tabllm_texts[pick[0]])
            t5 = TabLLMBranchExtractor(str(MODELS / "flan-t5-small"), int(cfg["tabllm_branch"]["max_length"]),
                                       device=CPU, prompt_position=cfg["tabllm_branch"]["prompt_position"])
            tab = t5._encode_batch(t5.build_prompted_inputs([b.tabllm_texts[i] for i in pick], ds))

    parts = []
    if use_rob:
        parts.append(branch_scale(rob, m["scale_roberta"]))
    if use_tcn:
        parts.append(branch_scale(tcn_features(m, windows[pick]), m["scale_tcn"]))
    if use_tab:
        parts.append(branch_scale(adapter_features(m, tab), m["scale_tabllm"]))
    fused = np.concatenate(parts, axis=1)
    print(f"\n[4] Birlesik vektor: {' + '.join(str(p.shape[1]) for p in parts)} = {fused.shape[1]} sayi"
          "  ->  UMAP -> VAE -> FEIF", flush=True)
    t0 = time.perf_counter()
    scores = detect(m, fused)
    sec = time.perf_counter() - t0
    y, pred = b.y[pick], (scores >= m["threshold"]).astype(int)

    if not a.tam:
        print(f"\n[5] Karar esigi: {m['threshold']:.4f}  (puan esige ulasirsa SALDIRI)\n")
        print(f"    {'kayit':>7}  {'gercek':<20} {'puan':>7}  {'karar':<8} sonuc")
        for i, s, p, t in zip(pick, scores, pred, y):
            truth = str(b.attack_types[i]) if t else "normal"
            print(f"    {i:>7}  {truth:<20} {s:7.4f}  {'SALDIRI' if p else 'NORMAL':<8} {'dogru' if p == t else 'YANLIS'}")
        print(f"\n    {int((pred == y).sum())}/{len(y)} dogru")
    else:
        tp, fp = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum())
        fn, tn = int(((pred == 0) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
        f1, f0 = 2 * tp / max(2 * tp + fp + fn, 1), 2 * tn / max(2 * tn + fp + fn, 1)
        print(f"\n[5] Yakalanan saldiri {tp}, kacan {fn}, yanlis alarm {fp}, dogru normal {tn}  ({sec:.0f} sn)")
        print(f"    F1 %{100 * f1:.1f} | Macro-F1 %{50 * (f1 + f0):.1f} | FPR %{100 * fp / max(fp + tn, 1):.1f}")
        print(f"    Egitim bilgisayarinda kaydedilen: {m['test_confusion']}")


if __name__ == "__main__":
    main()
