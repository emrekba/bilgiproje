"""
Supplementary reproduction check: "M1-code" = M1 built the way the authors' PUBLIC code builds it.

The public repository (github.com/hellosam23/Project-A-CIDS, file "Preprocessing Pipeline") feeds
the temporal data through a TCN that is instantiated and applied WITHOUT any training (random
weights), then concatenates it with mean-pooled RoBERTa embeddings. Our main M1 trains the TCN on
train_idx with an auxiliary head. This script measures how much that design choice matters by
running M1 with an untrained (randomly initialised, seeded) TCN encoder under the PRIMARY (paper)
protocol, with the same splits and the same fixed UMAP -> VAE -> FEIF stage.

Output: results/m1_code_faithful_<dataset>.json
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_experiments import get_split, load_bundle
from src.branch_tcn import TCNEncoderModel
from src.downstream_acids import run_fixed_acids_downstream
from src.evaluation import aggregate_seed_results, compute_all_metrics, paired_seed_comparison
from src.fusion import normalize_branch_train_only
from src.preprocessing import build_causal_temporal_windows
from src.utils import get_device, load_config, save_json, set_global_seed


def main() -> None:
    cfg = load_config(ROOT / "configs" / "default_config.json")
    device = get_device()
    n = int(cfg["max_samples_per_dataset"])
    seeds = [int(s) for s in cfg["seeds"]]
    for ds in cfg["datasets"]:
        bundle = load_bundle(ds, ROOT / "data" / "raw", n, seeds[0])
        ds_proc = ROOT / "data" / "processed" / f"{ds}_{n}"
        rob = np.load(ds_proc / "roberta_emb.npy")
        runs = []
        for sd in seeds:
            set_global_seed(sd)
            sp = get_split(bundle, ds_proc, "paper", sd, cfg)
            tr, va, te = sp["train_idx"], sp["val_idx"], sp["test_idx"]
            win = build_causal_temporal_windows(bundle.raw_numeric, bundle.sequence_ids, tr,
                                                int(cfg["tcn_branch"]["window_size"]))
            tc = cfg["tcn_branch"]
            net = TCNEncoderModel(win.shape[1], int(tc["hidden_channels"]), int(tc["embedding_dim"]),
                                  int(tc["num_layers"]), int(tc["kernel_size"]), float(tc["dropout"])).to(device)
            net.eval()  # NO training, as in the public code
            emb = np.zeros((len(win), int(tc["embedding_dim"])), dtype=np.float32)
            with torch.no_grad():
                for s in range(0, len(win), 512):
                    emb[s:s + 512] = net.encode(torch.from_numpy(win[s:s + 512]).to(device)).cpu().numpy()
            X = np.concatenate([normalize_branch_train_only(rob, tr), normalize_branch_train_only(emb, tr)], axis=1)
            out = run_fixed_acids_downstream(X, bundle.y, tr, va, te, cfg["downstream_acids"], sd, device)
            m = compute_all_metrics(bundle.y[te], out["test_preds"], out["test_scores"], 0.0, bundle.attack_types[te])
            m["seed"] = sd
            runs.append(m)
            print(f"[{ds} | seed {sd} | M1-code] F1={m['f1']*100:.2f} MacroF1={m['macro_f1']*100:.2f} "
                  f"FPR={m['fpr']*100:.2f}", flush=True)
        payload = {"aggregated": aggregate_seed_results(runs), "seed_runs": runs}
        ck = ROOT / "results" / f"checkpoint_paper_{ds}.json"
        if ck.exists():
            main_runs = load_config(ck)["seed_runs"]["M1"]
            payload["paired_vs_trained_M1"] = {
                met: paired_seed_comparison(runs, main_runs, met) for met in ("macro_f1", "f1", "fpr")
            }
        save_json(payload, ROOT / "results" / f"m1_code_faithful_{ds}.json")


if __name__ == "__main__":
    main()
