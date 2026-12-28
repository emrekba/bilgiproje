"""
Inference time per record (ms) of M1-M4. Run it alone on an idle computer, with the same thread settings as
the experiments. It trains the models of the chosen seeds again, so it also reports whether the confusion
matrices and AUC equal those in results/checkpoint_paper_<dataset>.json.

Usage:  python scripts/measure_inference_time.py            -> results/inference_time.json
        python scripts/measure_inference_time.py --seeds 42 --datasets veremi_ext --out other.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_experiments import get_split, load_bundle
from src.branch_roberta import RoBERTaBranchExtractor
from src.branch_tabllm import TabLLMBranchExtractor, adapt_embeddings_train_only
from src.branch_tcn import fit_and_extract_tcn_embeddings
from src.downstream_acids import run_fixed_acids_downstream
from src.evaluation import compute_all_metrics
from src.fusion import build_fused_variants
from src.preprocessing import build_causal_temporal_windows
from src.utils import get_device, load_config, set_global_seed

MODELS = ("M1", "M2", "M3", "M4")
CONDITIONS = (
    "RTX 3080, one job at a time, batched processing; text and window preparation not included. "
    "RoBERTa/TabLLM: 2048 test records, 5 repeats, median. Other stages: mean over the seeds."
)


def total_ms(x: dict) -> dict:
    rob, tab = statistics.median(x["roberta"]), statistics.median(x["tabllm"])
    out = {}
    for m in MODELS:
        out[m] = statistics.mean(
            (rob if m != "M3" else 0.0)
            + (v["tcn"] if m != "M2" else 0.0)
            + (tab + v["adapter"] if m != "M1" else 0.0)
            + v[m]["downstream_test_ms_per_sample"]
            for v in x["seeds"].values()
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="*", type=int, default=[42, 123])
    ap.add_argument("--datasets", nargs="*", default=["veremi_ext", "ton_iot"])
    ap.add_argument("--out", default=str(ROOT / "results" / "inference_time.json"))
    a = ap.parse_args()
    cfg, device = load_config(ROOT / "configs" / "default_config.json"), get_device()
    n = int(cfg["max_samples_per_dataset"])
    rc, tc = cfg["roberta_branch"], cfg["tabllm_branch"]
    roberta = RoBERTaBranchExtractor(rc["model_name"], int(rc["max_length"]), int(rc["batch_size"]), device)
    tabllm = TabLLMBranchExtractor(tc["model_name"], int(tc["max_length"]), int(tc["batch_size"]), device,
                                   tc["prompt_position"])
    raw: dict = {}
    for ds in a.datasets:
        b = load_bundle(ds, ROOT / "data" / "raw", n, int(cfg["seeds"][0]))
        proc = ROOT / "data" / "processed" / f"{ds}_{n}"
        test = get_split(b, proc, "paper", a.seeds[0], cfg)["test_idx"]
        pick = np.random.default_rng(0).choice(test, min(2048, len(test)), replace=False)
        rows, sents = [b.roberta_texts[i] for i in pick], [b.tabllm_texts[i] for i in pick]
        roberta.extract_all(rows[:256], benchmark_samples=64)  # warm-up
        tabllm.extract_all(sents[:256], ds, benchmark_samples=64)
        raw[ds] = {
            "roberta": [roberta.extract_all(rows, len(rows))[1]["inference_ms_per_sample"] for _ in range(5)],
            "tabllm": [tabllm.extract_all(sents, ds, len(sents))[1]["inference_ms_per_sample"] for _ in range(5)],
            "seeds": {},
        }
        rob, tab = np.load(proc / "roberta_emb.npy"), np.load(proc / "tabllm_emb.npy")
        saved = load_config(ROOT / "results" / f"checkpoint_paper_{ds}.json")["seed_runs"]
        for sd in a.seeds:
            sp = get_split(b, proc, "paper", sd, cfg)
            tr, va, te = sp["train_idx"], sp["val_idx"], sp["test_idx"]
            set_global_seed(sd)
            win = build_causal_temporal_windows(b.raw_numeric, b.sequence_ids, tr, int(cfg["tcn_branch"]["window_size"]))
            tcn, tcn_stats = fit_and_extract_tcn_embeddings(win, b.y, tr, va, cfg["tcn_branch"], device)
            set_global_seed(sd)
            ad, ad_ms = adapt_embeddings_train_only(tab, b.y, tr, va, device, out_dim=64, epochs=int(tc["adapter_epochs"]))
            variants, _ = build_fused_variants(b.sample_ids, rob, tcn, ad, b.y, tr, va, cfg["fusion"], device,
                                               include_attention_bonus=False)
            res = raw[ds]["seeds"][str(sd)] = {"tcn": tcn_stats["inference_ms_per_sample"], "adapter": ad_ms}
            for m in MODELS:
                out = run_fixed_acids_downstream(variants[m], b.y, tr, va, te, cfg["downstream_acids"], sd, device)
                met = compute_all_metrics(b.y[te], out["test_preds"], out["test_scores"], 0.0, b.attack_types[te])
                old = next(r for r in saved[m] if r["seed"] == sd)
                same = met["confusion_matrix"] == old["confusion_matrix"] and met["roc_auc"] == old["roc_auc"]
                res[m] = {**out["timing"], "same_as_results": same}
                print(f"{ds} seed {sd} {m}: downstream {out['timing']['downstream_test_ms_per_sample']:.3f} ms, "
                      f"same as results/: {same}", flush=True)
    report = {"conditions": CONDITIONS, "total_ms_per_record": {d: total_ms(x) for d, x in raw.items()}, "raw": raw}
    Path(a.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report["total_ms_per_record"], indent=1))


if __name__ == "__main__":
    main()
