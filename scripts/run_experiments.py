"""
Step 3: Master Experiment Runner for M1, M2, M3, M4 (+ optional M4_Attn) and ablations.

Protocols (configs/default_config.json -> "protocols"):
  * "paper"   (PRIMARY)       reference-paper record-level, class-stratified 80/20 hold-out
  * "session" (SUPPLEMENTARY) our stricter session-disjoint 80/20 split (not the paper's protocol)

Within one protocol, every experiment (M1..M4, M4_Attn and ablations) uses the identical
train/val/test indices of each seed. UMAP, VAE and FEIF settings are fixed across experiments.

Usage:
  python scripts/run_experiments.py                       # all datasets, both protocols
  python scripts/run_experiments.py --protocols paper     # only the paper protocol
  python scripts/run_experiments.py --datasets veremi_ext --num_seeds 1   # quick smoke test
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.branch_tabllm import adapt_embeddings_train_only
from src.branch_tcn import fit_and_extract_tcn_embeddings
from src.data_fetcher import fetch_ton_iot, fetch_veremi_extension
from src.downstream_acids import run_fixed_acids_downstream
from src.evaluation import (
    aggregate_seed_results,
    build_three_level_comparison_dataframe,
    compute_all_metrics,
    paired_seed_comparison,
    save_confusion_matrix_grid,
)
from src.fusion import build_adapter_ablation_variants, build_fused_variants
from src.preprocessing import (
    build_causal_temporal_windows,
    create_split,
    prepare_ton_iot_bundle,
    prepare_veremi_bundle,
)
from src.utils import collect_environment_info, get_device, load_config, save_json, set_global_seed


def load_bundle(ds_name: str, raw_dir: Path, max_samples: int, seed: int):
    if ds_name == "ton_iot":
        return prepare_ton_iot_bundle(fetch_ton_iot(raw_dir, max_samples=max_samples, seed=seed))
    if ds_name == "veremi_ext":
        return prepare_veremi_bundle(fetch_veremi_extension(raw_dir, max_samples=max_samples, seed=seed))
    raise ValueError(f"Unknown dataset: {ds_name}")


RUN_CONFIG_KEYS = ("split_protocol", "roberta_branch", "tcn_branch", "tabllm_branch", "fusion", "downstream_acids")


def run_config(cfg: Dict[str, Any], max_samples: int) -> Dict[str, Any]:
    """Settings that determine the results; stored in every checkpoint and compared before reusing it."""
    return {"max_samples": max_samples, **{k: cfg[k] for k in RUN_CONFIG_KEYS}}


def get_split(bundle, ds_proc: Path, protocol: str, seed: int, cfg: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """Load the locked split file for (protocol, seed) or create and save it."""
    split_file = ds_proc / f"splits_{protocol}_seed_{seed}.npz"
    if split_file.exists():
        z = np.load(split_file)
        return {k: z[k] for k in ("train_idx", "val_idx", "test_idx")}
    sp = create_split(
        bundle,
        seed=seed,
        protocol=protocol,
        train_pool_ratio=float(cfg["split_protocol"]["train_pool_ratio"]),
        val_ratio_within_train_pool=float(cfg["split_protocol"]["val_ratio_within_train_pool"]),
    )
    np.savez_compressed(split_file, **sp)
    return sp


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M1-M4 (+ M4_Attn, ablations) under both protocols.")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "default_config.json"))
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--num_seeds", type=int, default=None)
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--protocols", nargs="*", default=None)
    parser.add_argument("--no_attn_bonus", action="store_true")
    parser.add_argument("--no_ablation", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    max_samples = args.max_samples or int(cfg["max_samples_per_dataset"])
    seeds = [int(s) for s in cfg["seeds"]]
    if args.num_seeds is not None:
        seeds = seeds[: args.num_seeds]
    datasets = args.datasets or list(cfg["datasets"])
    protocols = args.protocols or list(cfg["protocols"])
    ablation_protocols = set(cfg.get("ablation_protocols", ["paper"]))

    device = get_device()
    env_info = collect_environment_info()

    raw_dir = ROOT / "data" / "raw"
    proc_dir = ROOT / "data" / "processed"
    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    all_tables: List[pd.DataFrame] = []
    master_report: Dict[str, Any] = {
        "environment_downstream_run": env_info,
        "note_latency": (
            "RoBERTa/TabLLM ms/sample come from the embedding-extraction run "
            "(data/processed/*/pretrained_branch_stats.json); TCN, adapter, fusion and "
            "UMAP/VAE/FEIF timings are measured in this run's environment."
        ),
        "config": cfg,
        "seeds_evaluated": seeds,
        "max_samples_per_dataset": max_samples,
        "results": {},
    }

    for protocol in protocols:
        master_report["results"][protocol] = {}
        for ds_name in datasets:
            ckpt = res_dir / f"checkpoint_{protocol}_{ds_name}.json"
            # Reuse a checkpoint only if it was produced with the same settings
            payload = load_config(ckpt) if ckpt.exists() and args.num_seeds is None else None
            if payload is not None and payload.get("run_config") != run_config(cfg, max_samples):
                print(f"\n[{protocol} | {ds_name}] {ckpt.name} was made with other settings -> re-running")
                payload = None
            if payload is not None:
                print(f"\n[{protocol} | {ds_name}] loading checkpoint {ckpt.name}")
            else:
                payload = run_dataset(
                    ds_name, protocol, seeds, cfg, max_samples, device, raw_dir, proc_dir, res_dir,
                    with_attn=not args.no_attn_bonus,
                    with_ablation=(not args.no_ablation) and protocol in ablation_protocols,
                )
                if args.num_seeds is None:
                    save_json(payload, ckpt)
            master_report["results"][protocol][ds_name] = payload
            comp_df = build_three_level_comparison_dataframe(
                dataset_name=ds_name,
                paper_bench=cfg["paper_reported_benchmarks"][ds_name],
                agg_results=payload["aggregated"],
                protocol=protocol,
            )
            comp_df.to_csv(res_dir / f"comparison_table_{protocol}_{ds_name}.csv", index=False)
            all_tables.append(comp_df)

    combined_df = pd.concat(all_tables, axis=0, ignore_index=True)
    combined_df.to_csv(res_dir / "three_level_comparison_all.csv", index=False)
    save_json(master_report, res_dir / "master_experiment_results.json")
    print("\n=== THREE-LEVEL COMPARISON SUMMARY ===")
    print(combined_df.to_string(index=False))


def run_dataset(
    ds_name: str,
    protocol: str,
    seeds: List[int],
    cfg: Dict[str, Any],
    max_samples: int,
    device,
    raw_dir: Path,
    proc_dir: Path,
    res_dir: Path,
    with_attn: bool,
    with_ablation: bool,
) -> Dict[str, Any]:
    print(f"\n{'=' * 72}\n[{protocol.upper()} protocol] Dataset: {ds_name.upper()} (N={max_samples})\n{'=' * 72}")
    bundle = load_bundle(ds_name, raw_dir, max_samples, seeds[0])
    ds_proc = proc_dir / f"{ds_name}_{max_samples}"
    rob_emb = np.load(ds_proc / "roberta_emb.npy")
    tab_emb = np.load(ds_proc / "tabllm_emb.npy")
    assert rob_emb.shape[0] == tab_emb.shape[0] == len(bundle.y), "Cached embeddings do not match data rows!"
    branch_stats = load_config(ds_proc / "pretrained_branch_stats.json")
    rob_ms = float(branch_stats["roberta"]["inference_ms_per_sample"])
    tab_ms = float(branch_stats["tabllm"]["inference_ms_per_sample"])

    exp_keys = ["M1", "M2", "M3", "M4"] + (["M4_Attn"] if with_attn else [])
    if with_ablation:
        exp_keys += ["A1", "A4", "R2", "R3", "R4", "U1", "T1", "T2", "T3", "T4"]
    runs: Dict[str, List[Dict[str, Any]]] = {k: [] for k in exp_keys}
    fusion_meta_logs: List[Dict[str, Any]] = []
    split_summary: Dict[str, Any] = {}

    for sd in seeds:
        t_seed = time.perf_counter()
        set_global_seed(sd)
        sp = get_split(bundle, ds_proc, protocol, sd, cfg)
        train_idx, val_idx, test_idx = sp["train_idx"], sp["val_idx"], sp["test_idx"]
        split_summary[str(sd)] = {
            "n_train": int(len(train_idx)), "n_val": int(len(val_idx)), "n_test": int(len(test_idx)),
            "test_share": float(len(test_idx) / len(bundle.y)),
            "train_attack_rate": float(bundle.y[train_idx].mean()),
            "val_attack_rate": float(bundle.y[val_idx].mean()) if len(val_idx) else None,
            "test_attack_rate": float(bundle.y[test_idx].mean()),
            "session_overlap_train_test": int(
                len(set(bundle.session_ids[train_idx]) & set(bundle.session_ids[test_idx]))
            ),
        }

        windows = build_causal_temporal_windows(
            raw_numeric=bundle.raw_numeric, sequence_ids=bundle.sequence_ids,
            train_idx=train_idx, window_size=int(cfg["tcn_branch"]["window_size"]),
        )
        tcn_emb, tcn_stats = fit_and_extract_tcn_embeddings(
            windows=windows, y=bundle.y, train_idx=train_idx, val_idx=val_idx,
            cfg=cfg["tcn_branch"], device=device,
        )
        tcn_ms = float(tcn_stats["inference_ms_per_sample"])

        set_global_seed(sd)
        tab_adapted, tab_adapter_ms = adapt_embeddings_train_only(
            raw_tab_emb=tab_emb, y=bundle.y, train_idx=train_idx, val_idx=val_idx, device=device, out_dim=64,
            epochs=int(cfg["tabllm_branch"]["adapter_epochs"]),
        )
        variants, f_meta = build_fused_variants(
            sample_ids=bundle.sample_ids, roberta_emb=rob_emb, tcn_emb=tcn_emb, tabllm_emb=tab_adapted,
            y=bundle.y, train_idx=train_idx, val_idx=val_idx, fusion_cfg=cfg["fusion"], device=device,
            include_attention_bonus=with_attn,
        )
        rob_adapter_ms = 0.0
        if with_ablation:
            set_global_seed(sd)
            rob_adapted, rob_adapter_ms = adapt_embeddings_train_only(
                raw_tab_emb=rob_emb, y=bundle.y, train_idx=train_idx, val_idx=val_idx, device=device, out_dim=64,
            epochs=int(cfg["tabllm_branch"]["adapter_epochs"]),
            )
            variants.update(build_adapter_ablation_variants(
                sample_ids=bundle.sample_ids, roberta_raw=rob_emb, roberta_adapted=rob_adapted,
                tcn_emb=tcn_emb, tabllm_raw=tab_emb, tabllm_adapted=tab_adapted, train_idx=train_idx,
            ))
            variants["U1"] = variants["M1"]  # M1 without the UMAP stage
            for j in "1234":  # T1-T4: M1-M4 with VAE, FEIF and threshold fitted on ALL training records
                variants[f"T{j}"] = variants[f"M{j}"]
        fusion_meta_logs.append({"seed": sd, "meta": f_meta})

        tab_a = tab_ms + tab_adapter_ms
        rob_a = rob_ms + rob_adapter_ms
        attn_ms = float(f_meta.get("M4_Attn", {}).get("fusion_overhead_ms_per_sample", 0.0))
        branch_ms_map = {
            "M1": rob_ms + tcn_ms, "M2": rob_ms + tab_a, "M3": tcn_ms + tab_a,
            "M4": rob_ms + tcn_ms + tab_a, "M4_Attn": rob_ms + tcn_ms + tab_a + attn_ms,
            "A1": rob_a + tcn_ms, "A4": rob_a + tcn_ms + tab_a,
            "R2": rob_ms + tab_ms, "R3": tcn_ms + tab_ms, "R4": rob_ms + tcn_ms + tab_ms,
            "U1": rob_ms + tcn_ms,
        }
        branch_ms_map.update({f"T{j}": branch_ms_map[f"M{j}"] for j in "1234"})

        acids_no_umap = copy.deepcopy(cfg["downstream_acids"])
        acids_no_umap["umap"]["enabled"] = False
        acids_all_train = {**cfg["downstream_acids"], "fit_on": "train"}
        for k in exp_keys:
            out = run_fixed_acids_downstream(
                X_fused=variants[k], y=bundle.y, train_idx=train_idx, val_idx=val_idx, test_idx=test_idx,
                acids_cfg=acids_no_umap if k == "U1" else acids_all_train if k in ("T1", "T2", "T3", "T4") else cfg["downstream_acids"],
                seed=sd, device=device,
            )
            total_ms = branch_ms_map[k] + float(out["timing"]["downstream_test_ms_per_sample"])
            m = compute_all_metrics(
                y_true=bundle.y[test_idx], y_pred=out["test_preds"], anomaly_scores=out["test_scores"],
                inference_ms_per_sample=total_ms, attack_types=bundle.attack_types[test_idx],
            )
            m["seed"] = sd
            m["val_lambda"] = out["val_lambda"]
            m["val_macro_f1"] = out["val_macro_f1"]
            m["timing_breakdown"] = {"feature_branches_ms": branch_ms_map[k], **out["timing"]}
            runs[k].append(m)
            print(
                f"  [{protocol} | seed {sd} | {k:7s}] P={m['precision']*100:5.2f} R={m['recall']*100:5.2f} "
                f"F1={m['f1']*100:5.2f} MacroF1={m['macro_f1']*100:5.2f} FPR={m['fpr']*100:5.2f} "
                f"AUC={m['roc_auc']*100:5.2f} lambda={out['val_lambda']:.2f}",
                flush=True,
            )
        print(f"  seed {sd} done in {time.perf_counter() - t_seed:.0f}s", flush=True)

    agg = {k: aggregate_seed_results(v) for k, v in runs.items()}
    save_confusion_matrix_grid(agg, f"{ds_name.upper()} ({protocol} protocol)",
                               res_dir / f"confusion_matrices_{protocol}_{ds_name}.png")
    paired = {}
    for b in ["M2", "M3", "M4", "M4_Attn"]:
        if b in runs:
            paired[f"{b}_vs_M1"] = {
                met: paired_seed_comparison(runs["M1"], runs[b], met) for met in ("macro_f1", "f1", "fpr")
            }
    if with_ablation:
        paired["A4_vs_A1"] = {met: paired_seed_comparison(runs["A1"], runs["A4"], met) for met in ("macro_f1", "f1", "fpr")}
        paired["R4_vs_M1"] = {met: paired_seed_comparison(runs["M1"], runs["R4"], met) for met in ("macro_f1", "f1", "fpr")}
        for b in ("T2", "T3", "T4"):
            paired[f"{b}_vs_T1"] = {met: paired_seed_comparison(runs["T1"], runs[b], met) for met in ("macro_f1", "f1", "fpr", "roc_auc")}
        paired["U1_vs_M1"] = {met: paired_seed_comparison(runs["M1"], runs["U1"], met) for met in ("macro_f1", "f1", "fpr", "roc_auc")}
        paired["A1_vs_M1"] = {met: paired_seed_comparison(runs["M1"], runs["A1"], met) for met in ("macro_f1", "f1", "fpr")}

    return {
        "protocol": protocol,
        "run_config": run_config(cfg, max_samples),
        "pretrained_branch_stats": branch_stats,
        "split_summary": split_summary,
        "aggregated": agg,
        "paired_comparisons": paired,
        "seed_runs": runs,
        "fusion_meta": fusion_meta_logs,
    }


if __name__ == "__main__":
    main()
