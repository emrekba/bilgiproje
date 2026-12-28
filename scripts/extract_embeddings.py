"""Step 2: Extract & cache pretrained RoBERTa and TabLLM intermediate embeddings."""

from __future__ import annotations

import os
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
torch.set_num_threads(4)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.branch_roberta import RoBERTaBranchExtractor
from src.branch_tabllm import TabLLMBranchExtractor
from src.data_fetcher import fetch_ton_iot, fetch_veremi_extension
from src.preprocessing import prepare_ton_iot_bundle, prepare_veremi_bundle
from src.utils import get_device, load_config, save_json, set_global_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract RoBERTa and TabLLM embeddings.")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "default_config.json"))
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--roberta_model", type=str, default=None)
    parser.add_argument("--tabllm_model", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    max_samples = args.max_samples or int(cfg["max_samples_per_dataset"])
    seeds = [int(s) for s in cfg["seeds"]]
    set_global_seed(seeds[0])

    device = get_device()
    rob_cfg = cfg["roberta_branch"]
    tab_cfg = cfg["tabllm_branch"]
    rob_model_name = args.roberta_model or str(rob_cfg["model_name"])
    tab_model_name = args.tabllm_model or str(tab_cfg["model_name"])

    print(f"[Embeddings] Device={device} | RoBERTa={rob_model_name} | TabLLM={tab_model_name}")
    roberta_extractor = RoBERTaBranchExtractor(
        model_name=rob_model_name,
        max_length=int(rob_cfg["max_length"]),
        batch_size=int(rob_cfg["batch_size"]),
        device=device,
    )
    tabllm_extractor = TabLLMBranchExtractor(
        model_name=tab_model_name,
        max_length=int(tab_cfg["max_length"]),
        batch_size=int(tab_cfg["batch_size"]),
        device=device,
        prompt_position=str(tab_cfg.get("prompt_position", "suffix")),
    )

    raw_dir = ROOT / "data" / "raw"
    proc_dir = ROOT / "data" / "processed"

    for ds_name in cfg["datasets"]:
        if ds_name == "ton_iot":
            df = fetch_ton_iot(raw_dir, max_samples=max_samples, seed=seeds[0])
            bundle = prepare_ton_iot_bundle(df)
        elif ds_name == "veremi_ext":
            df = fetch_veremi_extension(raw_dir, max_samples=max_samples, seed=seeds[0])
            bundle = prepare_veremi_bundle(df)
        else:
            raise ValueError(f"Unknown dataset: {ds_name}")

        ds_out = proc_dir / f"{ds_name}_{max_samples}"
        ds_out.mkdir(parents=True, exist_ok=True)

        rob_file = ds_out / "roberta_emb.npy"
        tab_file = ds_out / "tabllm_emb.npy"
        stats_file = ds_out / "pretrained_branch_stats.json"

        print(f"\n[{ds_name}] Extracting RoBERTa embeddings ({len(bundle.roberta_texts)} rows)...")
        rob_emb, rob_stats = roberta_extractor.extract_all(bundle.roberta_texts)
        np.save(rob_file, rob_emb)
        print(f"  -> RoBERTa shape={rob_emb.shape}, latency={rob_stats['inference_ms_per_sample']:.3f} ms/sample")

        print(f"[{ds_name}] Extracting TabLLM intermediate embeddings ({len(bundle.tabllm_texts)} rows)...")
        tab_emb, tab_stats = tabllm_extractor.extract_all(bundle.tabllm_texts, dataset_name=ds_name)
        np.save(tab_file, tab_emb)
        print(f"  -> TabLLM shape={tab_emb.shape}, latency={tab_stats['inference_ms_per_sample']:.3f} ms/sample")

        save_json(
            {
                "roberta_model": rob_model_name,
                "tabllm_model": tab_model_name,
                "roberta": rob_stats,
                "tabllm": tab_stats,
            },
            stats_file,
        )


if __name__ == "__main__":
    main()
