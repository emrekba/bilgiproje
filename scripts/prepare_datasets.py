"""Step 1: Fetch ToN-IoT & VeReMi_Extension (0709) subsets and lock split indices for both protocols."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_fetcher import fetch_ton_iot, fetch_veremi_extension
from src.preprocessing import (
    create_split,
    prepare_ton_iot_bundle,
    prepare_veremi_bundle,
)
from src.utils import load_config, save_json, set_global_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch datasets and save immutable split indices.")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "default_config.json"))
    parser.add_argument("--max_samples", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    max_samples = args.max_samples or int(cfg["max_samples_per_dataset"])
    seeds = [int(s) for s in cfg["seeds"]]
    raw_dir = ROOT / "data" / "raw"
    proc_dir = ROOT / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)

    set_global_seed(seeds[0])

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

        save_json(bundle.schema_manifest, ds_out / "schema_manifest.json")

        split_summary = {}
        for protocol in cfg["protocols"]:
            split_summary[protocol] = {}
            for sd in seeds:
                sp = create_split(
                    bundle,
                    seed=sd,
                    protocol=protocol,
                    train_pool_ratio=float(cfg["split_protocol"]["train_pool_ratio"]),
                    val_ratio_within_train_pool=float(cfg["split_protocol"]["val_ratio_within_train_pool"]),
                )
                np.savez_compressed(ds_out / f"splits_{protocol}_seed_{sd}.npz", **sp)
                split_summary[protocol][str(sd)] = {
                    "n_train": int(len(sp["train_idx"])),
                    "n_val": int(len(sp["val_idx"])),
                    "n_test": int(len(sp["test_idx"])),
                    "test_share": float(len(sp["test_idx"]) / len(bundle.y)),
                    "train_attack_rate": float(np.mean(bundle.y[sp["train_idx"]])),
                    "val_attack_rate": float(np.mean(bundle.y[sp["val_idx"]])) if len(sp["val_idx"]) else None,
                    "test_attack_rate": float(np.mean(bundle.y[sp["test_idx"]])),
                }

        save_json(
            {
                "dataset": ds_name,
                "total_samples": int(len(bundle.y)),
                "overall_attack_rate": float(np.mean(bundle.y)),
                "unique_sessions": int(len(set(bundle.session_ids))),
                "sample_roberta_text": bundle.roberta_texts[0],
                "sample_tabllm_serialization": bundle.tabllm_texts[0],
                "splits_by_seed": split_summary,
            },
            ds_out / "dataset_summary.json",
        )
        print(f"[{ds_name}] Prepared {len(bundle.y)} samples & saved 5-seed splits -> {ds_out}")


if __name__ == "__main__":
    main()
