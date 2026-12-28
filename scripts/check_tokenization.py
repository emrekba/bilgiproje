"""
Check how many RoBERTa / TabLLM inputs exceed the tokenizer max_length (i.e. are truncated),
and WHICH parts of the TabLLM serialization survive truncation.

Needs the tokenizers: from huggingface.co, from a local copy in models/<name>, or from a folder
given with --tabllm_tokenizer / --roberta_tokenizer (only the tokenizer files are needed).
Writes results/tokenization_check.json.

Usage:  python scripts/check_tokenization.py
        python scripts/check_tokenization.py --skip_roberta --tabllm_tokenizer <folder>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from transformers import AutoTokenizer

from src.branch_tabllm import TASK_PROMPTS
from src.data_fetcher import fetch_ton_iot, fetch_veremi_extension
from src.preprocessing import prepare_ton_iot_bundle, prepare_veremi_bundle
from src.utils import load_config, save_json

# Phrases that mark each serialized field (checked in the text that survives truncation)
FIELD_MARKERS = {
    "veremi_ext": ["heading x", "heading y", "pseudonym rotation indicator", "message ID gap", "Task:"],
    "ton_iot": ["HTTP response body length", "Task:"],
}


def _load_tok(model_name: str, override: str | None = None):
    if override:
        return AutoTokenizer.from_pretrained(override)
    local_candidate = ROOT / "models" / model_name.split("/")[-1]
    source = str(local_candidate) if local_candidate.exists() else model_name
    return AutoTokenizer.from_pretrained(source)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tabllm_tokenizer", type=str, default=None)
    parser.add_argument("--roberta_tokenizer", type=str, default=None)
    parser.add_argument("--skip_roberta", action="store_true")
    args = parser.parse_args()

    cfg = load_config(ROOT / "configs" / "default_config.json")
    n = int(cfg["max_samples_per_dataset"])
    tab_tok = _load_tok(cfg["tabllm_branch"]["model_name"], args.tabllm_tokenizer)
    rob_tok = None if args.skip_roberta else _load_tok(cfg["roberta_branch"]["model_name"], args.roberta_tokenizer)
    rob_max = int(cfg["roberta_branch"]["max_length"])
    tab_max = int(cfg["tabllm_branch"]["max_length"])
    pos = str(cfg["tabllm_branch"].get("prompt_position", "suffix"))
    raw = ROOT / "data" / "raw"
    report = {"tabllm_max_length": tab_max, "prompt_position": pos, "datasets": {}}

    for ds in cfg["datasets"]:
        if ds == "ton_iot":
            b = prepare_ton_iot_bundle(fetch_ton_iot(raw, n))
        else:
            b = prepare_veremi_bundle(fetch_veremi_extension(raw, n))
        if pos == "prefix":
            tab_inputs = [f"{TASK_PROMPTS[ds]} {t}" for t in b.tabllm_texts]
        else:
            tab_inputs = [f"{t} {TASK_PROMPTS[ds]}" for t in b.tabllm_texts]
        ids = [tab_tok(t)["input_ids"] for t in tab_inputs]
        tab_len = np.array([len(x) for x in ids])
        # Text that actually reaches the encoder (max_length - 1 tokens + </s>)
        kept = [tab_tok.decode(x[: tab_max - 1]) for x in ids]
        kept_share = {m: float(np.mean([m in k for k in kept]) * 100) for m in FIELD_MARKERS.get(ds, [])}
        full_prompt_kept = float(np.mean([TASK_PROMPTS[ds].rstrip(".") in k for k in kept]) * 100)

        entry = {
            "tabllm_tokens_median": float(np.median(tab_len)),
            "tabllm_tokens_min": int(tab_len.min()),
            "tabllm_tokens_max": int(tab_len.max()),
            "tabllm_truncated_pct": float(np.mean(tab_len > tab_max) * 100),
            "pct_rows_keeping_field": kept_share,
            "pct_rows_keeping_full_task_prompt": full_prompt_kept,
        }
        print(f"[{ds}] TabLLM tokens median={entry['tabllm_tokens_median']:.0f} "
              f"min={entry['tabllm_tokens_min']} max={entry['tabllm_tokens_max']} "
              f"truncated(>{tab_max})={entry['tabllm_truncated_pct']:.1f}% (prompt_position={pos})")
        for m, v in kept_share.items():
            print(f"    rows keeping '{m}': {v:.1f}%")
        print(f"    rows keeping the full task prompt: {full_prompt_kept:.1f}%")

        if rob_tok is not None:
            rob_len = np.array([len(rob_tok(t)["input_ids"]) for t in b.roberta_texts])
            entry.update({
                "roberta_tokens_median": float(np.median(rob_len)),
                "roberta_tokens_max": int(rob_len.max()),
                "roberta_truncated_pct": float(np.mean(rob_len > rob_max) * 100),
            })
            print(f"[{ds}] RoBERTa tokens median={np.median(rob_len):.0f} max={rob_len.max()} "
                  f"truncated(>{rob_max})={entry['roberta_truncated_pct']:.1f}%")
        report["datasets"][ds] = entry

    save_json(report, ROOT / "results" / "tokenization_check.json")
    print(f"Saved -> {ROOT / 'results' / 'tokenization_check.json'}")


if __name__ == "__main__":
    main()
