"""Comprehensive evaluation metrics, error-type breakdown, and plotting utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    anomaly_scores: np.ndarray,
    inference_ms_per_sample: float,
    attack_types: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Compute all mandatory metrics + confusion matrix + per-attack recall breakdown."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp) / max(1.0, float(fp + tn))

    try:
        auc = float(roc_auc_score(y_true, anomaly_scores))
    except ValueError:
        auc = 0.5

    per_attack_recall: Dict[str, float] = {}
    if attack_types is not None:
        for atype in sorted(set(str(a) for a in attack_types)):
            if atype.lower() == "normal":
                continue
            mask = attack_types == atype
            if int(np.sum(mask)) > 0:
                per_attack_recall[atype] = float(np.mean(y_pred[mask] == 1))

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "fpr": fpr,
        "roc_auc": auc,
        "inference_ms_per_sample": float(inference_ms_per_sample),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "per_attack_recall": per_attack_recall,
    }


def aggregate_seed_results(seed_runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate mean and std across random seeds for every scalar metric."""
    scalar_keys = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "macro_f1",
        "fpr",
        "roc_auc",
        "inference_ms_per_sample",
    ]
    summary: Dict[str, Any] = {}
    for k in scalar_keys:
        vals = np.array([r[k] for r in seed_runs], dtype=np.float64)
        summary[f"{k}_mean"] = float(np.mean(vals))
        summary[f"{k}_std"] = float(np.std(vals, ddof=0))
        summary[f"{k}_median"] = float(np.median(vals))

    # Sum confusion matrices across seeds for global error inspection
    cm_sum = {"tn": 0, "fp": 0, "fn": 0, "tp": 0}
    for r in seed_runs:
        for ck in cm_sum:
            cm_sum[ck] += int(r["confusion_matrix"][ck])
    summary["confusion_matrix_total"] = cm_sum

    # Average per-attack recall
    all_attacks = sorted({a for r in seed_runs for a in r.get("per_attack_recall", {}).keys()})
    summary["per_attack_recall_mean"] = {
        a: float(np.mean([r["per_attack_recall"][a] for r in seed_runs if a in r["per_attack_recall"]]))
        for a in all_attacks
    }
    return summary


def save_confusion_matrix_grid(
    agg_results: Dict[str, Dict[str, Any]],
    dataset_name: str,
    out_path: str | Path,
) -> None:
    """Plot publication-ready confusion matrices for M1-M4."""
    models = [m for m in ["M1", "M2", "M3", "M4"] if m in agg_results]
    fig, axes = plt.subplots(1, len(models), figsize=(3.4 * len(models), 3.0), dpi=300)
    if len(models) == 1:
        axes = [axes]

    titles = {
        "M1": "M1: RoBERTa+TCN\n(Reproduced A-CIDS)",
        "M2": "M2: RoBERTa+TabLLM\n(w/o TCN)",
        "M3": "M3: TCN+TabLLM\n(w/o RoBERTa)",
        "M4": "M4: Tri-Modal Fusion\n(Proposed)",
    }

    for ax, m in zip(axes, models):
        cm_d = agg_results[m]["confusion_matrix_total"]
        mat = np.array([[cm_d["tn"], cm_d["fp"]], [cm_d["fn"], cm_d["tp"]]], dtype=np.float64)
        row_sums = mat.sum(axis=1, keepdims=True)
        mat_pct = (mat / np.maximum(row_sums, 1.0)) * 100.0
        annot = np.array(
            [
                [f"{int(mat[0,0])}\n({mat_pct[0,0]:.1f}%)", f"{int(mat[0,1])}\n({mat_pct[0,1]:.1f}%)"],
                [f"{int(mat[1,0])}\n({mat_pct[1,0]:.1f}%)", f"{int(mat[1,1])}\n({mat_pct[1,1]:.1f}%)"],
            ]
        )
        sns.heatmap(
            mat_pct,
            annot=annot,
            fmt="",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred Normal", "Pred Attack"],
            yticklabels=["True Normal", "True Attack"],
            ax=ax,
            vmin=0,
            vmax=100,
            annot_kws={"size": 8.5, "weight": "bold"},
        )
        ax.set_title(titles.get(m, m), fontsize=9.5, fontweight="bold")
        ax.tick_params(axis="both", labelsize=8)

    fig.suptitle(f"Aggregated Test Confusion Matrices ({dataset_name})", fontsize=10.5, y=1.03)
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def build_three_level_comparison_dataframe(
    dataset_name: str,
    paper_bench: Dict[str, float],
    agg_results: Dict[str, Dict[str, Any]],
    protocol: str = "paper",
) -> pd.DataFrame:
    """Create the mandatory 3-level comparison table (Paper vs M1 Reproduced vs M2-M4 Proposed)."""
    rows: List[Dict[str, Any]] = [
        {
            "Dataset": dataset_name,
            "Level": "(i) Reference Paper",
            "Experiment": "A-CIDS (Frimpong et al., 2025)",
            "Branches": "RoBERTa + TCN",
            "Precision (%)": f"{paper_bench['precision']*100:.2f}",
            "Recall (%)": f"{paper_bench['recall']*100:.2f}",
            "F1-Score (%)": f"{paper_bench['f1']*100:.2f}",
            "Macro-F1 (%)": "N/R",
            "FPR (%)": f"{paper_bench['fpr']*100:.2f}",
            "ROC-AUC (%)": f"{paper_bench['roc_auc']*100:.2f}",
            "Inference (ms/sample)": f"{paper_bench['total_latency_ms']:.2f}*",
        }
    ]
    for row in rows:
        row["Protocol"] = "as reported in paper"

    branch_labels = {
        "M1": ("(ii) Reproduced Baseline", "RoBERTa + TCN"),
        "M2": ("(iii) Proposed Ablation", "RoBERTa + TabLLM"),
        "M3": ("(iii) Proposed Ablation", "TCN + TabLLM"),
        "M4": ("(iii) Proposed Tri-Fusion", "RoBERTa + TCN + TabLLM"),
        "M4_Attn": ("(iii) Bonus Attention Fusion", "RoBERTa + TCN + TabLLM (Attn)"),
        "A1": ("Ablation: adapter fairness", "RoBERTa(adapter) + TCN"),
        "A4": ("Ablation: adapter fairness", "RoBERTa(adapter) + TCN + TabLLM(adapter)"),
        "T1": ("Supplementary: fit on all training records", "RoBERTa + TCN"),
        "T2": ("Supplementary: fit on all training records", "RoBERTa + TabLLM"),
        "T3": ("Supplementary: fit on all training records", "TCN + TabLLM"),
        "T4": ("Supplementary: fit on all training records", "RoBERTa + TCN + TabLLM"),
        "U1": ("Supplementary: without UMAP", "RoBERTa + TCN"),
        "R2": ("Ablation: raw TabLLM", "RoBERTa + TabLLM(raw)"),
        "R3": ("Ablation: raw TabLLM", "TCN + TabLLM(raw)"),
        "R4": ("Ablation: raw TabLLM", "RoBERTa + TCN + TabLLM(raw)"),
    }

    for exp_key in ["M1", "M2", "M3", "M4", "M4_Attn", "A1", "A4", "R2", "R3", "R4", "U1", "T1", "T2", "T3", "T4"]:
        if exp_key not in agg_results:
            continue
        r = agg_results[exp_key]
        lvl, br = branch_labels[exp_key]
        rows.append(
            {
                "Dataset": dataset_name,
                "Level": lvl,
                "Experiment": exp_key,
                "Branches": br,
                "Precision (%)": f"{r['precision_mean']*100:.2f} ± {r['precision_std']*100:.2f}",
                "Recall (%)": f"{r['recall_mean']*100:.2f} ± {r['recall_std']*100:.2f}",
                "F1-Score (%)": f"{r['f1_mean']*100:.2f} ± {r['f1_std']*100:.2f}",
                "Macro-F1 (%)": f"{r['macro_f1_mean']*100:.2f} ± {r['macro_f1_std']*100:.2f}",
                "FPR (%)": f"{r['fpr_mean']*100:.2f} ± {r['fpr_std']*100:.2f}",
                "ROC-AUC (%)": f"{r['roc_auc_mean']*100:.2f} ± {r['roc_auc_std']*100:.2f}",
                "Inference (ms/sample)": f"{r['inference_ms_per_sample_mean']:.2f}",
                "Protocol": protocol,
            }
        )

    return pd.DataFrame(rows)


def paired_seed_comparison(
    seed_runs_a: List[Dict[str, Any]],
    seed_runs_b: List[Dict[str, Any]],
    metric: str = "macro_f1",
) -> Dict[str, Any]:
    """
    Paired comparison of two experiments evaluated on the SAME seeds/splits (b minus a).
    Reports mean/std of the per-seed difference and how many seeds b beats a. With only 5 seeds
    no significance claim is made; a difference smaller than its std is reported as inconclusive.
    """
    a_by_seed = {r["seed"]: r[metric] for r in seed_runs_a}
    b_by_seed = {r["seed"]: r[metric] for r in seed_runs_b}
    seeds = sorted(set(a_by_seed) & set(b_by_seed))
    diffs = np.array([b_by_seed[s] - a_by_seed[s] for s in seeds], dtype=np.float64)
    mean_d = float(np.mean(diffs)) if len(diffs) else 0.0
    std_d = float(np.std(diffs, ddof=0)) if len(diffs) else 0.0
    return {
        "metric": metric,
        "seeds": seeds,
        "per_seed_diff": diffs.tolist(),
        "mean_diff": mean_d,
        "std_diff": std_d,
        "wins": int(np.sum(diffs > 0)),
        "n": int(len(diffs)),
        "conclusive": bool(abs(mean_d) > std_d and len(diffs) >= 3),
    }
