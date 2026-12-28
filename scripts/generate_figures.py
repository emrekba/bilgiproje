"""Step 4b: Draw the architecture figure of the paper."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def draw_architecture_diagram(out_pdf: Path, out_png: Path) -> None:
    """Draw clean vector IEEE conference architecture diagram of Proposed Tri-Modal A-CIDS."""
    fig, ax = plt.subplots(figsize=(11.2, 4.1), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 42)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#F4F6F9", ec="#2C3E50", lw=1.3, fontsize=8.0, bold=False, subtext=None):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.35,rounding_size=0.9",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(rect)
        if subtext:
            ax.text(
                x + w / 2, y + h * 0.64, text,
                ha="center", va="center", fontsize=fontsize,
                fontweight="bold" if bold else "normal", color="#1A252F",
            )
            ax.text(
                x + w / 2, y + h * 0.28, subtext,
                ha="center", va="center", fontsize=fontsize - 1.1, color="#34495E",
            )
        else:
            ax.text(
                x + w / 2, y + h / 2, text,
                ha="center", va="center", fontsize=fontsize,
                fontweight="bold" if bold else "normal", color="#1A252F",
            )

    def arrow(x1, y1, x2, y2, color="#2C3E50", lw=1.3):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", color=color, lw=lw),
        )

    # Stage headers
    ax.text(7.5, 40.2, "1. Data & Splits", fontsize=8.8, fontweight="bold", ha="center", color="#1F4E79")
    # Header text without Unicode en-dash issues
    ax.text(31.5, 40.2, "2. Tri-Modal Feature Extraction (M1-M4)", fontsize=8.8, fontweight="bold", ha="center", color="#1F4E79")
    ax.text(58.5, 40.2, "3. Alignment & Fusion", fontsize=8.8, fontweight="bold", ha="center", color="#1F4E79")
    ax.text(83.5, 40.2, "4. Fixed A-CIDS Pipeline (Train-Fit Only)", fontsize=8.8, fontweight="bold", ha="center", color="#1F4E79")

    # Input Data Box
    box(
        1.0, 11.5, 13.4, 25.0,
        "VFN / IoT Telemetry\n(VeReMi_Ext & ToN-IoT)",
        fc="#EBF5FB", ec="#2874A6", bold=True, fontsize=7.5,
        subtext="- Stratified 80/20\n- Session-disjoint 80/20\n  (supplementary)\n- 5 Seeds, Same Splits\n- Sample ID Alignment",
    )

    # Branch 1: RoBERTa
    box(
        18.0, 29.0, 27.0, 8.2,
        "Branch 1: RoBERTa (Text)",
        fc="#E8F8F5", ec="#148F77", bold=True, fontsize=8.0,
        subtext="Log Fields / BSM Fields as Text -> roberta-base\nMean-Pooled Hidden State $e_{rob} \\in \\mathbb{R}^{768}$",
    )
    # Branch 2: TCN
    box(
        18.0, 18.0, 27.0, 8.2,
        "Branch 2: Causal TCN (Temporal/Numeric)",
        fc="#FEF9E7", ec="#B7950B", bold=True, fontsize=8.0,
        subtext="Sequence Window (W=8) -> 3-Layer Dilated Conv1d\nCausal Last-Step Readout $e_{tcn} \\in \\mathbb{R}^{32}$",
    )
    # Branch 3: TabLLM (Proposed Highlight)
    box(
        18.0, 5.0, 27.0, 10.2,
        "Branch 3: TabLLM-Style Encoder [PROPOSED]",
        fc="#FDEDEC", ec="#C0392B", lw=1.8, bold=True, fontsize=8.1,
        subtext="Text Template Serialization ('The col is val.')\n-> Flan-T5 Encoder (512-d) + Supervised Adapter\nIntermediate Embedding $e_{tab} \\in \\mathbb{R}^{64}$",
    )

    arrow(14.4, 31.0, 18.0, 33.1)
    arrow(14.4, 23.0, 18.0, 22.1)
    arrow(14.4, 16.0, 18.0, 10.1, color="#C0392B", lw=1.5)

    # Alignment & Fusion Box
    box(
        49.0, 10.0, 19.0, 26.5,
        "Sample-Aligned\nTri-Modal Fusion",
        fc="#F5EEF8", ec="#7D3C98", bold=True, fontsize=8.2,
        subtext="Train-Only StandardScaler\n+ $1/\\sqrt{d_b}$ Energy Balance\n\nM1: $[e_{rob} \\parallel e_{tcn}]$\nM2: $[e_{rob} \\parallel e_{tab}]$\nM3: $[e_{tcn} \\parallel e_{tab}]$\nM4: $[e_{rob} \\parallel e_{tcn} \\parallel e_{tab}]$\n(+ Opt. Gated Attention)",
    )
    arrow(45.0, 33.1, 49.0, 29.5)
    arrow(45.0, 22.1, 49.0, 23.2)
    arrow(45.0, 10.1, 49.0, 15.5, color="#C0392B", lw=1.5)

    # Fixed Downstream Boxes: UMAP -> VAE -> FEIF -> Output
    box(
        72.0, 29.0, 26.5, 7.8,
        "UMAP Manifold Projection",
        fc="#EAEDED", ec="#566573", bold=True, fontsize=8.0,
        subtext="Fit on Train (unsup.) -> Transform Test (d=16)",
    )
    box(
        72.0, 18.2, 26.5, 8.2,
        "VAE Latent Feature Selection",
        fc="#EAEDED", ec="#566573", bold=True, fontsize=8.0,
        subtext="Fit on Benign Train | J=32 | $\\mathrm{Var}(\\mu)+\\mathbb{E}[\\sigma]$ -> Top-16",
    )
    box(
        72.0, 7.2, 26.5, 8.4,
        "FEIF Anomaly Detector",
        fc="#EBF5FB", ec="#1B4F72", bold=True, fontsize=8.0,
        subtext="Fit on Benign Train | 100 Trees, Depth=10, $\\varepsilon=0.05$\nFixed $\\theta = \\mu_C + 2\\sigma_C$ -> Normal / Attack",
    )

    arrow(68.0, 25.0, 72.0, 32.8)
    arrow(85.25, 29.0, 85.25, 26.4)
    arrow(85.25, 18.2, 85.25, 15.6)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(pad=0.2)
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.savefig(out_png, bbox_inches="tight", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    draw_architecture_diagram(
        ROOT / "paper" / "fig_architecture.pdf",
        ROOT / "results" / "fig_architecture.png",
    )
    print("Generated the architecture figure.")
