# Tri-Modal Feature Fusion (`RoBERTa + TCN + TabLLM`) for Anomaly Detection in Vehicular Fog Networks

This repository reproduces the feature-extraction and detection pipeline of **A-CIDS** proposed by
**Frimpong et al. (2025)** (*Engineering Applications of Artificial Intelligence*, Vol. 158, Art. 111563)
and extends its feature-extraction stage with a third **TabLLM**-style intermediate-representation
branch (**Hegselmann et al., 2023**) on the **VeReMi_Extension (`0709`)** and **ToN-IoT** benchmarks.

---

## 1. Repository Structure

```text
bilgiproje/
├── configs/default_config.json      # Hyper-parameters, seeds, both split protocols, paper benchmarks
├── demo/                            # Saved models (seed 42) and a CPU-only demo, see demo/BENIOKU.md
├── src/
│   ├── data_fetcher.py              # ToN-IoT (HuggingFace mirror of UNSW release) & VeReMi_Ext 0709 (Zenodo)
│   ├── preprocessing.py             # Schema separation, paper & session split protocols, causal windows (W=8)
│   ├── branch_roberta.py            # Branch 1: frozen roberta-base, masked mean pooling (768-d)
│   ├── branch_tcn.py                # Branch 2: 3-layer dilated causal TCN (32-d), trained on train_idx
│   ├── branch_tabllm.py             # Branch 3: Text-Template serialization + flan-t5-small encoder (512-d) + adapter (64-d)
│   ├── fusion.py                    # Alignment, train-only scaling, M1–M4, M4_Attn, adapter ablations
│   ├── downstream_acids.py          # Fixed UMAP -> VAE -> FEIF (train-only fit, fixed threshold mu + 2 sigma)
│   ├── evaluation.py                # Metrics, 3-level tables, paired seed comparisons
│   └── utils.py                     # Seeding & environment logging
├── scripts/
│   ├── prepare_datasets.py          # Step 1: fetch data, lock split indices for both protocols
│   ├── extract_embeddings.py        # Step 2: cache RoBERTa & TabLLM embeddings (+ latency)
│   ├── check_tokenization.py        # Truncation check (which fields survive max_length)
│   ├── run_experiments.py           # Step 3: M1–M4, M4_Attn, ablations, U1, T1–T4, both protocols, 5 seeds
│   ├── run_repo_faithful_m1.py      # Step 3b: M1 with an untrained TCN, as in the authors' public code
│   ├── measure_inference_time.py    # Step 3c: ms per record on an idle computer
│   ├── build_paper_tables.py        # Step 4a: LaTeX result tables from results/*.json
│   └── generate_figures.py          # Step 4b: architecture figure
├── paper/main.tex                   # 4-page IEEE paper (tables are \input from paper/tables/)
└── results/                         # All metrics, per-seed runs, confusion matrices, CSV tables
```

---

## 2. Evaluation Protocols

| Protocol | Role | How it splits |
|---|---|---|
| `paper` | **Primary** | 80/20 class-stratified hold-out, 5 seeds (`42, 123, 456, 789, 2025`), as described in the reference paper (Sec. 4.2–4.3). The paper gives no seed values, validation set or splitting unit; **splitting by record is our reading**. |
| `session` | **Supplementary** (not the paper's) | Same 80/20 target, but no vehicle (VeReMi) or source–destination pair (ToN-IoT) is in both train and test. |

* Each `paper` seed has 52,631 training and 13,158 test records. There is no separate validation set; all
  networks use their final-epoch weights.
* The VAE, FEIF and threshold are fitted on the normal training records. The threshold is the paper's fixed
  rule `theta = mu_C + 2*sigma_C`.
* Within one protocol, **M1, M2, M3, M4, M4_Attn and all ablations use the identical
  `splits_<protocol>_seed_<seed>.npz` indices**.
* The authors' public repository (`github.com/hellosam23/Project-A-CIDS`) contains only skeleton code without
  dataset loading or a train–test split, and uses an **untrained** TCN. The protocol therefore follows the
  paper text; `run_repo_faithful_m1.py` reports M1 with an untrained TCN.

## 3. Leakage Controls

* Target columns (`label`, `type`, `attack_type`) and identifiers are excluded from every branch
  (runtime assertions), including the TabLLM serialization.
* Imputation, clipping, scaling, TCN, adapters, attention fusion, UMAP, VAE, Top-K selection, FEIF and the
  threshold are fitted **only on `train_idx`**; test records are placed with UMAP's `transform()`.
* With record-level splitting, neighbouring records of one vehicle or session can be in both train and test, and
  about 65% (VeReMi) and 76% (ToN-IoT) of the TCN training windows contain feature values, never labels, of a
  test record. The `session` protocol removes this.

## 4. Experiments

| ID | Branches | Purpose |
|---|---|---|
| M1 | RoBERTa + TCN | Reproduce A-CIDS |
| M2 | RoBERTa + TabLLM | TabLLM contribution without TCN |
| M3 | TCN + TabLLM | TabLLM contribution without RoBERTa |
| M4 | RoBERTa + TCN + TabLLM | Proposed tri-modal fusion |
| M4_Attn | gated multi-head attention over the 3 branches | Optional attention fusion |
| A1 / A4 | M1 / M4 with the same supervised adapter on RoBERTa | Adapter fairness |
| R2 / R3 / R4 | M2 / M3 / M4 with raw TabLLM (no adapter) | Is the gain from TabLLM or from the adapter? |
| M1-code | M1 with untrained TCN | Matches the authors' public code |
| U1 | M1 without the UMAP stage | Effect of UMAP |
| T1–T4 | M1–M4 with VAE, FEIF and threshold fitted on all training records | Effect of the records used to fit the detector |

F1 of the attack class (%, mean ± std over five seeds, `paper` protocol):

| | Paper | M1 | M2 | M3 | M4 |
|---|---|---|---|---|---|
| VeReMi_Extension | 99.02 | 85.8 ± 6.8 | 47.4 ± 19.1 | 81.6 ± 13.6 | 73.5 ± 28.2 |
| ToN-IoT | 99.12 | 13.1 ± 14.4 | 11.4 ± 11.9 | 18.5 ± 10.3 | 25.6 ± 20.2 |

## 5. Running

**Demo without training or GPU:** see `demo/BENIOKU.md` (`demo\kur.bat` once, then `demo\calistir.bat`).

**All experiments** (Python 3.13; about 3 hours on an RTX 3080 with four parallel jobs):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:OMP_NUM_THREADS = "3"; $env:NUMBA_NUM_THREADS = "3"

python scripts/prepare_datasets.py               # 1. data + locked splits (both protocols)
python scripts/extract_embeddings.py             # 2. RoBERTa / TabLLM embeddings (needs huggingface.co)
python scripts/run_experiments.py                # 3. all experiments
python scripts/run_repo_faithful_m1.py           # 3b. M1 with an untrained TCN
python scripts/measure_inference_time.py         # 3c. ms per record; run alone on an idle computer
python scripts/check_tokenization.py             # 3d. truncation check -> results/tokenization_check.json
python scripts/build_paper_tables.py             # 4a. LaTeX tables
python scripts/generate_figures.py               # 4b. architecture figure
```

* `run_experiments.py --datasets <name> --protocols <name>` runs one part, so parts can run in parallel. A final
  call without arguments merges the saved checkpoints. Every call, also with `--num_seeds`, rewrites the summary
  tables in `results/`.
* **Repeatability:** use the versions in `requirements.txt`, the same hardware and 3 threads as above. Repeating
  M1–M4 for seeds 42 and 123 on both datasets gave identical confusion matrices and AUC (16 of 16). A different
  number of threads can change the scores slightly.
* `paper/main.tex` (pdflatex or Tectonic) and `paper/rapor_tr.tex` (xelatex or Tectonic) build the two reports.

## 6. Known Limitations

* **Sample size:** 65,789 records per dataset; the paper uses 3,146,076 and 2,690,120. For ToN-IoT this is the
  largest sample that keeps the paper's 76:24 ratio with the 50,000 normal records of the available file; for
  VeReMi the same size was chosen to limit computation. The paper's exact files could not be identified.
* **VeReMi_Extension labels** come from the attacker code in each sender's trace-file name
  (`traceJSON-<sender>-*-A<atk>-*`, `A0` = normal).
* **ToN-IoT columns:** twelve categorical columns are used by no branch (`unused` in the schema manifest).
* **Text length:** with `max_length=512` no text is truncated (`results/tokenization_check.json`).
* **Inference time** (`results/inference_time.json`) was measured in batches on an RTX 3080 without text and window
  preparation. M4_Attn was not measured.
* **Variation:** results differ strongly between seeds, especially on ToN-IoT.
