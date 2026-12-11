# MoOD Endterm II — Group 1: Multi-criteria adaptive model selection

**Management of Organizational Data, Master's programme, 2026.** Group 1: Akhmetov · Nurbulatuly Tamirlan · Nurmagambetov.
Repository: https://github.com/NurmagambetovBakytzhan/MoOD-Endterm-Group1

This project extends our Midterm I work (vulnerability detection for Java functions with CodeBERT). We added an
**AdaptiveController** that chooses, batch by batch, which model to use when the input feature values are
degraded (5%, 10% or 20% missing or noisy values). The choice is made with

```
S(m) = a·F1(m) + b·R(m) + c·E(m)        a, b, c ≥ 0,  a + b + c = 1
```

Here F1 is macro F1, R is validation robustness (the share of F1 retained) and E is normalised efficiency
(log10 of throughput, so higher means faster). All three components are min-max normalised across the models for each quality band.
The weights are fixed on a separate validation stream (val-B). The test labels are read once, at the end.

| Deliverable | File |
|---|---|
| Short report (2–4 pages) | `report/Endterm_Report_Group1.pdf` (+ `.docx`) |
| Slides (10-minute defense) | `presentation/Endterm_Group1.pdf` (+ `.pptx`) |
| Speaker script (EN) | `presentation/Speech_EN.md` (+ `.docx`) |
| **Start here:** the whole project explained simply (context, examples, glossary) | `explanation_en.md` (English), `explanation_ru.md` (Russian) |
| Notebook with outputs | `notebooks/Endterm_Group1.ipynb` |
| All numbers | `results/metrics.json`, `results/data_quality.json`, `results/tests.json` |
| Adaptation events (MAPE-K log) | `results/adaptation_log.jsonl`, `results/knowledge_replay_*.json` |
| Run log | `results/logs/run_experiment.log` |

## Dataset

- **Source:** "X₁ with P₃" from https://github.com/rmusab/vul-llm-finetune/tree/main/Datasets/with_p3,
  archive `java_k_1_strict_2023_06_30.tar.gz` (repository commit 862ed17). The SHA-256 is in `data/data_version.json`.
- **Licence:** the repository has no licence file, so we use the data for academic purposes only.
- **Features:** frozen `microsoft/codebert-base` embeddings (mean of the last hidden layer over at most 512 tokens),
  768 numbers per function, computed in the midterm (`src/train_frozen_mlp.py` there).
- **Splits:** the original train / val / test split. Val is split 50/50 with stratification (seed 42) into
  **val-A** (model scores per band, thresholds, band edges) and **val-B** (the adaptation stream that fixes a, b, c).
  The split of each function is listed in `data/meta.csv` (`function_id`, `split`).

### Data dictionary (`data/meta.csv` + features)

| Column | Meaning |
|---|---|
| `function_id` | Primary key of the function in the midterm warehouse (`java_function`) |
| `split` | train / val / test (original split of the dataset) |
| `label` | 1 = vulnerable, 0 = not vulnerable (the target; never used as a feature) |
| `part` | P1 vulnerable version / P2 fixed version / P3 other function (not a feature) |
| `code_hash` | SHA-256 of the normalised code, used for the duplicate and leakage checks |
| `cwe`, `n_tokens` | CWE id and token count (descriptive only) |
| `X_<split>.npy` | 768 float32 features per row, in the same order as `meta.csv` |

### Preprocessing changes compared with the midterm

1. **Train-only leakage removal.** A function longer than 512 tokens is truncated, so two different functions can get
   the *same* embedding. Train rows identical to a val or test row are removed from train only (`results/data_quality.json`).
2. **All preprocessing is fitted on train only.** For every model: mean imputer → `StandardScaler` → classifier.
3. **Degradation is simulated on features only, with fixed seeds (`src/degrade.py`); labels are never changed.**
   *Missing* sets a cell to NaN, and the imputer then fills it with the training mean. *Noise* adds Gaussian noise
   with std = 4.0 × that feature's training std; at 1.0 × std there was almost no effect on validation data.

## Methods

| Key | Model | Role |
|---|---|---|
| `rf` | Random Forest, 300 trees, balanced class weights | pool |
| `svm` | SVM, RBF kernel, balanced class weights | pool |
| `mlp` | sklearn `MLPClassifier` (the midterm alternative, retrained) | pool |
| `nn` | **PyTorch NN 768→256→64→1, dropout 0.3, class-weighted BCE, early stopping on val-A ROC-AUC** | **new method** |

The fine-tuned CodeBERT from the midterm reads raw code, not feature vectors, so it cannot be fed degraded features.
It is shown only as the clean midterm reference.

**Controller (MAPE-K, `src/controller.py`):** *Monitor* measures, for each batch and without labels, the missing rate
and a noise signal (batch variance ÷ training variance − 1). *Analyze* maps these signals to a band (clean / low / mid / high)
using edges set on validation data. *Plan* takes argmax S(m) for that band, with the band's validation threshold.
*Execute* scores the batch and logs an event whenever the state changes. *Knowledge* stores the configuration,
the data version, the score table and the event history.

## Reproduce

```bash
# 0. the midterm project must be next to this folder (or set MOOD_MIDTERM_DIR); it provides the
#    warehouse and the cached frozen CodeBERT embeddings (midterm: python src/etl.py; python src/train_frozen_mlp.py)
pip install -r requirements.txt
python src/data.py --export        # midterm warehouse + embeddings -> data/ (+ leakage checks)
python src/experiment.py --smoke   # pipeline test, about 1 minute
python src/experiment.py           # full run on CPU -> results/metrics.json, adaptation_log.jsonl
python src/figures.py              # results/figures/*.png
python src/tests.py                # 5 mandatory checks -> results/tests.json
python demo.py                     # live replay clean -> 10% missing -> clean with adaptation events
python scripts/make_notebook.py    # executes notebooks/Endterm_Group1.ipynb
python src/derived.py               # derived numbers for the explanations
python scripts/build_report.py && python scripts/build_slides.py && python scripts/build_docs.py
python scripts/build_explanations.py   # explanation_en.md + explanation_ru.md
python scripts/check_numbers.py    # every number in the documents must come from results/
bash scripts/make_submission.sh    # submission/MoOD_Group1_Endterm.zip
```

Seed 42 is used everywhere. The large inputs (`data/*.npy`) and the fitted models (`models/`) are not in git; the steps
above regenerate them. Measured times depend on the machine (our runs: CPU only, 16 threads).
