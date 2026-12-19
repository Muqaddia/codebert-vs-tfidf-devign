# Is It Worth the Joules? CodeBERT vs. TF-IDF for C Vulnerability Detection

**Accuracy, inference energy and cross-project generalization of CodeBERT vs. TF-IDF for C vulnerability detection on Devign.**

Course project for AI-601 Advanced Artificial Intelligence (MS Software Engineering, International Islamic University Islamabad).
Author: Muqaddis Saqib (017963/MSSE/SP26).

This repository holds the code for a controlled comparison of a fine-tuned **CodeBERT** model against cheap baselines (majority class, simple hand-crafted features, and **TF-IDF + logistic regression**) for function-level vulnerability detection in C. Besides accuracy, it audits the data for duplicate and same-commit **leakage** and measures **inference energy** with [CodeCarbon](https://github.com/mlco2/codecarbon).

> **Read this first.** Because of a free-GPU time limit, the reported CodeBERT results come from a **reduced-budget, single-seed** run (5,000 training functions, 256-token inputs, 500 test functions). They do not describe a fully trained CodeBERT. See [Limitations](#limitations).

## Research questions

| | Question |
|---|---|
| RQ1 | Does a fine-tuned CodeBERT detect vulnerable C functions better than TF-IDF + logistic regression, a simple-feature model and a majority-class baseline (precision, recall, F1)? |
| RQ2 | How much inference energy (joules per 1,000 predictions) does each model use under the same hardware and measurement protocol? |
| RQ3 | Is any CodeBERT gain worth its extra energy, judged by a decision rule fixed in advance? |
| RQ4 | Does the comparison hold when models are trained on one project and tested on the other? (Answered for the baselines only; CodeBERT was not run on these splits.) |

## Main results (reduced budget, 500-function test sample)

| Model | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|
| B0 Majority class | 0.000 | 0.000 | 0.000 | 0.544 |
| B1 Simple features | 0.630 | 0.298 | 0.405 | 0.600 |
| B2 TF-IDF + LR | 0.564 | 0.601 | 0.582 | 0.606 |
| CodeBERT (seed 42) | 0.718 | 0.123 | 0.210 | 0.578 |

| Model and device | Energy, J per 1,000 predictions (raw, estimated) |
|---|---|
| TF-IDF + LR, CPU | 26.8 ± 3.5 |
| CodeBERT, CPU | 23,127 ± 992 |
| CodeBERT, GPU | 374.8 ± 18.6 (not comparable with the CPU rows) |

- CodeBERT did not beat TF-IDF in this setting (ΔF1 = −0.372) and used roughly 860 times more estimated CPU energy, so by the decision rule it was **not worth its energy here**.
- 217 of the 500 test functions share a commit with training functions. Removing such functions from training lowered the F1 of TF-IDF from 0.582 to 0.416.
- Idle-corrected CPU energy for CodeBERT is negative (below the noise floor), so conclusions rest on raw values. All energy figures are CodeCarbon **estimates**.

Full tables, confidence intervals and the error analysis are in the paper.

## Repository contents

| Path | Description |
|---|---|
| `AI601_A2_pipeline.ipynb` | The whole pipeline: data audit, leakage control, baselines, CodeBERT fine-tuning, statistics, energy measurement, error analysis. |
| `README.md` | This file. |
| `results/` | Created by the notebook (see [Outputs](#outputs)). |
| `data_C_Devign_test.csv` | **Not included.** The Devign CSV you supply (see [Dataset](#dataset)). |

## Dataset

**Devign** ([Zhou et al., 2019](https://arxiv.org/abs/1909.03496)) as released in **CodeXGLUE** defect detection ([Lu et al., 2021](https://github.com/microsoft/CodeXGLUE)): 27,318 C functions from QEMU and FFmpeg, 14,858 not vulnerable (54.4%) and 12,460 vulnerable (45.6%).

Expected CSV columns: `id`, `func`, `target` (1 = vulnerable, 0 = not vulnerable), `project`, `commit_id`.

- The CodeXGLUE data are released under the Computational Use of Data Agreement (**C-UDA**). The underlying projects keep their own licences, so raw functions are **not redistributed** here.
- Optional: put the official CodeXGLUE `train.jsonl`, `valid.jsonl` and `test.jsonl` in one folder and set `OFFICIAL_DIR` in the notebook. Without them the notebook uses a stratified random 80/10/10 split of the CSV (seed 42), which matches the official sizes but **not** the official ids, and prints a warning.

## Method in brief

1. **Split.** 80/10/10 stratified random split (21,854 / 2,732 / 2,732). Reported runs train on a stratified sample of 5,000 training functions, tune on the full validation set, and test on one fixed stratified 500-function sample.
2. **Leakage audit.** Exact duplicates (hash after removing comments and whitespace), near duplicates (MinHash, 64 permutations, 16 bands, Jaccard ≥ 0.9 on token 3-grams) and same-`commit_id` overlap. A leakage-controlled training set removes overlapping training functions and the notebook checks that no overlap remains.
3. **Baselines.** B0 majority class; B1 logistic regression on hand-crafted code statistics; B2 TF-IDF + logistic regression tuned on the validation set.
4. **CodeBERT.** `microsoft/codebert-base` (about 125M parameters), fine-tuned end to end; best epoch chosen by validation F1.
5. **Statistics.** 95% bootstrap intervals (10,000 resamples), exact McNemar test, paired bootstrap interval for ΔF1.
6. **Energy.** CodeCarbon, inference only, idle correction, warm-up pass discarded, repeated runs; GPU results reported separately from CPU.
7. **Decision rule (fixed before testing).** CodeBERT is "better" only if mean ΔF1 ≥ 0.03 with an interval excluding 0, and "worth its energy" only if the extra inference energy per additional true positive is at most 3,600 J.

## How to run (Google Colab)

1. Open the notebook in Colab and set **Runtime → Change runtime type → GPU (T4)**.
2. Upload `data_C_Devign_test.csv` (and optionally the official `jsonl` files; set `OFFICIAL_DIR`).
3. Run the cells top to bottom. The first cell installs: `codecarbon`, `transformers`, `scikit-learn`, `scipy`, `pandas` (PyTorch is preinstalled on Colab).
4. To run in stages, first set `RUN_CODEBERT = False` and `RUN_ENERGY = False` (audit and baselines only, a few minutes), then switch them on.
5. The last cells print the numbers used in the paper tables and write them to `results/results_summary.txt`.

**Time.** With the full protocol, CodeBERT fine-tuning on a free T4 takes roughly 20 minutes per epoch on the full training set, and the energy section takes tens of minutes. The reduced settings below finish in about 20–30 minutes.

### Settings used for the reported results

The notebook defaults follow the full protocol in the paper. The reported run used these overrides:

```python
TRAIN_N = 5000                  # stratified training sample; also trains B1 and B2
VAL_N = None                    # full validation set (2,732)
TEST_N = 500                    # fixed stratified test sample, seed 42
MAX_LEN = 256                   # CodeBERT input length (default 512)
SEEDS = [42]                    # one run (default [42, 43, 44])
RUN_CODEBERT_CONTROLLED = False # no CodeBERT run on the leakage-controlled set
EPOCHS = 2                      # [confirm against your config cell]
CPU_ENERGY_N = 50               # [confirm]
ENERGY_RUNS = 3
ENERGY_MIN_SECONDS = 10         # [confirm]
IDLE_SECONDS = 10               # [confirm]
SAMPLE_SECS = 2                 # [confirm]
```

## Outputs

Written to `results/` by the notebook:

| File | Content |
|---|---|
| `results_summary.txt` | Tables 1 to 7 of the paper, decision rule, data audit. |
| `audit.json` | Duplicate, near-duplicate and same-commit counts; leakage-controlled training size. |
| `match_report.json` | Which split source was used (official files or random split). |
| `b2_tuning_log.json` | Validation F1 for every TF-IDF configuration tried. |
| `energy.json` | Raw and idle-corrected energy per run, idle power, hardware and library versions. |
| `test_predictions.csv`, `error_analysis.txt` | Optional last cell: per-function predictions and error breakdown by length, project and shared-commit status. |
| `codebert_official_seed42.pt` | Fine-tuned checkpoint (about 500 MB). Do not commit it to git. |

## Reproducibility notes

- Seeds: data splits and test sample use seed 42; CodeBERT uses seed 42 (one run).
- Library versions are recorded in `results/energy.json`.
- Results depend on the Colab hardware. Absolute joule values will not transfer to other machines.

## Limitations

- One seed, so no standard deviation for CodeBERT.
- Small samples: 5,000 training functions, 500 test functions (95% interval on accuracy about ±4.4 points).
- CodeBERT inputs were cut at 256 tokens (67.8% of test functions truncated) and CodeBERT was trained for a short time, so it is probably under-trained.
- Random split instead of the official CodeXGLUE ids, so results are not directly comparable with the published 62.08% accuracy.
- CodeBERT was not run on the leakage-controlled, commit-grouped or cross-project splits.
- Energy figures are CodeCarbon estimates from three short runs on shared cloud hardware.
- Only two C projects (QEMU, FFmpeg); Devign labels are partly inaccurate.

## Responsible use

The models only classify existing functions. At the accuracy found here, a detector should **support human review, not replace it**; false negatives are the main risk. Do not use these models to find or exploit vulnerabilities in systems you do not own or have permission to test.

## AI assistance

A generative AI assistant (Claude, Anthropic) was used to help write the pipeline code, draft and restructure text, suggest references and check reference details. The full AI-use disclosure is submitted with the course paper.

## Citation

Saqib, Muqaddis. *Is It Worth the Joules? Accuracy, Inference Energy and Cross-Project Generalization of CodeBERT vs. TF-IDF for C Vulnerability Detection on Devign.* AI-601 course paper, International Islamic University Islamabad, 2026.

## Licence

Code: MIT (planned; add a `LICENSE` file before publishing). Data: CodeXGLUE release under C-UDA; the underlying projects keep their own licences.

Repository link: *[https://github.com/Muqaddia/codebert-vs-tfidf-devign.git](https://github.com/Muqaddia/codebert-vs-tfidf-devign.git)*
