# MFV-GDN: An Immune-Inspired Graph-Deep Neural Network Framework for Intrusion Detection

This repository contains the **MFV-GDN** implementation for three benchmark intrusion-detection datasets: **CICIoT2023**, **NSL-KDD** and **UNSW-NB15**.

MFV-GDN combines Harris Hawks Optimization (HHO), WGAN-GP, a GCN–GAT–GCN graph model, the Multi-Constrained Fuzzy V-Detector Negative Selection Algorithm (MFV-NSA), the Clonal Selection Algorithm (CSA) and a CNN–BiLSTM–Multi-Head Attention (MHA) classifier in one leakage-controlled pipeline. It performs binary attack detection and multiclass attack classification.

## Contents

1. [Notebooks](#1-notebooks)
2. [Pipeline](#2-pipeline)
3. [Installation](#3-installation)
4. [Quick start](#4-quick-start)
5. [Datasets](#5-datasets)
6. [Experiments](#6-experiments)
7. [Runtime options](#7-runtime-options)
8. [Default settings](#8-default-settings)
9. [Outputs](#9-outputs)
10. [Metric definitions](#10-metric-definitions)
11. [Leakage control](#11-leakage-control)
12. [Reproducibility](#12-reproducibility)
13. [License and disclaimer](#13-license-and-disclaimer)

---

## 1. Notebooks

| Dataset | Notebook | Classes | Evaluation split |
|---|---|---:|---|
| CICIoT2023 | `MFV_GDN_CICIoT2023.ipynb` | 8 | Group-aware 80/20 split (no official split exists) |
| NSL-KDD | `MFV_GDN_NSL_KDD.ipynb` | 5 | Official training and test files |
| UNSW-NB15 | `MFV_GDN_UNSW_NB15.ipynb` | 10 | Official training and test files |

The three notebooks share the same model, settings and experiments. Only data loading, labels, the split and the graph node definitions differ.

---

## 2. Pipeline

```text
Raw dataset
   ↓
Split first + exact and near-duplicate control
   ↓
Training-only preprocessing (imputation, scaling, encoding)
   ↓
HHO feature selection
   ↓
WGAN-GP minority-class oversampling (training rows only)
   ↓
┌───────────────┬───────────────┬───────────────┐
│    MFV-NSA    │  GCN–GAT–GCN  │      CSA      │   cross-fitted (out-of-fold)
│  14 features  │  32 features  │  class probs  │
└───────────────┴───────────────┴───────────────┘
   ↓
Shared embedding (selected features + the three branches)
   ↓
CNN–BiLSTM–MHA
   ↓
Calibrated decision fusion with optional rejection of uncertain attacks
   ↓
Binary and multiclass predictions
```

---

## 3. Installation

A CUDA-capable GPU is strongly recommended for the full experiments.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

pip install numpy pandas scipy scikit-learn matplotlib joblib
pip install torch tensorflow xgboost lightgbm
pip install jupyterlab pyarrow
```

`pyarrow` is needed only for Parquet input. The GCN and GAT layers are written directly in PyTorch, so PyTorch Geometric is not required.

---

## 4. Quick start

Set `MFV_DATA_DIR` for the dataset you want to run, then open its notebook and run all cells from top to bottom.

```bash
# CICIoT2023
export MFV_DATA_DIR="/path/to/CICIoT2023"
jupyter lab MFV_GDN_CICIoT2023.ipynb

# NSL-KDD
export MFV_DATA_DIR="/path/to/NSL_KDD"
jupyter lab MFV_GDN_NSL_KDD.ipynb

# UNSW-NB15
export MFV_DATA_DIR="/path/to/UNSW_NB15"
jupyter lab MFV_GDN_UNSW_NB15.ipynb
```

**Try fast debug mode first.** It uses few rows and epochs to check that everything runs:

```bash
export MFV_FAST_DEBUG=1
```

Debug output goes to a separate `FAST_DEBUG_not_results/` folder and must not be reported. Unset the variable or set it to `0` for real experiments.

**Interrupted runs can continue.** Every expensive step is saved in `cache/`. After an interruption, choose *Run All* again and finished steps are loaded from disk. Changing a hyperparameter or the data creates new cache files. If you edit the code itself, delete `cache/` first.

---

## 5. Datasets

The datasets are not included in this repository. Download them from their official sources and respect their terms of use.

### 5.1 CICIoT2023

The notebook searches `MFV_DATA_DIR` recursively for files whose names start with `part-`. If there are none, it reads any CSV or Parquet files it finds.

| ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| **Class** | Benign | DDoS | DoS | Recon | Web-Based | Brute Force | Spoofing | Mirai |

- **Sampling:** at most 57,000 benign rows and 33,000 rows per attack class are sampled at random by default. Change this with `MFV_BENIGN_CAP` and `MFV_ATTACK_CAP`; `0` keeps every row.
- **Split:** exact and near-duplicate rows are joined into groups. Each group goes entirely to the development partition (80%) or the locked test partition (20%).
- **Graph nodes:** protocol = active flags among `IPv` and `LLC`; service = active flag among `HTTP`, `HTTPS`, `DNS` and `Telnet`.

### 5.2 NSL-KDD

Place one training file and one test file in the folder, for example `kdd_train.csv` and `kdd_test.csv`, or `KDDTrain+.txt` and `KDDTest+.txt`. Files with or without a header row are supported. The label column must contain attack names; versions with only `normal`/`anomaly` labels cannot be used for multiclass classification.

| ID | Class | Attack names |
|---:|---|---|
| 0 | Normal | normal |
| 1 | DoS | back, land, neptune, pod, smurf, teardrop, apache2, udpstorm, processtable, mailbomb, worm |
| 2 | Probe | satan, ipsweep, nmap, portsweep, mscan, saint |
| 3 | R2L | guess_passwd, ftp_write, imap, phf, multihop, warezmaster, warezclient, spy, xlock, xsnoop, snmpguess, snmpgetattack, httptunnel, sendmail, named |
| 4 | U2R | buffer_overflow, loadmodule, rootkit, perl, sqlattack, xterm, ps |

- **Ignored files:** the 20% training subset and the KDDTest-21 subset.
- **Dropped column:** the difficulty score, because it is not a traffic feature.
- **Graph nodes:** `protocol_type` and `service`.

### 5.3 UNSW-NB15

Place `UNSW_NB15_training-set.csv` and `UNSW_NB15_testing-set.csv` in the folder. The multiclass target is `attack_cat`.

| ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| **Class** | Normal | Analysis | Backdoor | DoS | Exploits | Fuzzers | Generic | Reconnaissance | Shellcode | Worms |

- **Swapped names:** in some copies of the dataset the two file names are exchanged. The larger file is always used for training, and the notebook prints a message when it swaps them.
- **Graph nodes:** `proto` and `service`.

### 5.4 Official test files

For NSL-KDD and UNSW-NB15 the official test file is kept unchanged. Training rows that match a test row, exactly or nearly, are removed before any model is fitted.

If the file search picks the wrong file, name the files directly:

```bash
export MFV_TRAIN_FILE="/path/to/train.csv"
export MFV_TEST_FILE="/path/to/test.csv"
```

---

## 6. Experiments

| Experiment | What it reports |
|---|---|
| Feature-selection comparison | HHO against random, variance and L1 selection with the same number of features |
| Graph analysis | Graph statistics, graph-representation ablation, topology ablation, edge-budget ablation, training attack graph |
| Fuzzy anomaly score analysis | Self-distance, fuzzy membership and fused score; detector gaps; fusion-rule comparison |
| Feature statistics | Flow-level and packet-level comparison of normal and attack traffic |
| Nested five-fold cross-validation | Every adaptive component is refitted in each outer fold |
| Adversarial robustness | Label poisoning, FGSM, PGD and graph tampering |
| Extended threat scenarios | Duplicate injection, WGAN-GP contamination, adaptive probing, output tampering, model extraction, membership inference |
| Leave-one-attack-family-out | Detection of attack families removed from training, with and without rejection |
| Classifier comparison | CNN–BiLSTM–MHA against MLP, Random Forest, Decision Tree, XGBoost, LightGBM, Bagging, AdaBoost, Gradient Boosting, Stacking, Hard Voting and Soft Voting (mean ± SD over five runs) |
| Class-wise performance | One-vs-rest accuracy, precision and recall per class; confusion matrix |
| Component ablation | Contribution of HHO, WGAN-GP, MFV-NSA, GCN–GAT and CSA |
| Comparison with recent methods | Published values from other studies next to the results of the current run |

In the classifier comparison, each alternative replaces only the CNN–BiLSTM–MHA block. It receives the same embedding and the same decision layer.

IP-address, port and temporal graph variants are shown as N/A, because the files used here do not contain those fields.

---

## 7. Runtime options

All options are environment variables. Set them before starting Jupyter.

### Paths

| Variable | Meaning |
|---|---|
| `MFV_DATA_DIR` | Dataset folder |
| `MFV_OUTPUT_DIR` | Output folder (default: next to the dataset folder) |
| `MFV_TRAIN_FILE`, `MFV_TEST_FILE` | Explicit files (NSL-KDD and UNSW-NB15 only) |

### Experiment switches

`1` runs the experiment and `0` skips it. All are on by default.

| Variable | Experiment |
|---|---|
| `MFV_RUN_CROSS_VALIDATION` | Nested five-fold cross-validation |
| `MFV_RUN_ADVERSARIAL` | Adversarial robustness |
| `MFV_RUN_EXTENDED_THREATS` | Extended threat scenarios |
| `MFV_RUN_FAMILY_HOLDOUT` | Leave-one-attack-family-out |
| `MFV_RUN_BASELINES` | Machine-learning classifiers in the comparison |

### Size and speed

| Variable | Default | Meaning |
|---|---:|---|
| `MFV_FAST_DEBUG` | 0 | Quick pipeline check |
| `MFV_BENIGN_CAP` | 57000 | Maximum benign rows (CICIoT2023) |
| `MFV_NORMAL_CAP` | 0 | Maximum normal training rows (NSL-KDD, UNSW-NB15) |
| `MFV_ATTACK_CAP` | 33000 / 0 | Maximum rows per attack class (CICIoT2023 / the other two, training only) |
| `MFV_MAX_FILES` | 0 | Maximum number of part files (CICIoT2023) |
| `MFV_HHO_MAX_ROWS` | 12000 | Rows used by the HHO fitness function |
| `MFV_WGAN_STEPS_PER_EPOCH` | 5 | Generator updates per WGAN-GP epoch |
| `MFV_CNN_BATCH` | 128 | CNN–BiLSTM–MHA batch size |
| `MFV_BASELINE_MAX_ROWS` | 100000 | Training rows for the machine-learning classifiers |

For caps and file limits, `0` means no limit.

---

## 8. Default settings

| Component | Settings |
|---|---|
| HHO | α = 0.95; 20 hawks; 25 iterations; Random Forest fitness with 100 trees |
| WGAN-GP | Noise 64; 300 epochs; learning rate 2e-4; gradient penalty 10; batch 128; 5 critic updates |
| GCN–GAT–GCN | Hidden 64; output 32; 4 heads; dropout 0.30; up to 60 epochs; learning rate 1e-3; 4,000-edge budget |
| MFV-NSA | Self-set 8,000; 600 detectors; radius 0.15–5.0; boundary percentile 95; γ = 6; β = 0.30; weights 0.60/0.40; 10 nearest detectors |
| CSA | 15 memory cells per class; 8 clones; 12 generations; mutation rate 0.25 |
| CNN–BiLSTM–MHA | Conv1D 64 → 32; BiLSTM 64; 4 heads with key size 16; dense 128 → 64; dropout 0.25/0.35/0.25; Adam, 1e-3; up to 80 epochs with early stopping |
| Evaluation | 5 outer folds; 5 inner cross-fitting folds; 5 repeated runs |

---

## 9. Outputs

```text
<OUTPUT_DIR>/
├── index.csv                  list of all generated tables and figures
├── tables/
│   ├── Table_<name>.csv
│   ├── Table_<name>.tex       LaTeX (booktabs)
│   └── all_tables.tex
├── figures/
│   ├── Figure_<name>.png      300 DPI
│   └── Figure_<name>.pdf      vector
└── cache/                     saved intermediate results
```

Default output folders: `MFV_GDN_CICIoT2023_outputs`, `MFV_GDN_NSL_KDD_outputs` and `MFV_GDN_UNSW_NB15_outputs`.

Main result tables:

| File | Content |
|---|---|
| `Table_cross_validation_binary`, `Table_cross_validation_multiclass` | Nested cross-validation |
| `Table_binary_accuracy_precision`, `Table_binary_adr_fpr_tnr` | Binary classifier comparison |
| `Table_multiclass_accuracy_precision`, `Table_multiclass_adr_fpr_tnr` | Multiclass classifier comparison |
| `Table_classwise_performance` | Results per class |
| `Table_ablation_binary`, `Table_ablation_multiclass`, `Table_ablation_nsa_controls`, `Table_ablation_component_gains` | Component ablation |
| `Table_adversarial_robustness`, `Table_extended_threats`, `Table_family_holdout` | Robustness and unseen attacks |
| `Table_graph_statistics`, `Table_graph_representation_ablation`, `Table_graph_topology_ablation`, `Table_edge_budget_ablation` | Graph analysis |
| `Table_wgan_audit` | Novelty of the synthetic samples |

Figures: `training_convergence`, `attack_graph`, `fuzzy_scores`, `fusion_rules`, `adversarial_robustness` and `confusion_matrix`.

---

## 10. Metric definitions

- **ADR** (attack detection rate) is recall. In multiclass tables it is the macro average of the class recalls.
- **Multiclass precision, FPR and TNR** are macro averages of the one-vs-rest values.
- **Class accuracy** is one-vs-rest, so its average differs from overall multiclass accuracy.
- **ASR** (attack success rate) is the share of attacks detected in the clean run that are classified as benign under attack.
- **With rejection** (family hold-out): rejected known flows are left out of the macro-F1 and do not count as false alarms. The strict macro-F1 column counts them as errors.

---

## 11. Leakage control

- The data are split before any statistic or model is fitted.
- No duplicate or near-duplicate signature appears on both sides of the final split; the notebook stops if one does.
- Preprocessing, HHO, WGAN-GP, MFV-NSA, the graph model and CSA are fitted on training rows only.
- MFV-NSA, graph and CSA features of training rows come from models that did not see those rows.
- Validation and test flows never enter the graph. They only look up the embeddings of their protocol and service nodes.
- Calibration, fusion weights and thresholds are chosen on the validation partition.
- Validation and test sets are never oversampled.

---

## 12. Reproducibility

All notebooks use `SEED = 42` for splitting, sampling and model initialisation. Multi-threaded and GPU training can still cause small differences between runs, so report the mean ± SD values where they are given. The first table of each notebook records the hardware and package versions.

Suggested repository layout:

```text
MFV-GDN/
├── README.md
├── MFV_GDN_CICIoT2023.ipynb
├── MFV_GDN_NSL_KDD.ipynb
└── MFV_GDN_UNSW_NB15.ipynb
```

Keep the datasets and output folders outside the repository, or add them to `.gitignore`.

---

## 13. License and disclaimer

No software license has been selected yet. Add a `LICENSE` file before public release. Dataset licenses are separate and must also be respected.

This repository is provided for academic and research purposes. Results depend on the data preparation, hardware, software versions and random state, so reproduce them from the code rather than assuming previously reported values.
