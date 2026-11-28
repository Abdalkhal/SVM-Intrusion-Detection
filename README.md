# SVM-Based Intrusion Detection: NSL-KDD vs. CIC-IDS2017

Binary network intrusion detection (**normal vs. attack**) with Support Vector Machines on two benchmark datasets, comparing the **linear, polynomial, RBF and sigmoid kernels**. The full pipeline covers data cleaning, stratified sampling, scaling without data leakage, feature selection, hyperparameter tuning, and evaluation with metrics that a skewed class distribution cannot inflate (MCC, Kappa, ROC/AUC, recall per attack type).

> Course project for *Introduction to Artificial Intelligence*, Department of Cybersecurity Technology Engineering, Northern Technical University (4th year, Fall 2026).

## Key results

| | NSL-KDD (Lab 1) | CIC-IDS2017 (Lab 2) |
|---|---|---|
| Records | 125,973 train / 22,544 test (official split) | 2,830,743 flows → 2,520,798 after cleaning |
| Best kernel | RBF (C = 100, γ = 0.1) | RBF (C = 100, γ = 0.1) |
| Accuracy | 0.7819 | 0.9823 |
| F1 | 0.7690 | 0.9466 |
| **MCC** | **0.6243** | **0.9363** |
| AUC | 0.9468 | 0.9971 |
| FPR | 0.0274 | 0.0063 |
| Lazy baseline accuracy (always "normal") | 0.4308 | 0.8311 |

**Main finding:** the same model, with the same hyperparameters, scores MCC 0.62 on one dataset and 0.94 on the other. The difference comes from how each dataset is evaluated:
- **NSL-KDD**'s test set contains **17 attack types that never appear in training**. RBF detects 73.8% of the known attack types but only 39.5% of the new ones.
- **CIC-IDS2017** has no official split. A random 70/30 split puts flows from the same attack sessions on both sides, so the test set only checks detection of attacks the model has already seen.

An IDS should therefore never be judged on a single dataset.

## Repository structure

```
├── lab1-nsl-kdd/
│   ├── code/        lab1_svm_nslkdd.py / .ipynb, requirements.txt
│   ├── results/     metrics (.csv), confusion matrices, ROC curves, run_info.json
│   └── report/      Lab1_Report_TCM900.pdf
├── lab2-cic-ids2017/
│   ├── code/        lab2_svm_cicids2017.py / .ipynb, requirements.txt
│   ├── results/     cleaning log, selected features, metrics, recall per attack type, ...
│   └── report/      Lab2_Report_TCM900.pdf
└── assets/          project flowcharts
```

## Lab 1 — NSL-KDD
![Lab 1 pipeline](assets/lab1_project_flowchart.png)

- One-hot encoding of `protocol_type`, `service` and `flag`, `StandardScaler`, and removal of the constant feature. All three sit in a scikit-learn `Pipeline`, so they are re-fitted inside every CV fold and nothing leaks from validation or test data.
- Stratified 20,000-record training sample. A control run on the full 125,973 records changed F1 only from 0.7690 to 0.7791.
- `GridSearchCV` with 5-fold `StratifiedKFold` and `scoring="f1"`, using the prescribed grids (66 combinations, 330 fits).
- Extra analyses:
  - an RBF C/γ sweep showing underfitting and overfitting;
  - recall on seen vs. unseen attack types;
  - per-category detection.
- **Bonus:** 5-class classification (Normal, DoS, Probe, R2L, U2R), macro-F1 = 0.5524.

## Lab 2 — CIC-IDS2017 (MachineLearningCSV)
![Lab 2 pipeline](assets/lab2_pipeline.png)

**Cleaning log:**

| Step | Rows removed | Columns removed |
|---|---|---|
| ±inf / NaN | 2,867 | 0 |
| Duplicate rows | 307,078 | 0 |
| Duplicate + constant columns | 0 | 9 |

The column names were also stripped of their leading spaces.

- **Stratified sample** of 100,000 flows. It keeps the attack ratio (16.89%) and guarantees every attack type at least min(50, all its records). Without that minimum, Heartbleed (11 flows) would vanish from the sample.
- **Feature selection:** a correlation filter (|r| > 0.95) keeps 44 of 69 features. It was chosen by 5-fold CV on training data only, against PCA and SelectKBest (mutual information):

  | Method | Features | CV F1 (RBF) |
  |---|---|---|
  | Correlation filter | 44 | **0.8909** |
  | All features | 69 | 0.8754 |
  | PCA (95% variance) | 22 | 0.8345 |
  | SelectKBest (MI, k = 20) | 20 | 0.7828 |

  On the training set, the filter cut the polynomial kernel's training time by 55% (900.7 s → 403.5 s) while keeping F1 within 0.001.
- **Recall per attack type** shows the real weakness. Large DoS/DDoS classes and Heartbleed are detected almost perfectly. XSS (recall 0), web brute force, Bot and Infiltration are mostly missed: they have very few training flows and look like normal traffic at the flow level.
- **Bonus:** 6-class grouped labels, accuracy 0.9824, macro-F1 0.7477.

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (Linux/macOS: source .venv/bin/activate)
pip install -r lab1-nsl-kdd/code/requirements.txt

# Lab 1: put KDDTrain+.txt and KDDTest+.txt in lab1-nsl-kdd/data/
cd lab1-nsl-kdd/code && python lab1_svm_nslkdd.py

# Lab 2: put the 8 MachineLearningCSV files in lab2-cic-ids2017/data/
cd lab2-cic-ids2017/code && python lab2_svm_cicids2017.py
```

The datasets are **not included** because of their size and licences. Download them from the University of New Brunswick:
- **NSL-KDD:** https://www.unb.ca/cic/datasets/nsl.html
- **CIC-IDS2017** (`MachineLearningCSV.zip`): https://www.unb.ca/cic/datasets/ids-2017.html

Notes on running:
- Every random step uses `random_state=42`. Both labs were run on Windows 11 (Intel Core i5-1135G7, 12 GB RAM, Python 3.14.5) and on Linux (Python 3.13). All test-set metrics were identical; only the timings differed.
- Approximate run times are ~30 min for Lab 1 and ~45 min for Lab 2.
- Lab 2 needs about 4.5 GB of free RAM to load and clean the 2.8 million flows.
- Grid searches use the joblib threading backend, which avoids out-of-memory errors when work is spread over separate processes on Windows.

## Tech stack
Python · scikit-learn (SVC, LinearSVC, GridSearchCV, Pipeline) · pandas · NumPy · Matplotlib · Jupyter

## AI assistance
An AI assistant (Claude, Anthropic) helped draft the code and the reports, as declared in the appendix of each report. All experiments were run, checked and explained by the author.

## Author
**Abdulkhaliq Abdulrahman Ramadan**: Cybersecurity Technology Engineering, Northern Technical University
