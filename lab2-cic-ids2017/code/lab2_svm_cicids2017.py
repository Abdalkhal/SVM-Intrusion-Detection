# %% [markdown]
# # Lab 2: SVM Classification of the CIC-IDS2017 Dataset
# **Student:** Abdulkhaliq Abdulrahman Ramadan — **ID:** TCM 900 — **Group:** B
# **Course:** Introduction to Artificial Intelligence — Northern Technical University
#
# Binary task: BENIGN (0) vs. attack (1), attack = positive class.
# Bonus task: six grouped classes (BENIGN, DoS/DDoS, PortScan, Brute Force, Web Attack, Bot/Other).
# `random_state=42` is used everywhere for reproducibility.

# %% Imports and settings
import os, glob, time, platform, json
from functools import partial
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sklearn
from joblib import parallel_config
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.svm import SVC, LinearSVC
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score, recall_score,
                             f1_score, matthews_corrcoef, cohen_kappa_score, roc_curve,
                             roc_auc_score, ConfusionMatrixDisplay, classification_report)

RANDOM_STATE = 42
SAMPLE_SIZE = 100_000          # stratified sample of the cleaned data
TUNE_SIZE = 20_000             # stratified subset of the training set used for GridSearchCV
MIN_PER_TYPE = 50              # every attack type keeps at least min(50, all its records) in the sample
CORR_THRESHOLD = 0.95          # correlation filter threshold
DATA_DIR = os.environ.get("CICIDS_DIR", os.path.join("..", "data"))
RESULTS_DIR = os.path.join("..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 200, "font.size": 10})

print("Python", platform.python_version(), "| scikit-learn", sklearn.__version__,
      "| pandas", pd.__version__, "| NumPy", np.__version__, "| Matplotlib", matplotlib.__version__)
print("Platform:", platform.platform(), "| CPUs:", os.cpu_count())

# %% [markdown]
# ## Task 1 — Load and explore
# All 8 MachineLearningCSV files are combined into one DataFrame with a `source_file` column.

# %% Load the 8 CSV files
files = sorted(glob.glob(os.path.join(DATA_DIR, "**", "*.csv"), recursive=True))   # data/ or a sub-folder of it
assert len(files) == 8, f"Expected the 8 MachineLearningCSV files in {DATA_DIR}, found {len(files)}"
FILE_NAMES = [os.path.basename(f) for f in files]
parts = []
for f in files:
    # the web-attack labels contain an invalid byte -> decode it as the replacement character
    part = pd.read_csv(f, encoding="utf-8", encoding_errors="replace", low_memory=False)
    part["source_file"] = pd.Categorical([os.path.basename(f)] * len(part), categories=FILE_NAMES)
    lab = [c for c in part.columns if c.strip() == "Label"][0]
    part[lab] = part[lab].str.replace("\ufffd", "-", regex=False).astype("category")   # "Web Attack ? XSS" -> "Web Attack - XSS"
    parts.append(part)
    print(f"{os.path.basename(f):<62} {len(part):>9,} records")
n_raw_rows = sum(len(p) for p in parts)
n_raw_cols = parts[0].shape[1]
print(f"\nTotal: {n_raw_rows:,} records, {n_raw_cols} columns (incl. source_file)")

# %% Label counts (table + log-scale bar chart)
LABEL_COL = [c for c in parts[0].columns if c.strip() == "Label"][0]
label_counts = pd.concat([p[LABEL_COL].astype(str) for p in parts]).value_counts().rename("Records").to_frame()
label_counts["Percent"] = (label_counts["Records"] / n_raw_rows * 100).round(4)
label_counts.index.name = "Label"
label_counts.to_csv(os.path.join(RESULTS_DIR, "label_counts_raw.csv"))
print(label_counts)

fig, ax = plt.subplots(figsize=(10, 4.8))
colors = ["#2a6f97" if l == "BENIGN" else "#e07a5f" for l in label_counts.index]
bars = ax.bar(label_counts.index, label_counts["Records"], color=colors)
ax.set_yscale("log"); ax.set_ylabel("Number of records (log scale)")
ax.set_title("CIC-IDS2017 (MachineLearningCSV): records per label, before cleaning")
ax.bar_label(bars, labels=[f"{v:,}" for v in label_counts["Records"]], fontsize=7, rotation=90, padding=2)
ax.set_ylim(1, label_counts["Records"].max() * 30)
plt.xticks(rotation=45, ha="right"); plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "label_distribution.png")); plt.close()

# %% [markdown]
# ## Task 2 — Clean
# Strip column names, remove ±inf / NaN rows, duplicate rows, the duplicated column and constant columns.

# %% Cleaning with a log
# (to save memory, steps 1-2 are applied file by file before the files are combined; both steps act on
#  single rows or column names, so the result is the same as applying them to the combined data)
n_feat_cols = n_raw_cols - 1                                   # all columns except source_file
log = [{"Step": "Original data", "Rows removed": 0, "Columns removed": 0,
        "Rows left": n_raw_rows, "Columns left": n_feat_cols}]

# 1) strip leading/trailing spaces from the column names (" Label" -> "Label")
n_spaces = sum(c != c.strip() for c in parts[0].columns)
for p in parts:
    p.columns = p.columns.str.strip()
print("Column names that started or ended with a space:", n_spaces)

# 2) infinite and missing values: replace ±inf by NaN, then drop every row that contains NaN
n_inf = 0
for i, p in enumerate(parts):
    num_cols = p.select_dtypes("number").columns
    vals = p[num_cols].to_numpy(dtype=float)
    is_inf = np.isinf(vals)
    n_inf += int(is_inf.any(axis=1).sum())
    bad = is_inf.any(axis=1) | np.isnan(vals).any(axis=1) | p.drop(columns=num_cols).isna().any(axis=1).to_numpy()
    parts[i] = p.loc[~bad]
    del vals, is_inf, bad
df = pd.concat(parts, ignore_index=True)
del parts
df["source_file"] = df["source_file"].astype("category")
log.append({"Step": "Infinite and missing values", "Rows removed": n_raw_rows - len(df),
            "Columns removed": 0, "Rows left": len(df), "Columns left": n_feat_cols})
print(f"Rows with ±inf: {n_inf:,} | rows with inf or NaN removed: {n_raw_rows - len(df):,}")

def add_log(step, rows_before, cols_before):
    log.append({"Step": step, "Rows removed": rows_before - len(df),
                "Columns removed": cols_before - (df.shape[1] - 1),
                "Rows left": len(df), "Columns left": df.shape[1] - 1})

# 3) duplicate rows (all feature columns + Label; the source file name is not part of the record)
r0, c0 = len(df), df.shape[1] - 1
dup = df.duplicated(subset=[c for c in df.columns if c != "source_file"])
df = df.loc[~dup.to_numpy()].reset_index(drop=True)
del dup
add_log("Duplicate rows", r0, c0)

# 4) duplicated column + constant columns
r0, c0 = len(df), df.shape[1] - 1
dup_col_identical = bool((df["Fwd Header Length"] == df["Fwd Header Length.1"]).all())
df = df.drop(columns=["Fwd Header Length.1"])
FEATURES = [c for c in df.columns if c not in ("Label", "source_file")]
CONSTANT = [c for c in FEATURES if df[c].nunique() == 1]
df = df.drop(columns=CONSTANT)
FEATURES = [c for c in FEATURES if c not in CONSTANT]
add_log("Duplicate and constant columns", r0, c0)
print("'Fwd Header Length.1' identical to 'Fwd Header Length':", dup_col_identical)
print("Constant columns removed:", CONSTANT)

cleaning_log = pd.DataFrame(log)          # "Columns" = the 78 features + Label (source_file not counted)
cleaning_log.to_csv(os.path.join(RESULTS_DIR, "cleaning_log.csv"), index=False)
print(cleaning_log.to_string(index=False))
print("Features left:", len(FEATURES))

label_counts_clean = df["Label"].value_counts().rename("Records").to_frame()
label_counts_clean.index.name = "Label"
label_counts_clean["Percent"] = (label_counts_clean["Records"] / len(df) * 100).round(4)
label_counts_clean.to_csv(os.path.join(RESULTS_DIR, "label_counts_clean.csv"))

# %% [markdown]
# ## Task 3 — Sample and split
# * Label -> 0 (BENIGN) / 1 (attack).
# * Stratified sample of 100,000 records: the number of attack records keeps the BENIGN-to-attack
#   ratio of the cleaned data; the attack records are allocated to the attack types in proportion
#   to their size, but every type keeps at least min(50, all its records) so that rare types
#   (Heartbleed, Infiltration, SQL Injection) are not lost.
# * 70/30 stratified train/test split (stratified on the attack type, which also stratifies y).
# * StandardScaler fitted on the training set only.

# %% Stratified sample of 100,000 records
df["Label"] = df["Label"].astype(str)
df["y"] = (df["Label"] != "BENIGN").astype(int)
attack_ratio = df["y"].mean()
n_attack = int(round(SAMPLE_SIZE * attack_ratio))
n_benign = SAMPLE_SIZE - n_attack
counts = df.loc[df.y == 1, "Label"].value_counts()
alloc = (counts / counts.sum() * n_attack).round().astype(int)
alloc = np.maximum(alloc, np.minimum(counts, MIN_PER_TYPE))           # minimum per attack type
alloc[alloc.idxmax()] -= alloc.sum() - n_attack                       # keep the exact attack total
rng_state = RANDOM_STATE
pieces = [df[df.Label == "BENIGN"].sample(n_benign, random_state=rng_state)]
for lab, n in alloc.items():
    pieces.append(df[df.Label == lab].sample(int(n), random_state=rng_state))
sample = pd.concat(pieces).sample(frac=1, random_state=rng_state).reset_index(drop=True)
del pieces

sample_table = pd.DataFrame({"Cleaned data": df["Label"].value_counts(),
                             "Sample": sample["Label"].value_counts()}).fillna(0).astype(int)
sample_table = sample_table.sort_values("Cleaned data", ascending=False)
sample_table.index.name = "Label"
sample_table.to_csv(os.path.join(RESULTS_DIR, "sample_composition.csv"))
print(sample_table)
print(f"Attack ratio: cleaned = {attack_ratio:.4f}, sample = {sample['y'].mean():.4f}")
assert set(sample["Label"]) == set(df["Label"]), "an attack type is missing from the sample"
print("Every label of the cleaned data appears in the sample:", set(sample["Label"]) == set(df["Label"]))
n_clean_rows = len(df)
del df

# %% 70/30 stratified split + scaling (fitted on the training set only)
X = sample[FEATURES]; y = sample["y"].values; labels = sample["Label"].values
X_train, X_test, y_train, y_test, lab_train, lab_test = train_test_split(
    X, y, labels, test_size=0.30, stratify=labels, random_state=RANDOM_STATE)
print("Train:", X_train.shape, "attack ratio %.4f" % y_train.mean(),
      "| Test:", X_test.shape, "attack ratio %.4f" % y_test.mean())
scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train)
X_test_s = scaler.transform(X_test)

# %% [markdown]
# ## Task 4 — Feature selection: correlation filter (|r| > 0.95), fitted on the training set only
# The three methods allowed by the lab are first compared with 5-fold CV on a stratified 20,000-record
# subset of the training set (default RBF SVC and LinearSVC); the test set is not used for this choice.

# %% Compare the three allowed methods (training data only)
from sklearn.decomposition import PCA
from sklearn.model_selection import cross_val_score
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
idx_tune, _ = train_test_split(np.arange(len(y_train)), train_size=TUNE_SIZE, stratify=lab_train,
                               random_state=RANDOM_STATE)

def correlation_filter(X_df, threshold=0.95):
    """Drop the later feature of every pair whose absolute Pearson correlation is above the threshold."""
    corr = X_df.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    dropped = {c: upper.index[upper[c] > threshold][0] for c in upper.columns if (upper[c] > threshold).any()}
    kept = [c for c in X_df.columns if c not in dropped]
    return kept, dropped

X_train_df = pd.DataFrame(X_train_s, columns=FEATURES)
kept_corr, _ = correlation_filter(X_train_df, threshold=CORR_THRESHOLD)
pca_tmp = PCA(n_components=0.95, random_state=RANDOM_STATE).fit(X_train_s)
mi_tmp = SelectKBest(partial(mutual_info_classif, random_state=RANDOM_STATE), k=20).fit(X_train_s, y_train)
variants = {"No selection (all features)": X_train_s,
            "Correlation filter (|r| > 0.95)": X_train_df[kept_corr].to_numpy(),
            "PCA (95% of variance)": pca_tmp.transform(X_train_s),
            "SelectKBest, mutual information (k = 20)": mi_tmp.transform(X_train_s)}
fs_cmp = []
for name, Xv in variants.items():
    row = {"Method": name, "Features": Xv.shape[1]}
    for clf_name, clf in [("RBF SVC (default)", SVC(kernel="rbf", cache_size=1000)),
                          ("LinearSVC (default)", LinearSVC(dual="auto", max_iter=20000, random_state=RANDOM_STATE))]:
        with parallel_config(backend="threading"):
            row[f"CV F1 {clf_name}"] = cross_val_score(clf, Xv[idx_tune], y_train[idx_tune], cv=cv,
                                                       scoring="f1", n_jobs=-1).mean()
    fs_cmp.append(row)
    print(f"{name:<42} {row['Features']:>3} features  " +
          "  ".join(f"{c}: {v:.4f}" for c, v in row.items() if c.startswith("CV")), flush=True)
fs_cmp = pd.DataFrame(fs_cmp)
fs_cmp.round(4).to_csv(os.path.join(RESULTS_DIR, "feature_selection_comparison.csv"), index=False)
del pca_tmp, mi_tmp, variants

# %% Apply the chosen method: correlation filter fitted on the training set
t0 = time.perf_counter()
SELECTED, DROPPED = correlation_filter(X_train_df, threshold=CORR_THRESHOLD)
t_select = time.perf_counter() - t0
sel_idx = [FEATURES.index(c) for c in SELECTED]
with open(os.path.join(RESULTS_DIR, "selected_features.txt"), "w") as f:
    f.write(f"Correlation filter (|Pearson r| > 0.95), fitted on the scaled training set ({len(X_train):,} records).\n")
    f.write(f"{len(FEATURES)} features -> {len(SELECTED)} kept, {len(DROPPED)} removed.\n\nKept features:\n")
    for i, c in enumerate(SELECTED, 1):
        f.write(f"{i:2d}. {c}\n")
    f.write("\nRemoved features (correlated with):\n")
    for c, partner in DROPPED.items():
        f.write(f"- {c}  (|r| > 0.95 with {partner})\n")
print(f"Kept {len(SELECTED)} of {len(FEATURES)} features ({t_select:.2f}s):", SELECTED)
X_train_k = X_train_s[:, sel_idx]
X_test_k = X_test_s[:, sel_idx]

# %% [markdown]
# ## Helper: all lecture metrics

# %% Metrics helper
def all_metrics(y_true, y_pred, scores=None):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    m = {"TP": tp, "FP": fp, "FN": fn, "TN": tn,
         "Accuracy": accuracy_score(y_true, y_pred),
         "Precision": precision_score(y_true, y_pred, zero_division=0),
         "Recall": recall_score(y_true, y_pred, zero_division=0),
         "Specificity": tn / (tn + fp),               # computed by hand
         "FPR": fp / (fp + tn),                       # computed by hand (= 1 - specificity)
         "F1": f1_score(y_true, y_pred, zero_division=0),
         "MCC": matthews_corrcoef(y_true, y_pred),
         "Kappa": cohen_kappa_score(y_true, y_pred)}
    m["AUC"] = roc_auc_score(y_true, scores) if scores is not None else np.nan
    return m

KERNELS = ["linear", "poly", "rbf", "sigmoid"]

def make_svm(kernel, **params):
    """Linear kernel: LinearSVC (allowed by the lab; SVC(kernel="linear") did not finish the grid in
    reasonable time on 20,000 records). Other kernels: SVC with the given kernel."""
    if kernel == "linear":
        return LinearSVC(dual="auto", max_iter=20000, random_state=RANDOM_STATE, **params)
    return SVC(kernel=kernel, cache_size=1000, **params)

def n_sv(model):
    return int(model.n_support_.sum()) if hasattr(model, "n_support_") else "-"   # LinearSVC has no support-vector list
KNAME = {"linear": "Linear", "poly": "Polynomial", "rbf": "RBF", "sigmoid": "Sigmoid"}

# %% [markdown]
# ## Task 5 — Train and tune the four kernels
# GridSearchCV (5-fold StratifiedKFold, scoring="f1") on a stratified 20,000-record subset of the
# training set (the same subset as in Task 4); the best model of each kernel is then re-trained on the
# whole training set (70,000 records).

# %% Tuning subset
X_tune, y_tune, lab_tune = X_train_k[idx_tune], y_train[idx_tune], lab_train[idx_tune]
print("Tuning subset:", X_tune.shape, "attack ratio %.4f" % y_tune.mean())

# %% Grid search
PARAM_GRIDS = {
    "linear":  {"C": [0.01, 0.1, 1, 10, 100]},
    "poly":    {"C": [0.1, 1, 10], "degree": [2, 3, 4], "gamma": ["scale", 0.01, 0.1]},
    "rbf":     {"C": [0.1, 1, 10, 100], "gamma": ["scale", 0.001, 0.01, 0.1]},
    "sigmoid": {"C": [0.1, 1, 10], "gamma": ["scale", 0.001, 0.01], "coef0": [0, 1]},
}
searches, best_rows = {}, []
for k in KERNELS:
    gs = GridSearchCV(make_svm(k), PARAM_GRIDS[k], scoring="f1", cv=cv, n_jobs=-1)
    t0 = time.perf_counter()
    with parallel_config(backend="threading"):        # threads: works on Windows and Linux, same results
        gs.fit(X_tune, y_tune)
    t_search = time.perf_counter() - t0
    searches[k] = gs
    bp = gs.best_params_
    best_rows.append({"Kernel": KNAME[k], "C": bp["C"], "gamma": bp.get("gamma", "-"),
                      "degree": bp.get("degree", "-"), "coef0": bp.get("coef0", "-"),
                      "Mean CV F1": gs.best_score_,
                      "Std CV F1": gs.cv_results_["std_test_score"][gs.best_index_],
                      "Grid size": len(gs.cv_results_["params"]), "Search time (s)": t_search})
    pd.DataFrame(gs.cv_results_).to_csv(os.path.join(RESULTS_DIR, f"cv_results_{k}.csv"), index=False)
    print(f"{KNAME[k]:<10} best {bp}  mean CV F1 = {gs.best_score_:.4f}  ({t_search:.1f}s)", flush=True)
best_df = pd.DataFrame(best_rows)
best_df.round(4).to_csv(os.path.join(RESULTS_DIR, "best_params.csv"), index=False)

# %% Re-train the tuned models on the full training set (timed)
tuned, cost_rows = {}, []
for k in KERNELS:
    model = make_svm(k, **searches[k].best_params_)
    t0 = time.perf_counter(); model.fit(X_train_k, y_train); t_train = time.perf_counter() - t0
    t0 = time.perf_counter(); y_pred = model.predict(X_test_k); t_pred = time.perf_counter() - t0
    scores = model.decision_function(X_test_k)
    tuned[k] = (model, y_pred, scores)
    cost_rows.append({"Kernel": KNAME[k], "Training records": len(X_train_k), "Features": X_train_k.shape[1],
                      "Training time (s)": t_train, "Prediction time on test set (s)": t_pred,
                      "Number of support vectors": n_sv(model)})
    print(f"{KNAME[k]:<10} train {t_train:7.2f}s  predict {t_pred:6.2f}s  SVs {n_sv(model)}", flush=True)
cost_df = pd.DataFrame(cost_rows)
cost_df.round(4).to_csv(os.path.join(RESULTS_DIR, "computational_cost.csv"), index=False)

# %% [markdown]
# ## Task 6 — Evaluate on the test set (30,000 records)

# %% Metrics, confusion matrices, ROC
metric_rows, roc_data = [], {}
for k in KERNELS:
    _, y_pred, scores = tuned[k]
    row = {"Kernel": KNAME[k]}; row.update(all_metrics(y_test, y_pred, scores)); metric_rows.append(row)
    roc_data[k] = roc_curve(y_test, scores)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ConfusionMatrixDisplay(cm, display_labels=["BENIGN (0)", "Attack (1)"]).plot(
        ax=ax, cmap="Blues", values_format="d", colorbar=False)
    tn, fp, fn, tp = cm.ravel()
    ax.set_title(f"{KNAME[k]} kernel\nTN={tn}  FP={fp}  FN={fn}  TP={tp}", fontsize=10)
    plt.tight_layout(); plt.savefig(os.path.join(RESULTS_DIR, f"confusion_matrix_{k}.png")); plt.close()

# %% [markdown]
# ## Task 7 — Lazy baseline: DummyClassifier(strategy="most_frequent") -> always BENIGN

# %% Lazy baseline
lazy = DummyClassifier(strategy="most_frequent").fit(X_train_k, y_train)
y_lazy = lazy.predict(X_test_k)
print("Lazy IDS always predicts:", np.unique(y_lazy))
row = {"Kernel": "Lazy baseline"}; row.update(all_metrics(y_test, y_lazy, lazy.predict_proba(X_test_k)[:, 1]))
metric_rows.append(row)
metrics_df = pd.DataFrame(metric_rows)
metrics_df.round(4).to_csv(os.path.join(RESULTS_DIR, "metrics_all_kernels.csv"), index=False)
pd.set_option("display.width", 220)
print(metrics_df.round(4).to_string(index=False))

# %% ROC curves (all four kernels + diagonal)
fig, ax = plt.subplots(figsize=(6, 5.4))
colors = {"linear": "#2a6f97", "poly": "#e07a5f", "rbf": "#3d9970", "sigmoid": "#8e6bbf"}
for k in KERNELS:
    fpr, tpr, _ = roc_data[k]
    auc = metrics_df.loc[metrics_df.Kernel == KNAME[k], "AUC"].values[0]
    ax.plot(fpr, tpr, color=colors[k], lw=1.8, label=f"{KNAME[k]} (AUC = {auc:.4f})")
ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random guess (AUC = 0.5)")
ax.set_xlabel("False positive rate (1 - specificity)"); ax.set_ylabel("True positive rate (recall)")
ax.set_title("ROC curves of the tuned SVMs (CIC-IDS2017 test set)"); ax.legend(loc="lower right")
ax.set_xlim(0, 1); ax.set_ylim(0, 1.01); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(os.path.join(RESULTS_DIR, "roc_all_kernels.png")); plt.close()

# %% Recall per attack type
attack_types = sample_table.index[sample_table.index != "BENIGN"]
rows = []
for lab in attack_types:
    mask = lab_test == lab
    r = {"Attack type": lab, "Records in test set": int(mask.sum())}
    for k in KERNELS:
        r[KNAME[k]] = tuned[k][1][mask].mean() if mask.sum() else np.nan
    rows.append(r)
recall_type = pd.DataFrame(rows)
recall_type.round(4).to_csv(os.path.join(RESULTS_DIR, "recall_per_attack_type.csv"), index=False)
print(recall_type.round(4).to_string(index=False))

# %% Effect of feature selection (Q3): the tuned models re-trained on all features
fs_rows = []
for k in KERNELS:
    m_all = make_svm(k, **searches[k].best_params_)
    t0 = time.perf_counter(); m_all.fit(X_train_s, y_train); t_train = time.perf_counter() - t0
    t0 = time.perf_counter(); yp = m_all.predict(X_test_s); t_pred = time.perf_counter() - t0
    m = all_metrics(y_test, yp, m_all.decision_function(X_test_s))
    m_sel = metrics_df.loc[metrics_df.Kernel == KNAME[k]].iloc[0]
    c_sel = cost_df.loc[cost_df.Kernel == KNAME[k]].iloc[0]
    for feats, mm, tt, pp in [(len(FEATURES), m, t_train, t_pred),
                              (len(SELECTED), m_sel, c_sel["Training time (s)"], c_sel["Prediction time on test set (s)"])]:
        fs_rows.append({"Kernel": KNAME[k], "Features": feats, "Training time (s)": tt,
                        "Prediction time (s)": pp, "F1": mm["F1"], "MCC": mm["MCC"], "AUC": mm["AUC"]})
    print(f"{KNAME[k]:<10} all {len(FEATURES)} features: train {t_train:.2f}s  F1 {m['F1']:.4f}  MCC {m['MCC']:.4f}", flush=True)
fs_df = pd.DataFrame(fs_rows)
fs_df.round(4).to_csv(os.path.join(RESULTS_DIR, "feature_selection_effect.csv"), index=False)

# %% Comparison with Lab 1 (best NSL-KDD kernel, values from Lab 1 results/metrics_all_kernels.csv)
LAB1_BEST = {"Dataset": "NSL-KDD (Lab 1)", "Best kernel": "RBF (C=100, gamma=0.1)",
             "Accuracy": 0.7819, "F1": 0.7690, "MCC": 0.6243, "Kappa": 0.5785, "AUC": 0.9468}
best_k = KERNELS[int(np.argmax(metrics_df.iloc[:4]["MCC"].values))]
bp = searches[best_k].best_params_
b = metrics_df.loc[metrics_df.Kernel == KNAME[best_k]].iloc[0]
lab2_best = {"Dataset": "CIC-IDS2017 (Lab 2)",
             "Best kernel": f"{KNAME[best_k]} (" + ", ".join(f"{p}={v}" for p, v in bp.items()) + ")",
             "Accuracy": b.Accuracy, "F1": b.F1, "MCC": b.MCC, "Kappa": b.Kappa, "AUC": b.AUC}
compare_df = pd.DataFrame([LAB1_BEST, lab2_best])
compare_df.round(4).to_csv(os.path.join(RESULTS_DIR, "comparison_lab1_lab2.csv"), index=False)
print(compare_df.round(4).to_string(index=False))

# %% [markdown]
# ## Bonus — Multi-class classification with grouped labels
# BENIGN, DoS/DDoS, PortScan, Brute Force, Web Attack, Bot/Other. RBF SVM (one-vs-one),
# tuned with 5-fold StratifiedKFold and scoring="f1_macro" on the same 20,000-record tuning subset.

# %% Bonus
GROUP = {"BENIGN": "BENIGN", "DoS Hulk": "DoS/DDoS", "DDoS": "DoS/DDoS", "DoS GoldenEye": "DoS/DDoS",
         "DoS slowloris": "DoS/DDoS", "DoS Slowhttptest": "DoS/DDoS", "PortScan": "PortScan",
         "FTP-Patator": "Brute Force", "SSH-Patator": "Brute Force",
         "Web Attack - Brute Force": "Web Attack", "Web Attack - XSS": "Web Attack",
         "Web Attack - Sql Injection": "Web Attack",
         "Bot": "Bot/Other", "Infiltration": "Bot/Other", "Heartbleed": "Bot/Other"}
GROUP_ORDER = ["BENIGN", "DoS/DDoS", "PortScan", "Brute Force", "Web Attack", "Bot/Other"]
g_tune = pd.Series(lab_tune).map(GROUP).values
g_train = pd.Series(lab_train).map(GROUP).values
g_test = pd.Series(lab_test).map(GROUP).values
grid6 = {"C": [1, 10, 100], "gamma": ["scale", 0.01, 0.1], "class_weight": [None, "balanced"]}
gs6 = GridSearchCV(SVC(kernel="rbf", cache_size=1000), grid6, scoring="f1_macro", cv=cv, n_jobs=-1)
t0 = time.perf_counter()
with parallel_config(backend="threading"):
    gs6.fit(X_tune, g_tune)
t6 = time.perf_counter() - t0
print("Bonus best params:", gs6.best_params_, "| mean CV macro-F1 = %.4f (%.1fs)" % (gs6.best_score_, t6))
m6 = SVC(kernel="rbf", cache_size=1000, **gs6.best_params_).fit(X_train_k, g_train)
y6 = m6.predict(X_test_k)
rep = classification_report(g_test, y6, labels=GROUP_ORDER, output_dict=True, zero_division=0)
bonus_df = pd.DataFrame(rep).T.loc[GROUP_ORDER + ["macro avg", "weighted avg"],
                                   ["precision", "recall", "f1-score", "support"]]
bonus_df.loc["accuracy"] = [np.nan, np.nan, accuracy_score(g_test, y6), len(g_test)]
bonus_df.round(4).to_csv(os.path.join(RESULTS_DIR, "bonus_multiclass_metrics.csv"))
pd.DataFrame([{"C": gs6.best_params_["C"], "gamma": gs6.best_params_["gamma"],
               "class_weight": str(gs6.best_params_["class_weight"]),
               "Mean CV macro-F1": gs6.best_score_}]).round(4).to_csv(
    os.path.join(RESULTS_DIR, "bonus_best_params.csv"), index=False)
print(bonus_df.round(4))
cm6 = confusion_matrix(g_test, y6, labels=GROUP_ORDER)
fig, ax = plt.subplots(figsize=(6.4, 5.4))
ConfusionMatrixDisplay(cm6, display_labels=GROUP_ORDER).plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
plt.xticks(rotation=30, ha="right"); ax.set_title("Six-class RBF SVM (CIC-IDS2017 test set)")
plt.tight_layout(); plt.savefig(os.path.join(RESULTS_DIR, "bonus_confusion_matrix_multiclass.png")); plt.close()

# %% Save run information
info = {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
        "pandas": pd.__version__, "numpy": np.__version__, "matplotlib": matplotlib.__version__,
        "platform": platform.platform(), "cpu_count": os.cpu_count(), "random_state": RANDOM_STATE,
        "raw_records": n_raw_rows, "clean_records": n_clean_rows, "sample_size": SAMPLE_SIZE,
        "tune_size": TUNE_SIZE, "n_selected_features": len(SELECTED), "dropped_features": DROPPED, "n_features_after_cleaning": len(FEATURES),
        "constant_columns": CONSTANT, "dup_column_identical": dup_col_identical,
        "column_names_with_spaces": int(n_spaces), "rows_with_inf": n_inf,
        "attack_ratio_clean": attack_ratio, "selected_features": SELECTED,
        "selection_time_s": t_select, "best_binary_kernel": best_k}
with open(os.path.join(RESULTS_DIR, "run_info.json"), "w") as f:
    json.dump(info, f, indent=2)
print("Done. All results are in", os.path.abspath(RESULTS_DIR))
