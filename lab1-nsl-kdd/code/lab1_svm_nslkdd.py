# %% [markdown]
# # Lab 1: SVM Classification of the NSL-KDD Dataset
# **Student:** Abdulkhaliq Abdulrahman Ramadan — **ID:** TCM 900 — **Group:** B
# **Course:** Introduction to Artificial Intelligence — Northern Technical University
#
# Binary task: normal (0) vs. attack (1), attack = positive class.
# Bonus task: five-class classification (Normal, DoS, Probe, R2L, U2R).
# `random_state=42` is used everywhere for reproducibility.

# %% Imports and settings
import os, time, platform, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sklearn
from joblib import parallel_config
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score, recall_score,
                             f1_score, matthews_corrcoef, cohen_kappa_score, roc_curve,
                             roc_auc_score, ConfusionMatrixDisplay, classification_report)

RANDOM_STATE = 42
SAMPLE_SIZE = 20000                       # stratified training sample (>= 20,000 as allowed)
DATA_DIR = os.environ.get("NSLKDD_DIR", os.path.join("..", "data"))
RESULTS_DIR = os.path.join("..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 200, "font.size": 10})

print("Python", platform.python_version(), "| scikit-learn", sklearn.__version__,
      "| pandas", pd.__version__, "| NumPy", np.__version__, "| Matplotlib", matplotlib.__version__)
print("Platform:", platform.platform(), "| CPUs:", os.cpu_count())

# %% [markdown]
# ## Task 1 — Explore the data
# The files have no header row, so the 43 column names from the dataset documentation are used.

# %% Load data
COLUMNS = ["duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land",
           "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised",
           "root_shell", "su_attempted", "num_root", "num_file_creations", "num_shells",
           "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
           "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
           "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
           "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
           "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
           "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
           "label", "difficulty"]
CATEGORICAL = ["protocol_type", "service", "flag"]

train_df = pd.read_csv(os.path.join(DATA_DIR, "KDDTrain+.txt"), header=None, names=COLUMNS)
test_df = pd.read_csv(os.path.join(DATA_DIR, "KDDTest+.txt"), header=None, names=COLUMNS)
FEATURES = COLUMNS[:41]
NUMERIC = [c for c in FEATURES if c not in CATEGORICAL]
print("Train:", train_df.shape, "| Test:", test_df.shape)
print("Features:", len(FEATURES), f"({len(NUMERIC)} numeric, {len(CATEGORICAL)} categorical)")

# %% Map attack names to the four attack categories
ATTACK_CATEGORY = {
    # DoS
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS", "smurf": "DoS", "teardrop": "DoS",
    "apache2": "DoS", "mailbomb": "DoS", "processtable": "DoS", "udpstorm": "DoS", "worm": "DoS",
    # Probe
    "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe", "satan": "Probe",
    "mscan": "Probe", "saint": "Probe",
    # R2L
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L", "multihop": "R2L", "phf": "R2L",
    "spy": "R2L", "warezclient": "R2L", "warezmaster": "R2L", "named": "R2L", "sendmail": "R2L",
    "snmpgetattack": "R2L", "snmpguess": "R2L", "xlock": "R2L", "xsnoop": "R2L", "httptunnel": "R2L",
    # U2R
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R", "rootkit": "U2R",
    "ps": "U2R", "sqlattack": "U2R", "xterm": "U2R",
}
for df in (train_df, test_df):
    df["category"] = df["label"].map(lambda s: "Normal" if s == "normal" else ATTACK_CATEGORY[s])
    df["binary"] = (df["label"] != "normal").astype(int)        # 0 = normal, 1 = attack

CAT_ORDER = ["Normal", "DoS", "Probe", "R2L", "U2R"]
dist = pd.DataFrame({
    "Train count": train_df["category"].value_counts().reindex(CAT_ORDER),
    "Train %": (train_df["category"].value_counts(normalize=True) * 100).reindex(CAT_ORDER).round(2),
    "Test count": test_df["category"].value_counts().reindex(CAT_ORDER),
    "Test %": (test_df["category"].value_counts(normalize=True) * 100).reindex(CAT_ORDER).round(2),
})
binary_dist = pd.DataFrame({
    "Train count": train_df["binary"].value_counts().sort_index().values,
    "Train %": (train_df["binary"].value_counts(normalize=True).sort_index() * 100).round(2).values,
    "Test count": test_df["binary"].value_counts().sort_index().values,
    "Test %": (test_df["binary"].value_counts(normalize=True).sort_index() * 100).round(2).values,
}, index=["Normal (0)", "Attack (1)"])
print(binary_dist, "\n")
print(dist)
dist.to_csv(os.path.join(RESULTS_DIR, "class_distribution.csv"))
binary_dist.to_csv(os.path.join(RESULTS_DIR, "class_distribution_binary.csv"))

unseen = sorted(set(test_df["label"]) - set(train_df["label"]))
n_unseen = test_df["label"].isin(unseen).sum()
print(f"\n{len(unseen)} attack types appear only in the test set ({n_unseen} records):", unseen)

# %% Class distribution chart
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
x = np.arange(2); w = 0.38
axes[0].bar(x - w/2, binary_dist["Train count"], w, label="KDDTrain+", color="#2a6f97")
axes[0].bar(x + w/2, binary_dist["Test count"], w, label="KDDTest+", color="#e07a5f")
axes[0].set_xticks(x, binary_dist.index); axes[0].set_ylabel("Number of records")
axes[0].set_title("(a) Binary classes"); axes[0].legend(loc="upper right")
axes[0].set_ylim(0, binary_dist["Train count"].max() * 1.25)
x = np.arange(len(CAT_ORDER))
axes[1].bar(x - w/2, dist["Train count"], w, label="KDDTrain+", color="#2a6f97")
axes[1].bar(x + w/2, dist["Test count"], w, label="KDDTest+", color="#e07a5f")
axes[1].set_xticks(x, CAT_ORDER); axes[1].set_yscale("log"); axes[1].set_ylabel("Number of records (log scale)")
axes[1].set_title("(b) Normal and the four attack categories"); axes[1].legend()
for ax in axes:
    for c in ax.containers:
        ax.bar_label(c, fmt="%d", fontsize=7)
plt.tight_layout(); plt.savefig(os.path.join(RESULTS_DIR, "class_distribution.png")); plt.close()

# %% [markdown]
# ## Task 2 — Preprocess
# * Drop `difficulty`, map label to 0/1.
# * Stratified training sample of 20,000 records (stratified on the five categories, which also
#   keeps the normal/attack ratio).
# * One-hot encoding (`handle_unknown="ignore"`), StandardScaler on numeric features and removal
#   of constant features are placed in a scikit-learn `Pipeline`, so they are fitted on training
#   data only (and re-fitted inside every CV fold -> no data leakage).

# %% Prepare X / y and the stratified sample
X_full = train_df[FEATURES]; y_full = train_df["binary"].values
X_test = test_df[FEATURES];  y_test = test_df["binary"].values
cat_full = train_df["category"].values; cat_test = test_df["category"].values

X_train, _, y_train, _, cat_train, _ = train_test_split(
    X_full, y_full, cat_full, train_size=SAMPLE_SIZE, stratify=cat_full, random_state=RANDOM_STATE)
print("Training sample:", X_train.shape, "| attack ratio sample = %.4f, full = %.4f"
      % (y_train.mean(), y_full.mean()))
print(pd.Series(cat_train).value_counts().reindex(CAT_ORDER))

# constant features (checked on the training data only)
const_full = [c for c in NUMERIC if X_full[c].nunique() == 1]
const_sample = [c for c in NUMERIC if X_train[c].nunique() == 1]
print("Constant features in full training set:", const_full)
print("Constant features in the 20,000 sample:", const_sample)

def make_preprocessor():
    return Pipeline([
        ("encode_scale", ColumnTransformer([
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL)])),
        ("drop_constant", VarianceThreshold(threshold=0.0)),
    ])

pre = make_preprocessor().fit(X_train)
print("Features after one-hot encoding:", pre.named_steps["encode_scale"].transform(X_train.head(1)).shape[1],
      "| after removing constant features:", pre.transform(X_train.head(1)).shape[1])

def make_model(**svc_params):
    return Pipeline([("pre", make_preprocessor()), ("svm", SVC(cache_size=1000, **svc_params))])

# %% [markdown]
# ## Helper: all lecture metrics from the confusion matrix

# %% Metrics helper
def all_metrics(y_true, y_pred, scores=None):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    m = {"TP": tp, "FP": fp, "FN": fn, "TN": tn,
         "Accuracy": accuracy_score(y_true, y_pred),
         "Precision": precision_score(y_true, y_pred, zero_division=0),
         "Recall": recall_score(y_true, y_pred, zero_division=0),
         "Specificity": tn / (tn + fp),               # computed by hand (no sklearn function)
         "FPR": fp / (fp + tn),                       # computed by hand (= 1 - specificity)
         "F1": f1_score(y_true, y_pred, zero_division=0),
         "MCC": matthews_corrcoef(y_true, y_pred),
         "Kappa": cohen_kappa_score(y_true, y_pred)}
    m["AUC"] = roc_auc_score(y_true, scores) if scores is not None else np.nan
    return m

KERNELS = ["linear", "poly", "rbf", "sigmoid"]
KNAME = {"linear": "Linear", "poly": "Polynomial", "rbf": "RBF", "sigmoid": "Sigmoid"}

# %% [markdown]
# ## Task 3 — Train one SVM per kernel with default settings (timed)

# %% Default models
default_rows = []
for k in KERNELS:
    model = make_model(kernel=k)
    t0 = time.perf_counter(); model.fit(X_train, y_train); t_train = time.perf_counter() - t0
    t0 = time.perf_counter(); y_pred = model.predict(X_test); t_pred = time.perf_counter() - t0
    scores = model.decision_function(X_test)
    row = {"Kernel": KNAME[k], "Training time (s)": t_train, "Prediction time (s)": t_pred,
           "Support vectors": int(model.named_steps["svm"].n_support_.sum())}
    row.update(all_metrics(y_test, y_pred, scores))
    default_rows.append(row)
    print(f"{KNAME[k]:<10} train {t_train:7.2f}s  predict {t_pred:6.2f}s  "
          f"acc {row['Accuracy']:.4f}  F1 {row['F1']:.4f}  MCC {row['MCC']:.4f}")
default_df = pd.DataFrame(default_rows)
default_df.round(4).to_csv(os.path.join(RESULTS_DIR, "metrics_default_kernels.csv"), index=False)

# %% [markdown]
# ## Task 4 — Hyperparameter tuning (GridSearchCV, 5-fold StratifiedKFold, scoring="f1")

# %% Grid search
PARAM_GRIDS = {
    "linear":  {"svm__C": [0.01, 0.1, 1, 10, 100]},
    "poly":    {"svm__C": [0.1, 1, 10], "svm__degree": [2, 3, 4], "svm__gamma": ["scale", 0.01, 0.1]},
    "rbf":     {"svm__C": [0.1, 1, 10, 100], "svm__gamma": ["scale", 0.001, 0.01, 0.1]},
    "sigmoid": {"svm__C": [0.1, 1, 10], "svm__gamma": ["scale", 0.001, 0.01], "svm__coef0": [0, 1]},
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
searches, best_rows = {}, []
for k in KERNELS:
    gs = GridSearchCV(make_model(kernel=k), PARAM_GRIDS[k], scoring="f1", cv=cv, n_jobs=-1,
                      refit=True, return_train_score=True)
    t0 = time.perf_counter()
    with parallel_config(backend="threading"):   # threads: works on Windows/Linux, same results
        gs.fit(X_train, y_train)
    t_search = time.perf_counter() - t0
    searches[k] = gs
    bp = gs.best_params_
    best_rows.append({"Kernel": KNAME[k], "C": bp["svm__C"],
                      "gamma": bp.get("svm__gamma", "-"), "degree": bp.get("svm__degree", "-"),
                      "coef0": bp.get("svm__coef0", "-"), "Mean CV F1": gs.best_score_,
                      "Std CV F1": gs.cv_results_["std_test_score"][gs.best_index_],
                      "Grid size": len(gs.cv_results_["params"]), "Search time (s)": t_search})
    pd.DataFrame(gs.cv_results_).to_csv(os.path.join(RESULTS_DIR, f"cv_results_{k}.csv"), index=False)
    print(f"{KNAME[k]:<10} best {bp}  mean CV F1 = {gs.best_score_:.4f}  ({t_search:.1f}s)")
best_df = pd.DataFrame(best_rows)
best_df.round(4).to_csv(os.path.join(RESULTS_DIR, "best_params.csv"), index=False)

# %% [markdown]
# ## Task 5 — Evaluate the tuned models on the full KDDTest+ set

# %% Re-fit tuned models (timed) and evaluate
tuned, metric_rows, cost_rows, roc_data = {}, [], [], {}
for k in KERNELS:
    params = {p.replace("svm__", ""): v for p, v in searches[k].best_params_.items()}
    model = make_model(kernel=k, **params)
    t0 = time.perf_counter(); model.fit(X_train, y_train); t_train = time.perf_counter() - t0
    t0 = time.perf_counter(); y_pred = model.predict(X_test); t_pred = time.perf_counter() - t0
    scores = model.decision_function(X_test)            # continuous scores for ROC / AUC
    tuned[k] = (model, y_pred, scores)
    row = {"Kernel": KNAME[k]}; row.update(all_metrics(y_test, y_pred, scores))
    metric_rows.append(row)
    cost_rows.append({"Kernel": KNAME[k], "Training records used": len(X_train),
                      "Training time (s)": t_train, "Prediction time on KDDTest+ (s)": t_pred,
                      "Number of support vectors": int(model.named_steps["svm"].n_support_.sum())})
    roc_data[k] = roc_curve(y_test, scores)

# confusion matrix figures (one per kernel)
for k in KERNELS:
    _, y_pred, _ = tuned[k]
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ConfusionMatrixDisplay(cm, display_labels=["Normal (0)", "Attack (1)"]).plot(
        ax=ax, cmap="Blues", values_format="d", colorbar=False)
    tn, fp, fn, tp = cm.ravel()
    ax.set_title(f"{KNAME[k]} kernel\nTN={tn}  FP={fp}  FN={fn}  TP={tp}", fontsize=10)
    plt.tight_layout(); plt.savefig(os.path.join(RESULTS_DIR, f"confusion_matrix_{k}.png")); plt.close()

# %% [markdown]
# ## Task 6 — Lazy baseline: DummyClassifier(strategy="most_frequent")

# %% Lazy IDS
lazy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
y_lazy = lazy.predict(X_test)
print("Lazy IDS always predicts:", np.unique(y_lazy))
lazy_scores = lazy.predict_proba(X_test)[:, 1]          # constant score -> AUC = 0.5
row = {"Kernel": "Lazy baseline"}; row.update(all_metrics(y_test, y_lazy, lazy_scores))
metric_rows.append(row)

metrics_df = pd.DataFrame(metric_rows)
metrics_df.round(4).to_csv(os.path.join(RESULTS_DIR, "metrics_all_kernels.csv"), index=False)
cost_df = pd.DataFrame(cost_rows)
cost_df.round(4).to_csv(os.path.join(RESULTS_DIR, "computational_cost.csv"), index=False)
pd.set_option("display.width", 200)
print(metrics_df.round(4).to_string(index=False))
print(cost_df.round(4).to_string(index=False))

# %% ROC curves of all four kernels in one figure
fig, ax = plt.subplots(figsize=(6, 5.4))
colors = {"linear": "#2a6f97", "poly": "#e07a5f", "rbf": "#3d9970", "sigmoid": "#8e6bbf"}
for k in KERNELS:
    fpr, tpr, _ = roc_data[k]
    auc = metrics_df.loc[metrics_df.Kernel == KNAME[k], "AUC"].values[0]
    ax.plot(fpr, tpr, color=colors[k], lw=1.8, label=f"{KNAME[k]} (AUC = {auc:.4f})")
ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random guess (AUC = 0.5)")
ax.set_xlabel("False positive rate (1 - specificity)"); ax.set_ylabel("True positive rate (recall)")
ax.set_title("ROC curves of the tuned SVMs on KDDTest+"); ax.legend(loc="lower right")
ax.set_xlim(0, 1); ax.set_ylim(0, 1.01); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(os.path.join(RESULTS_DIR, "roc_all_kernels.png")); plt.close()

# %% [markdown]
# ## Supporting analysis for the discussion questions

# %% Q4: seen vs. unseen attack types (best kernel = highest MCC)
best_k = KERNELS[int(np.argmax(metrics_df.iloc[:4]["MCC"].values))]
_, y_pred_best, _ = tuned[best_k]
is_unseen = test_df["label"].isin(unseen).values
rows = []
for name, mask in [("Attack types seen in training", (y_test == 1) & ~is_unseen),
                   ("Attack types unseen in training", (y_test == 1) & is_unseen)]:
    rows.append({"Group": name, "Records": int(mask.sum()),
                 "Detected (recall)": y_pred_best[mask].mean()})
for kname in KERNELS:
    _, yp, _ = tuned[kname]
    for grp, mask in [("seen", (y_test == 1) & ~is_unseen), ("unseen", (y_test == 1) & is_unseen)]:
        rows.append({"Group": f"{KNAME[kname]} recall on {grp} attacks", "Records": int(mask.sum()),
                     "Detected (recall)": yp[mask].mean()})
seen_df = pd.DataFrame(rows)
seen_df.round(4).to_csv(os.path.join(RESULTS_DIR, "recall_seen_vs_unseen.csv"), index=False)
print(seen_df.round(4).to_string(index=False))

# share of test records predicted as "attack" in each category, for every tuned kernel
# (for Normal this is the false positive rate, for the attack categories it is the recall)
percat = pd.DataFrame({KNAME[k]: pd.Series(tuned[k][1]).groupby(cat_test).mean().reindex(CAT_ORDER)
                       for k in KERNELS})
percat.index = [c + (" (FPR)" if c == "Normal" else " (recall)") for c in CAT_ORDER]
percat.round(4).to_csv(os.path.join(RESULTS_DIR, "per_category_detection.csv"))
print(percat.round(4))

# %% Q3: effect of C and gamma on the RBF boundary (train vs. test F1, support vectors)
rbf_rows = []
for C in [0.1, 1, 10, 100]:
    for g in [0.001, 0.01, 0.1, 1]:
        m = make_model(kernel="rbf", C=C, gamma=g).fit(X_train, y_train)
        rbf_rows.append({"C": C, "gamma": g,
                         "Train F1": f1_score(y_train, m.predict(X_train)),
                         "Test F1": f1_score(y_test, m.predict(X_test)),
                         "Support vectors": int(m.named_steps["svm"].n_support_.sum())})
rbf_df = pd.DataFrame(rbf_rows)
rbf_df.round(4).to_csv(os.path.join(RESULTS_DIR, "rbf_C_gamma_effect.csv"), index=False)
print(rbf_df.round(4).to_string(index=False))

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
for ax, col, cmap in zip(axes, ["Train F1", "Test F1", "Support vectors"], ["Blues", "Greens", "Oranges"]):
    piv = rbf_df.pivot(index="C", columns="gamma", values=col)
    im = ax.imshow(piv.values, cmap=cmap, aspect="auto")
    ax.set_xticks(range(piv.shape[1]), piv.columns); ax.set_yticks(range(piv.shape[0]), piv.index)
    ax.set_xlabel("gamma"); ax.set_ylabel("C"); ax.set_title(col)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            dark = v > piv.values.min() + 0.6 * (piv.values.max() - piv.values.min())
            ax.text(j, i, f"{v:.3f}" if col != "Support vectors" else f"{int(v)}",
                    ha="center", va="center", fontsize=8, color="white" if dark else "black")
plt.tight_layout(); plt.savefig(os.path.join(RESULTS_DIR, "rbf_C_gamma_effect.png")); plt.close()

# %% Sampling check: tuned best kernel trained on the full 125,973 records
params = {p.replace("svm__", ""): v for p, v in searches[best_k].best_params_.items()}
m_full = make_model(kernel=best_k, **params)
t0 = time.perf_counter(); m_full.fit(X_full, y_full); t_full = time.perf_counter() - t0
yp_full = m_full.predict(X_test)
full_row = {"Kernel": KNAME[best_k] + " (full 125,973 records)"}
full_row.update(all_metrics(y_test, yp_full, m_full.decision_function(X_test)))
full_row["Training time (s)"] = t_full
sample_row = metrics_df.loc[metrics_df.Kernel == KNAME[best_k]].iloc[0].to_dict()
sample_row["Kernel"] = KNAME[best_k] + " (20,000 sample)"
sample_row["Training time (s)"] = cost_df.loc[cost_df.Kernel == KNAME[best_k], "Training time (s)"].values[0]
sampling_df = pd.DataFrame([sample_row, full_row])
sampling_df.round(4).to_csv(os.path.join(RESULTS_DIR, "sampling_check.csv"), index=False)
print(sampling_df.round(4).to_string(index=False))

# %% [markdown]
# ## Bonus — Five-class classification (Normal, DoS, Probe, R2L, U2R)
# RBF SVM (one-vs-one inside SVC), tuned with 5-fold StratifiedKFold and scoring="f1_macro".
# `class_weight` is included in the grid to handle the strong class imbalance (U2R, R2L).

# %% Bonus grid search
grid5 = {"svm__C": [1, 10, 100], "svm__gamma": ["scale", 0.01, 0.1],
         "svm__class_weight": [None, "balanced"]}
gs5 = GridSearchCV(make_model(kernel="rbf"), grid5, scoring="f1_macro", cv=cv, n_jobs=-1)
t0 = time.perf_counter()
with parallel_config(backend="threading"):
    gs5.fit(X_train, cat_train)
t5 = time.perf_counter() - t0
print("Bonus best params:", gs5.best_params_, "| mean CV macro-F1 = %.4f (%.1fs)" % (gs5.best_score_, t5))
y5 = gs5.predict(X_test)
rep = classification_report(cat_test, y5, labels=CAT_ORDER, output_dict=True, zero_division=0)
bonus_df = pd.DataFrame(rep).T.loc[CAT_ORDER + ["macro avg", "weighted avg"],
                                   ["precision", "recall", "f1-score", "support"]]
bonus_df.loc["accuracy"] = [np.nan, np.nan, accuracy_score(cat_test, y5), len(cat_test)]
bonus_df.round(4).to_csv(os.path.join(RESULTS_DIR, "bonus_5class_metrics.csv"))
pd.DataFrame([{"C": gs5.best_params_["svm__C"], "gamma": gs5.best_params_["svm__gamma"],
               "class_weight": str(gs5.best_params_["svm__class_weight"]),
               "Mean CV macro-F1": gs5.best_score_}]).round(4).to_csv(
    os.path.join(RESULTS_DIR, "bonus_best_params.csv"), index=False)
print(bonus_df.round(4))

cm5 = confusion_matrix(cat_test, y5, labels=CAT_ORDER)
fig, ax = plt.subplots(figsize=(5.6, 4.8))
ConfusionMatrixDisplay(cm5, display_labels=CAT_ORDER).plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
ax.set_title("Five-class RBF SVM on KDDTest+")
plt.tight_layout(); plt.savefig(os.path.join(RESULTS_DIR, "bonus_confusion_matrix_5class.png")); plt.close()

# %% Save run information
info = {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
        "pandas": pd.__version__, "numpy": np.__version__, "matplotlib": matplotlib.__version__,
        "platform": platform.platform(), "cpu_count": os.cpu_count(),
        "sample_size": SAMPLE_SIZE, "random_state": RANDOM_STATE, "best_binary_kernel": best_k,
        "unseen_attack_types": unseen, "unseen_attack_records": int(n_unseen),
        "constant_features_full": const_full, "constant_features_sample": const_sample}
with open(os.path.join(RESULTS_DIR, "run_info.json"), "w") as f:
    json.dump(info, f, indent=2)
print("Done. All results are in", os.path.abspath(RESULTS_DIR))
