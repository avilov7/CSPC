import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
                             confusion_matrix, accuracy_score,
                             precision_score, recall_score, f1_score)
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.inspection import permutation_importance

os.makedirs("results", exist_ok=True)

# ---- hyperparameters chosen after reading the sweeps (change here, rerun) ----
K_CHOSEN = 7
DEPTH_CHOSEN = 5
THRESHOLD = 0.9
# -------------------------------------------------------------------------------

# ---- A2: clean and look
df = pd.read_csv("data/concrete.csv")
print("rows before:", len(df))
print("duplicates:", df.duplicated().sum())
print("missing:\n", df.isna().sum())

df = df.drop_duplicates().reset_index(drop=True)
print("rows after:", len(df))

X = df.drop(columns="strength")
y = df["strength"]

print(df.describe().T.round(2))

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].scatter(df["cement"], df["strength"], s=8)
ax[0].set_xlabel("cement (kg/m3)"); ax[0].set_ylabel("strength (MPa)")
ax[1].scatter(df["age"], df["strength"], s=8)
ax[1].set_xlabel("age (days)"); ax[1].set_ylabel("strength (MPa)")
fig.tight_layout()
fig.savefig("results/A2_strength_vs_cement_age.png", dpi=130)

# ---- A3: split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
print("train:", X_train.shape, "test:", X_test.shape)

# ---- A4: linear regression
def rmse(a, b):
    return np.sqrt(mean_squared_error(a, b))

def adj_r2(r2, n, p):
    return 1 - (1 - r2) * (n - 1) / (n - p - 1)

lin = LinearRegression()
lin.fit(X_train, y_train)

print("intercept:", lin.intercept_)
for name, c in zip(X.columns, lin.coef_):
    print(f"  {name:13s} {c:+.4f}")

pred_tr = lin.predict(X_train)
pred_te = lin.predict(X_test)
n, p = X_train.shape
r2_tr = r2_score(y_train, pred_tr)

print("train RMSE :", rmse(y_train, pred_tr))
print("test RMSE  :", rmse(y_test, pred_te))
print("test MAE   :", mean_absolute_error(y_test, pred_te))
print("train R2   :", r2_tr)
print("train adjR2:", adj_r2(r2_tr, n, p))
print("test R2    :", r2_score(y_test, pred_te))

res = y_test - pred_te
fig, ax = plt.subplots(figsize=(6, 4))
ax.scatter(X_test["age"], res, s=10)
ax.axhline(0, color="k", lw=1)
ax.set_xscale("log")
ax.set_xlabel("age (days, log scale)")
ax.set_ylabel("residual = true - predicted (MPa)")
fig.tight_layout()
fig.savefig("results/A4_residuals_vs_age.png", dpi=130)

# ---- A5: polynomial regression
rows = []
for d in [1, 2, 3, 4]:
    poly = make_pipeline(PolynomialFeatures(degree=d, include_bias=False),
                         StandardScaler(),
                         LinearRegression())
    poly.fit(X_train, y_train)
    p_feat = poly[0].n_output_features_
    a = poly.predict(X_train)
    b = poly.predict(X_test)
    r2a = r2_score(y_train, a)
    rows.append({"degree": d, "p": p_feat,
                 "train_RMSE": rmse(y_train, a),
                 "test_RMSE": rmse(y_test, b),
                 "train_R2": r2a,
                 "train_adjR2": adj_r2(r2a, n, p_feat),
                 "test_R2": r2_score(y_test, b)})
tab_poly = pd.DataFrame(rows)
print(tab_poly.round(3).to_string(index=False))
tab_poly.to_csv("results/A5_polynomial.csv", index=False)

# ---- A6: classification (strength >= 40 MPa)
y_class = (df["strength"] >= 40).astype(int)
print(y_class.value_counts(normalize=True))

Xc_train, Xc_test, c_train, c_test = train_test_split(
    X, y_class, test_size=0.2, random_state=42, stratify=y_class)

Ks = [1, 3, 5, 7, 15, 25, 51, 101]
rows = []
for K in Ks:
    m = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=K))
    m.fit(Xc_train, c_train)
    rows.append({"K": K,
                 "train_acc": m.score(Xc_train, c_train),
                 "test_acc": m.score(Xc_test, c_test)})
tab_knn = pd.DataFrame(rows)
print(tab_knn.round(3).to_string(index=False))
tab_knn.to_csv("results/A6_knn_sweep.csv", index=False)

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(tab_knn.K, tab_knn.train_acc, "o-", label="train")
ax.plot(tab_knn.K, tab_knn.test_acc, "s-", label="test")
ax.set_xscale("log")
ax.set_xlabel("K (log scale)"); ax.set_ylabel("accuracy"); ax.legend()
fig.tight_layout()
fig.savefig("results/A6_knn_sweep.png", dpi=130)

# ---- A6 (continued): scaler or not, five splits
knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=K_CHOSEN))
knn.fit(Xc_train, c_train)
knn_raw = KNeighborsClassifier(n_neighbors=K_CHOSEN).fit(Xc_train, c_train)
print("WITH scaler   :", knn.score(Xc_test, c_test))
print("WITHOUT scaler:", knn_raw.score(Xc_test, c_test))

rows = []
for rs in range(5):
    a, b, ca, cb = train_test_split(X, y_class, test_size=0.2,
                                    random_state=rs, stratify=y_class)
    ms = make_pipeline(StandardScaler(),
                       KNeighborsClassifier(n_neighbors=K_CHOSEN)).fit(a, ca)
    mr = KNeighborsClassifier(n_neighbors=K_CHOSEN).fit(a, ca)
    rows.append({"random_state": rs,
                 "knn_scaled": ms.score(b, cb),
                 "knn_unscaled": mr.score(b, cb)})
tab_splits = pd.DataFrame(rows)
print(tab_splits.round(3).to_string(index=False))
print(tab_splits[["knn_scaled", "knn_unscaled"]].agg(["mean", "std"]).round(3))
tab_splits.to_csv("results/A6_five_splits.csv", index=False)

# ---- A6 (continued): decision tree sweep
depths = [1, 2, 3, 4, 5, 6, 8, None]
rows = []
for d in depths:
    t = DecisionTreeClassifier(criterion="entropy", max_depth=d, random_state=0)
    t.fit(Xc_train, c_train)
    rows.append({"max_depth": "None" if d is None else d,
                 "leaves": t.get_n_leaves(),
                 "train_acc": t.score(Xc_train, c_train),
                 "test_acc": t.score(Xc_test, c_test)})
tab_tree = pd.DataFrame(rows)
tab_tree["gap"] = tab_tree.train_acc - tab_tree.test_acc
print(tab_tree.round(3).to_string(index=False))
tab_tree.to_csv("results/A6_tree_sweep.csv", index=False)

fig, ax = plt.subplots(figsize=(6, 4))
xs = range(len(depths))
ax.plot(xs, tab_tree.train_acc, "o-", label="train")
ax.plot(xs, tab_tree.test_acc, "s-", label="test")
ax.set_xticks(list(xs)); ax.set_xticklabels(tab_tree.max_depth.astype(str))
ax.set_xlabel("max_depth"); ax.set_ylabel("accuracy"); ax.legend()
fig.tight_layout()
fig.savefig("results/A6_tree_sweep.png", dpi=130)

tree = DecisionTreeClassifier(criterion="entropy", max_depth=DEPTH_CHOSEN,
                              random_state=0).fit(Xc_train, c_train)
print(export_text(tree, feature_names=list(X.columns), max_depth=2))

# ---- A7: metrics
def metrics_row(name, y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {"model": name, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred),
            "F1": f1_score(y_true, y_pred)}

proba = knn.predict_proba(Xc_test)[:, 1]
tab_metrics = pd.DataFrame([
    metrics_row(f"KNN K={K_CHOSEN}", c_test, knn.predict(Xc_test)),
    metrics_row(f"Tree depth={DEPTH_CHOSEN}", c_test, tree.predict(Xc_test)),
])
print(tab_metrics.round(3).to_string(index=False))

tab_thr = pd.DataFrame([metrics_row(f"t={t}", c_test, (proba >= t).astype(int))
                        for t in [0.3, 0.5, 0.7, 0.9]])
print(tab_thr.round(3).to_string(index=False))
tab_thr.to_csv("results/A7_thresholds.csv", index=False)

tab_final = pd.DataFrame([
    metrics_row(f"KNN K={K_CHOSEN} (t=0.5)", c_test, knn.predict(Xc_test)),
    metrics_row(f"Tree depth={DEPTH_CHOSEN}", c_test, tree.predict(Xc_test)),
    metrics_row(f"KNN K={K_CHOSEN} (t={THRESHOLD})", c_test,
                (proba >= THRESHOLD).astype(int)),
])
print(tab_final.round(3).to_string(index=False))
tab_final.to_csv("results/A_metrics.csv", index=False)    # used by the Snakefile

# ---- A8: feature importance
pipe = make_pipeline(StandardScaler(), LinearRegression()).fit(X_train, y_train)
pi_knn = permutation_importance(knn, Xc_test, c_test, scoring="f1",
                                n_repeats=20, random_state=0)
pi_tree = permutation_importance(tree, Xc_test, c_test, scoring="f1",
                                 n_repeats=20, random_state=0)
tab_imp = pd.DataFrame({
    "feature": X.columns,
    "raw_coef": lin.coef_,
    "std_coef": pipe[-1].coef_,
    "tree_importance": tree.feature_importances_,
    "perm_knn": pi_knn.importances_mean,
    "perm_tree": pi_tree.importances_mean,
})
print(tab_imp.round(4).to_string(index=False))
tab_imp.to_csv("results/A8_importance.csv", index=False)

fig, ax = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
pos = np.arange(len(X.columns))
ax[0].barh(pos, tab_imp.std_coef.abs()); ax[0].set_title("|standardised coef|")
ax[1].barh(pos, tab_imp.tree_importance); ax[1].set_title("tree importance")
ax[2].barh(pos, tab_imp.perm_knn); ax[2].set_title("permutation (KNN, F1)")
ax[0].set_yticks(pos); ax[0].set_yticklabels(X.columns)
fig.tight_layout()
fig.savefig("results/A8_importance.png", dpi=130)