"""PW4 - Session B: wine chemistry (unsupervised learning).
Run from the PW4 folder:  python sessionB.py
Data: UCI Wine (Forina et al.), shipped with scikit-learn."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

K_CHOSEN = 3            # number of clusters, chosen from the elbow (B4b)

os.makedirs("results", exist_ok=True)
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)

# ================================================================ B1
wine = load_wine(as_frame=True)
X = wine.data
cultivar = wine.target          # set aside until B6
print("=== B1 ===")
print(wine.DESCR[:1500], "...\n")
print(X.describe().T[["mean", "std", "min", "max"]].round(2))
rng_ = X.max() - X.min()
print("\nlargest ranges :", rng_.sort_values(ascending=False).head(3).round(1).to_dict())
print("smallest ranges:", rng_.sort_values().head(3).round(2).to_dict())

# ================================================================ B2
print("\n=== B2. PCA on RAW data ===")
pca_raw = PCA().fit(X)
print("explained variance ratio PC1..PC3:",
      pca_raw.explained_variance_ratio_[:3].round(4))
load_raw = pd.Series(pca_raw.components_[0], index=X.columns)
print("PC1 loadings (raw), sorted by |value|:")
print(load_raw.reindex(load_raw.abs().sort_values(ascending=False).index).round(4).to_string())

# ================================================================ B3
print("\n=== B3. Scale, then PCA ===")
scaler = StandardScaler()
Z = scaler.fit_transform(X)
print("check mean ~ 0:", np.abs(Z.mean(axis=0)).max().round(12),
      " std = 1:", np.unique(Z.std(axis=0).round(6)))
pca = PCA().fit(Z)
evr = pca.explained_variance_ratio_
cum = np.cumsum(evr)
tab_pca = pd.DataFrame({"PC": np.arange(1, 14), "explained": evr, "cumulative": cum})
print(tab_pca.round(4).to_string(index=False))
n90 = int(np.argmax(cum >= 0.9) + 1)
print(f"components needed for 90% variance: {n90};  PC1-PC2 plane keeps {cum[1]:.3f}")
tab_pca.to_csv("results/B3_pca_variance.csv", index=False)

fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(tab_pca.PC, evr, label="each PC")
ax.plot(tab_pca.PC, cum, "o-", color="C1", label="cumulative")
ax.axhline(0.9, color="k", ls="--", lw=1)
ax.set_xlabel("principal component"); ax.set_ylabel("explained variance ratio")
ax.set_xticks(tab_pca.PC); ax.legend()
fig.tight_layout(); fig.savefig("results/B3_scree.png", dpi=130); plt.close(fig)

load = pd.DataFrame(pca.components_[:2].T, index=X.columns, columns=["PC1", "PC2"])
print("\nPC1 loadings (scaled), sorted:")
print(load.PC1.sort_values(ascending=False).round(3).to_string())
print("\nPC2 loadings (scaled), sorted:")
print(load.PC2.sort_values(ascending=False).round(3).to_string())
load.round(4).to_csv("results/B3_loadings.csv")

scores = pca.transform(Z)
fig, ax = plt.subplots(figsize=(5.5, 5))
ax.scatter(scores[:, 0], scores[:, 1], s=15, color="C0")
ax.set_xlabel(f"PC1 ({evr[0]*100:.1f}%)"); ax.set_ylabel(f"PC2 ({evr[1]*100:.1f}%)")
fig.tight_layout(); fig.savefig("results/B3_pc1_pc2.png", dpi=130); plt.close(fig)

# ================================================================ B4
print("\n=== B4. K-Means ===")
rows = [{"random_state": rs,
         "inertia": KMeans(n_clusters=3, init="k-means++", n_init=1,
                           random_state=rs).fit(Z).inertia_} for rs in range(8)]
tab_a = pd.DataFrame(rows)
print("(a) k=3, n_init=1:")
print(tab_a.round(3).to_string(index=False))
print("   spread (max - min):", round(tab_a.inertia.max() - tab_a.inertia.min(), 3))
km10 = KMeans(n_clusters=3, n_init=10, random_state=0).fit(Z)
print("   with n_init=10, random_state=0:", round(km10.inertia_, 3))
tab_a.to_csv("results/B4a_inertia_runs.csv", index=False)

ks = list(range(1, 11))
inert = [KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=0).fit(Z).inertia_
         for k in ks]
tab_b = pd.DataFrame({"k": ks, "inertia": inert})
print("\n(b) inertia vs k:")
print(tab_b.round(2).to_string(index=False))
tab_b.to_csv("results/B4b_elbow.csv", index=False)
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(ks, inert, "o-"); ax.set_xlabel("k"); ax.set_ylabel("inertia")
ax.set_xticks(ks); ax.axvline(K_CHOSEN, color="grey", ls="--", lw=1)
fig.tight_layout(); fig.savefig("results/B4_elbow.png", dpi=130); plt.close(fig)

# ================================================================ B5
print("\n=== B5. The clusters (k = %d) ===" % K_CHOSEN)
km = KMeans(n_clusters=K_CHOSEN, init="k-means++", n_init=10, max_iter=300,
            random_state=0).fit(Z)
print("sizes:", np.bincount(km.labels_))
centres = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_), columns=X.columns)
print(centres.round(2).T.to_string())
centres.round(3).to_csv("results/B5_centres.csv")
# measurements on which centres differ most, in standard deviations
spread = pd.DataFrame(km.cluster_centers_, columns=X.columns)
print("\ncentres in standard-deviation units (scaled space):")
print(spread.round(2).T.to_string())
fig, ax = plt.subplots(figsize=(5.5, 5))
sc = ax.scatter(scores[:, 0], scores[:, 1], c=km.labels_, cmap="viridis", s=15)
ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.legend(*sc.legend_elements(), title="cluster")
fig.tight_layout(); fig.savefig("results/B5_clusters.png", dpi=130); plt.close(fig)

# ================================================================ B6
print("\n=== B6. The reveal ===")


def agreement(labels):
    table = pd.crosstab(cultivar, labels)
    return table, table.max(axis=0).sum() / len(cultivar)


t1, a1 = agreement(km.labels_)
km_raw = KMeans(n_clusters=3, n_init=10, random_state=0).fit(X)
t2, a2 = agreement(km_raw.labels_)
km_2d = KMeans(n_clusters=3, n_init=10, random_state=0).fit(scores[:, :2])
t3, a3 = agreement(km_2d.labels_)
for name, t, a in [("(i) scaled", t1, a1), ("(ii) raw", t2, a2), ("(iii) first 2 PCs", t3, a3)]:
    print(f"\n{name}: agreement = {a:.3f}")
    print(t.to_string())
tab_agree = pd.DataFrame({"version": ["scaled data", "raw (unscaled) data", "first 2 PCs of scaled data"],
                          "agreement": [a1, a2, a3]})
print("\n", tab_agree.round(4).to_string(index=False))
tab_agree.to_csv("results/B_agreement.csv", index=False)     # used by B7

# ================================================================ bonus
print("\n=== Bonus. What do labels buy you? ===")
Xtr, Xte, ytr, yte = train_test_split(X, cultivar, test_size=0.25,
                                      random_state=42, stratify=cultivar)
m1 = make_pipeline(StandardScaler(), KNeighborsClassifier(5)).fit(Xtr, ytr)
m2 = make_pipeline(StandardScaler(), PCA(n_components=2), KNeighborsClassifier(5)).fit(Xtr, ytr)
print("KNN on 13 scaled features   :", round(m1.score(Xte, yte), 3))
print("KNN on 2 PCs of scaled data :", round(m2.score(Xte, yte), 3))
print("Unsupervised agreement (B6) :", round(a1, 3), "(k-means, scaled)")
print("\nSession B done.")