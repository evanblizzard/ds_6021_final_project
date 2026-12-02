"""Precompute the PCA and k-means results shown in the app's Clustering tab.

This reproduces the analysis in Notebooks/PCAandKmean.ipynb and saves small
CSVs to results/, so the app only has to read files instead of refitting
k-means and re-running cross-validation every time it starts.

Run from the repo root (takes a few minutes, mostly the cross-validation):
    python src/models/build_clustering_results.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

sys.path.append(str(Path(__file__).resolve().parent))
from model_setup import BIN, CAT, NUM, ROOT, SEED, TARGET, evaluate, show_results, train  # noqa: E402

RES = ROOT / "results"

# Same choices as the notebook
SKEWED = ["n_original_cosponsors", "n_original_bipartisan", "title_n_words",
          "seniority", "lagged_les"]
N_COMPONENTS = 5          # Kaiser's rule: eigenvalue > 1
K_VALUES = (2, 5)         # cluster counts profiled in the notebook
N_POINTS = 6000           # bills sampled for the scatter plot


def log1p_skew(X, skew_cols):
    X = X.copy()
    X[skew_cols] = np.log1p(X[skew_cols])
    return X


def log_scale():
    return Pipeline([("log", FunctionTransformer(log1p_skew, kw_args={"skew_cols": SKEWED})),
                     ("scale", StandardScaler())])


def ohe():
    return OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20)


def prep_with(num_step):
    """Logit preprocessing where the numeric block is replaced by num_step."""
    return ColumnTransformer([("num", num_step, NUM), ("cat", ohe(), CAT), ("bin", "passthrough", BIN)])


def main():
    # ---- Standardized numeric predictors (log-transform the skewed ones first)
    z = StandardScaler().fit_transform(log1p_skew(train[NUM], SKEWED))
    y = train[TARGET].to_numpy()

    # ---- PCA ------------------------------------------------------------------
    pca = PCA().fit(z)
    pd.DataFrame({
        "component": np.arange(1, len(NUM) + 1),
        "eigenvalue": pca.explained_variance_,
        "variance_ratio": pca.explained_variance_ratio_,
        "cumulative": np.cumsum(pca.explained_variance_ratio_),
    }).to_csv(RES / "clustering_pca_variance.csv", index=False)

    # loadings as correlations between each variable and each component
    corr = pca.components_[:N_COMPONENTS].T * np.sqrt(pca.explained_variance_[:N_COMPONENTS])
    pd.DataFrame(corr, index=NUM, columns=[f"PC{i + 1}" for i in range(N_COMPONENTS)]) \
        .rename_axis("feature").to_csv(RES / "clustering_pca_loadings.csv")
    scores = pca.transform(z)

    # ---- Choosing k -------------------------------------------------------------
    rng = np.random.default_rng(SEED)
    sil_sample = rng.choice(len(z), size=10_000, replace=False)
    rows = []
    for k in range(2, 11):
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(z)
        rows.append({"k": k, "inertia": km.inertia_,
                     "silhouette": silhouette_score(z[sil_sample], km.labels_[sil_sample]),
                     "davies_bouldin": davies_bouldin_score(z, km.labels_)})
        print(f"k={k} done")
    pd.DataFrame(rows).to_csv(RES / "clustering_k_selection.csv", index=False)

    # ---- Cluster profiles for k = 2 and k = 5 -----------------------------------
    # Clusters are renumbered by law rate (cluster 1 = highest), so the numbering
    # is meaningful and doesn't depend on k-means' arbitrary label order.
    profiles = []
    points = pd.DataFrame({"pc1": scores[:, 0], "pc2": scores[:, 1], "outcome": y})
    for k in K_VALUES:
        raw = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(z).labels_
        law_rate = pd.Series(y == 3).groupby(raw).mean()
        order = {old: new for new, old in enumerate(law_rate.sort_values(ascending=False).index, 1)}
        labels = pd.Series(raw).map(order).to_numpy()
        points[f"cluster_k{k}"] = labels

        g = pd.DataFrame(z, columns=[f"z_{c}" for c in NUM]).join(train[NUM]).assign(
            cluster=labels,
            law_rate=(y == 3).astype(int),
            advanced_rate=(y >= 2).astype(int),
            share_republican=(train["sponsor_party"] == "R").astype(int),
            share_majority=train["sponsor_majority"],
            share_commemorative=train["commemorative"],
        ).groupby("cluster")
        prof = g.mean()
        prof.insert(0, "size", g.size())
        prof.insert(0, "k", k)
        profiles.append(prof.reset_index())
    pd.concat(profiles).to_csv(RES / "clustering_profiles.csv", index=False)

    points.sample(N_POINTS, random_state=SEED).round(4) \
        .to_csv(RES / "clustering_points.csv", index=False)

    # ---- Do components or clusters help the logit? ------------------------------
    def km(k):
        return Pipeline([("log_scale", log_scale()),
                         ("km", KMeans(n_clusters=k, n_init=10, random_state=SEED))])

    def logit():
        return LogisticRegression(class_weight="balanced", max_iter=2000)

    specs = [
        ("All 12 numeric predictors", "baseline", log_scale()),
        ("5 principal components", "replace", Pipeline([("ls", log_scale()), ("pca", PCA(n_components=5))])),
        ("8 principal components", "replace", Pipeline([("ls", log_scale()), ("pca", PCA(n_components=8))])),
        ("Distances to 5 clusters", "replace", km(5)),
        ("Distances to 2 clusters", "replace", km(2)),
        ("12 predictors + 5 cluster distances", "add", FeatureUnion([("num", log_scale()), ("km", km(5))])),
        ("12 predictors + 2 cluster distances", "add", FeatureUnion([("num", log_scale()), ("km", km(2))])),
    ]
    for name, role, step in specs:
        evaluate(name, logit(), prep_with(step), notes=role)
        print(f"CV done: {name}")
    show_results().rename(columns={"notes": "role"}) \
        .to_csv(RES / "clustering_cv_comparison.csv", index=False)

    print("Saved clustering results to", RES)


if __name__ == "__main__":
    main()
