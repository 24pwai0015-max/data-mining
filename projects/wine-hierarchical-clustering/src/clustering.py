"""
clustering.py
-------------
Implements Agglomerative Hierarchical Clustering across the three required
linkage criteria (Single, Complete, Average) plus Ward's linkage as a reference
benchmark from Lectures 10-11.

Provides:
- Linkage matrix construction (SciPy) & cluster label extraction
- Cophenetic Correlation Coefficient (dendrogram distance faithfulness)
- Multi-metric evaluation across K = 2..8:
  Silhouette Score, Davies-Bouldin Index, Calinski-Harabasz Index,
  largest-cluster dominance %, and cluster size balance
- Normalization impact benchmark (Unscaled vs. Z-score Scaled)
- Outlier handling sensitivity benchmark (Raw Standardized vs. Winsorized Standardized)
- Chemical cluster profiling (original scale + Z-score centroids + post-hoc quality)
- Bonus combined Red + White unsupervised validation (ARI & Purity vs. true wine_type)
"""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster, cophenet
from scipy.spatial.distance import pdist
from sklearn.metrics import (
    silhouette_score,
    silhouette_samples,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
)

from .data_loader import FEATURE_COLUMNS, TARGET_COLUMN

REQUIRED_LINKAGES = ["single", "complete", "average"]
ALL_LINKAGES = ["single", "complete", "average", "ward"]


def fit_all_linkages(
    X: np.ndarray,
    methods: list[str] = ALL_LINKAGES,
    metric: str = "euclidean",
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Compute SciPy linkage matrices and Cophenetic Correlation Coefficients."""
    pairwise_dist = pdist(X, metric=metric)
    linkage_matrices: dict[str, np.ndarray] = {}
    cophenetic_scores: dict[str, float] = {}

    for method in methods:
        Z = linkage(X, method=method, metric=metric)
        coph_r, _ = cophenet(Z, pairwise_dist)
        linkage_matrices[method] = Z
        cophenetic_scores[method] = float(coph_r)

    return linkage_matrices, cophenetic_scores


def get_cut_height(Z: np.ndarray, k: int) -> float:
    """
    Compute the exact midpoint height on the dendrogram where a horizontal cut
    produces exactly `k` clusters.
    """
    # Last (k-1) merges separate the top k clusters.
    # Merge index -(k) is the merge immediately below the cut;
    # merge index -(k-1) is the merge immediately above the cut.
    h_below = float(Z[-k, 2])
    h_above = float(Z[-(k - 1), 2])
    return 0.5 * (h_below + h_above)


def evaluate_linkages_over_k(
    X: np.ndarray,
    linkage_matrices: dict[str, np.ndarray],
    cophenetic_scores: dict[str, float],
    k_values: list[int] | range = range(2, 9),
) -> pd.DataFrame:
    """Evaluate all linkage methods over a range of cluster counts K."""
    rows = []
    n_samples = X.shape[0]

    for method, Z in linkage_matrices.items():
        coph_r = cophenetic_scores[method]
        for k in k_values:
            labels = fcluster(Z, t=k, criterion="maxclust")
            counts = sorted(pd.Series(labels).value_counts().tolist(), reverse=True)
            largest_pct = 100.0 * counts[0] / n_samples
            smallest_size = counts[-1]
            # Effective balance: count of clusters containing at least 3% of the dataset
            non_trivial = sum(1 for c in counts if c >= max(10, int(0.03 * n_samples)))

            sil = float(silhouette_score(X, labels))
            db = float(davies_bouldin_score(X, labels))
            ch = float(calinski_harabasz_score(X, labels))
            cut_h = get_cut_height(Z, k)

            rows.append(
                {
                    "Linkage": method.capitalize(),
                    "Role": "Required" if method in REQUIRED_LINKAGES else "Benchmark",
                    "K": k,
                    "Cut Height": round(cut_h, 3),
                    "Cophenetic r": round(coph_r, 4),
                    "Silhouette": round(sil, 4),
                    "Davies-Bouldin": round(db, 4),
                    "Calinski-Harabasz": round(ch, 2),
                    "Largest Cluster %": round(largest_pct, 2),
                    "Smallest Cluster": smallest_size,
                    "Non-Trivial Clusters": non_trivial,
                    "Cluster Sizes": str(counts),
                }
            )

    return pd.DataFrame(rows)


def extract_labels_and_silhouettes(
    X: np.ndarray,
    linkage_matrices: dict[str, np.ndarray],
    k: int = 3,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Return cluster labels (re-indexed by descending cluster size) and sample silhouettes."""
    labels_map: dict[str, np.ndarray] = {}
    sil_map: dict[str, np.ndarray] = {}

    for method, Z in linkage_matrices.items():
        raw_labels = fcluster(Z, t=k, criterion="maxclust")
        # Re-index cluster IDs 1..k in descending order of cluster size for consistent naming
        order = pd.Series(raw_labels).value_counts().index.tolist()
        remap = {old_id: new_id for new_id, old_id in enumerate(order, start=1)}
        clean_labels = np.array([remap[lbl] for lbl in raw_labels])
        labels_map[method] = clean_labels
        sil_map[method] = silhouette_samples(X, clean_labels)

    return labels_map, sil_map


def build_cluster_profiles(
    df_dedup: pd.DataFrame,
    X_scaled: np.ndarray,
    labels: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Create two interpretable profile tables for a chosen clustering solution:
    1. Original-scale cluster means (plus cluster count, share %, and post-hoc quality mean)
    2. Standardized Z-score cluster centroids (highlights above/below-average chemistry)
    """
    df_work = df_dedup[FEATURE_COLUMNS + [TARGET_COLUMN]].copy()
    df_work["Cluster"] = labels

    counts = df_work.groupby("Cluster").size()
    means_orig = df_work.groupby("Cluster")[FEATURE_COLUMNS + [TARGET_COLUMN]].mean().round(3)
    means_orig.insert(0, "Share (%)", (100.0 * counts / len(df_work)).round(2))
    means_orig.insert(0, "Samples (n)", counts)

    df_z = pd.DataFrame(X_scaled, columns=FEATURE_COLUMNS)
    df_z["Cluster"] = labels
    means_z = df_z.groupby("Cluster")[FEATURE_COLUMNS].mean().round(3)

    return means_orig, means_z


def compare_normalization_and_outliers(
    X_unscaled: np.ndarray,
    X_scaled_raw: np.ndarray,
    X_scaled_win: np.ndarray,
    X_minmax_win: np.ndarray,
    k: int = 3,
) -> pd.DataFrame:
    """
    Quantitatively benchmark preprocessing choices at K = 3 across Single, Complete,
    and Average linkage (plus Ward):
    - Unscaled Raw Features
    - Z-Score Scaled (No Outlier Capping)
    - Z-Score Scaled + 1-99% Winsorization (Selected Pipeline)
    - Min-Max Scaled + 1-99% Winsorization
    """
    configs = [
        ("1. Unscaled (Raw Units)", X_unscaled),
        ("2. Z-Score Only (No Capping)", X_scaled_raw),
        ("3. Z-Score + 1-99% Winsorized (Selected)", X_scaled_win),
        ("4. Min-Max + 1-99% Winsorized", X_minmax_win),
    ]
    rows = []
    for cfg_name, X_mat in configs:
        D = pdist(X_mat, metric="euclidean")
        for method in ALL_LINKAGES:
            Z = linkage(X_mat, method=method, metric="euclidean")
            coph_r, _ = cophenet(Z, D)
            labels = fcluster(Z, t=k, criterion="maxclust")
            counts = sorted(pd.Series(labels).value_counts().tolist(), reverse=True)
            rows.append(
                {
                    "Preprocessing": cfg_name,
                    "Linkage": method.capitalize(),
                    "K": k,
                    "Cophenetic r": round(float(coph_r), 4),
                    "Silhouette": round(float(silhouette_score(X_mat, labels)), 4),
                    "Davies-Bouldin": round(float(davies_bouldin_score(X_mat, labels)), 4),
                    "Calinski-Harabasz": round(float(calinski_harabasz_score(X_mat, labels)), 2),
                    "Largest Cluster %": round(100.0 * counts[0] / len(labels), 2),
                    "Cluster Sizes": str(counts),
                }
            )
    return pd.DataFrame(rows)


def evaluate_combined_red_white_validation(
    df_combined: pd.DataFrame,
    X_combined_scaled: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, pd.DataFrame]]:
    """
    Bonus unsupervised validation: cluster combined Red + White wines (n = 5,320)
    with K = 2 using ONLY the 11 physicochemical features, then measure how closely
    each linkage rediscovers the hidden Red vs. White wine varieties (Purity & ARI).
    """
    D = pdist(X_combined_scaled, metric="euclidean")
    true_types = df_combined["wine_type"].values
    rows = []
    labels_out: dict[str, np.ndarray] = {}
    crosstabs: dict[str, pd.DataFrame] = {}

    for method in ALL_LINKAGES:
        Z = linkage(X_combined_scaled, method=method, metric="euclidean")
        coph_r, _ = cophenet(Z, D)
        labels = fcluster(Z, t=2, criterion="maxclust")
        # Re-index so Cluster 1 is majority White and Cluster 2 is majority Red
        ct = pd.crosstab(pd.Series(true_types, name="True Variety"), pd.Series(labels, name="Cluster"))
        purity = float(ct.max(axis=0).sum() / len(true_types))
        ari = float(adjusted_rand_score(true_types, labels))
        sil = float(silhouette_score(X_combined_scaled, labels))
        ch = float(calinski_harabasz_score(X_combined_scaled, labels))
        counts = sorted(pd.Series(labels).value_counts().tolist(), reverse=True)

        labels_out[method] = labels
        crosstabs[method] = ct
        rows.append(
            {
                "Linkage": method.capitalize(),
                "Cophenetic r": round(float(coph_r), 4),
                "Silhouette (K=2)": round(sil, 4),
                "Calinski-Harabasz": round(ch, 2),
                "Cluster Sizes": str(counts),
                "Variety Purity (%)": round(100.0 * purity, 2),
                "Adjusted Rand Index (ARI)": round(ari, 4),
            }
        )

    return pd.DataFrame(rows), labels_out, crosstabs
