"""
visualization.py
----------------
Generates 10 publication-grade (300 DPI) figures for the Wine Sample Grouping
Hierarchical Clustering project and PDF report.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram
from sklearn.decomposition import PCA

from .data_loader import FEATURE_COLUMNS, TARGET_COLUMN
from .clustering import get_cut_height

# Consistent, colorblind-friendly academic palette
PALETTE = {
    "Single": "#D55E00",     # vermilion
    "Complete": "#0072B2",   # deep blue
    "Average": "#009E73",    # teal green
    "Ward": "#6A3D9A",       # royal purple
}

CLUSTER_COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"]

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.8,
        "figure.titlesize": 13.5,
        "figure.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _save(fig: plt.Figure, out_dir: Path, filename: str) -> Path:
    path = out_dir / filename
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_eda_distributions(df_dedup: pd.DataFrame, out_dir: Path) -> Path:
    """Fig 1: Distributions + skewness of all 11 physicochemical features + quality."""
    cols = FEATURE_COLUMNS + [TARGET_COLUMN]
    fig, axes = plt.subplots(3, 4, figsize=(15, 9.5))
    axes = axes.flatten()

    for idx, col in enumerate(cols):
        ax = axes[idx]
        color = "#8B1E3F" if col == TARGET_COLUMN else "#1F4E79"
        sns.histplot(df_dedup[col], bins=28, kde=(col != TARGET_COLUMN), ax=ax, color=color, alpha=0.75, edgecolor="white", linewidth=0.5)
        skew_val = df_dedup[col].skew()
        med_val = df_dedup[col].median()
        ax.axvline(med_val, color="#D55E00", linestyle="--", linewidth=1.2, label=f"Median={med_val:.2f}")
        pretty_col = "pH" if col == "pH" else col.title()
        title_suffix = " (Post-Hoc Only)" if col == TARGET_COLUMN else ""
        ax.set_title(f"{pretty_col}{title_suffix}", fontsize=10)
        ax.set_xlabel("")
        ax.set_ylabel("Count" if idx % 4 == 0 else "")
        ax.text(
            0.96, 0.90, f"Skew: {skew_val:+.2f}",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=8.3, bbox=dict(boxstyle="round,pad=0.25", facecolor="#F4F6F9", edgecolor="#CCCCCC"),
        )
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle("UCI Red Wine Dataset (n = 1,359 Unique Samples): Feature Distributions & Skewness", y=1.01)
    fig.tight_layout()
    return _save(fig, out_dir, "fig01_eda_distributions.png")


def plot_boxplots_before_after_capping(
    X_scaled_raw: np.ndarray,
    X_scaled_win: np.ndarray,
    out_dir: Path,
) -> Path:
    """Fig 2: Standardized boxplots before vs. after 1st-99th percentile Winsorization."""
    short_names = [
        "Fixed\nAcid", "Volatile\nAcid", "Citric\nAcid", "Residual\nSugar",
        "Chlorides", "Free\nSO2", "Total\nSO2", "Density", "pH", "Sulphates", "Alcohol"
    ]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.5, 7.8), sharex=True)

    df_before = pd.DataFrame(X_scaled_raw, columns=short_names)
    df_after = pd.DataFrame(X_scaled_win, columns=short_names)

    sns.boxplot(data=df_before, ax=ax1, color="#D98880", fliersize=3.2, width=0.55)
    ax1.axhline(3, color="#922B21", linestyle="--", linewidth=0.9, alpha=0.7)
    ax1.axhline(-3, color="#922B21", linestyle="--", linewidth=0.9, alpha=0.7)
    ax1.set_title("Before Outlier Capping: Standardized Features (Extreme Z-Scores up to +10.6σ)")
    ax1.set_ylabel("Z-Score (σ)")
    ax1.grid(axis="y", alpha=0.25)

    sns.boxplot(data=df_after, ax=ax2, color="#7FB3D5", fliersize=3.0, width=0.55)
    ax2.axhline(3, color="#1F4E79", linestyle="--", linewidth=0.9, alpha=0.7)
    ax2.axhline(-3, color="#1F4E79", linestyle="--", linewidth=0.9, alpha=0.7)
    ax2.set_title("After 1st–99th Percentile Winsorization + Z-Score Standardization (All 1,359 Samples Preserved)")
    ax2.set_ylabel("Z-Score (σ)")
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle("Outlier Investigation & Winsorization Effect on Physicochemical Feature Scales", y=1.01)
    fig.tight_layout()
    return _save(fig, out_dir, "fig02_eda_boxplots_outliers.png")


def plot_correlation_heatmap(df_dedup: pd.DataFrame, out_dir: Path) -> Path:
    """Fig 3: Lower-triangle annotated Pearson correlation matrix."""
    cols = FEATURE_COLUMNS + [TARGET_COLUMN]
    corr = df_dedup[cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

    fig, ax = plt.subplots(figsize=(11, 8.8))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.6,
        cbar_kws={"shrink": 0.78, "label": "Pearson Correlation (r)"},
        annot_kws={"size": 8.5},
        ax=ax,
    )
    ax.set_title("Pearson Correlation Matrix of Red Wine Physicochemical Features (& Post-Hoc Quality)", pad=14)
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()
    return _save(fig, out_dir, "fig03_correlation_heatmap.png")


def plot_normalization_impact(
    variance_df: pd.DataFrame,
    prep_bench_df: pd.DataFrame,
    out_dir: Path,
) -> Path:
    """Fig 4: Proof of why normalization matters (variance dominance + cluster balance)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left: variance share before vs after
    top_df = variance_df.head(6).copy()
    rest_raw = variance_df.iloc[6:]["Raw Variance Share (%)"].sum()
    rest_scaled = variance_df.iloc[6:]["Scaled Variance Share (%)"].sum()
    plot_df = pd.concat(
        [
            top_df[["Feature", "Raw Variance Share (%)", "Scaled Variance Share (%)"]],
            pd.DataFrame([{"Feature": "Other 5 Features (combined)", "Raw Variance Share (%)": rest_raw, "Scaled Variance Share (%)": rest_scaled}]),
        ],
        ignore_index=True,
    )
    y = np.arange(len(plot_df))
    h = 0.36
    ax1.barh(y - h / 2, plot_df["Raw Variance Share (%)"], height=h, color="#C0392B", label="Before Scaling (Raw Units)")
    ax1.barh(y + h / 2, plot_df["Scaled Variance Share (%)"], height=h, color="#1F618D", label="After Z-Score Scaling")
    for idx, row in plot_df.iterrows():
        ax1.text(row["Raw Variance Share (%)"] + 1.0, idx - h / 2, f"{row['Raw Variance Share (%)']:.1f}%", va="center", fontsize=8.3, color="#922B21")
        ax1.text(row["Scaled Variance Share (%)"] + 1.0, idx + h / 2, f"{row['Scaled Variance Share (%)']:.1f}%", va="center", fontsize=8.3, color="#1B4F72")
    ax1.set_yticks(y)
    ax1.set_yticklabels(plot_df["Feature"])
    ax1.invert_yaxis()
    ax1.set_xlim(0, 110)
    ax1.set_xlabel("Share of Total Euclidean Variance (%)")
    ax1.set_title("(a) Feature Variance Dominance Before vs. After Scaling")
    ax1.legend(loc="lower right")
    ax1.grid(axis="x", alpha=0.25)

    # Right: Complete Linkage cluster quality across preprocessing choices at K=3
    sub = prep_bench_df[prep_bench_df["Linkage"] == "Complete"].copy()
    labels_short = ["Unscaled\n(Raw)", "Z-Score\nOnly", "Z-Score +\nWinsorized\n(Selected)", "Min-Max +\nWinsorized"]
    x = np.arange(len(sub))
    bars = ax2.bar(x, sub["Calinski-Harabasz"], width=0.52, color=["#A6ACAF", "#E67E22", "#0072B2", "#5DADE2"], edgecolor="#2C3E50", linewidth=0.7)
    for idx_b, (bar, (_, r)) in enumerate(zip(bars, sub.iterrows())):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 8,
            f"CH={r['Calinski-Harabasz']:.1f}\nMax={r['Largest Cluster %']:.1f}%",
            ha="center", va="bottom", fontsize=8.2, fontweight="bold",
        )
        if idx_b == 0:
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() * 0.50,
                "1D Illusion!\n99.5% driven\nby SO2 only",
                ha="center", va="center", fontsize=8.0, fontweight="bold",
                color="#7B241C", bbox=dict(boxstyle="round,pad=0.3", facecolor="#FDEDEC", edgecolor="#C0392B", linewidth=0.9),
            )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels_short)
    ax2.set_ylabel("Calinski–Harabasz Score (Higher = Better Separation)")
    ax2.set_ylim(0, sub["Calinski-Harabasz"].max() * 1.25)
    ax2.set_title("(b) Complete Linkage (K = 3): Effect of Scaling & Capping")
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle("Why Normalization & Outlier Capping Are Essential Before Distance-Based Clustering", y=1.02)
    fig.tight_layout()
    return _save(fig, out_dir, "fig04_normalization_impact.png")


def plot_three_required_dendrograms(
    linkage_matrices: dict[str, np.ndarray],
    cophenetic_scores: dict[str, float],
    k_cut: int,
    out_dir: Path,
) -> Path:
    """Fig 5: Side-by-side truncated dendrograms for Single, Complete, and Average linkage."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.8))
    methods = [
        ("single", "Single Linkage (Nearest Neighbor)\nSevere Chaining Effect"),
        ("complete", "Complete Linkage (Farthest Neighbor)\nCompact, Well-Balanced Groups"),
        ("average", "Average Linkage (UPGMA)\nHighest Distance Fidelity"),
    ]

    for ax, (method, title) in zip(axes, methods):
        Z = linkage_matrices[method]
        cut_h = get_cut_height(Z, k_cut)
        dendrogram(
            Z,
            truncate_mode="lastp",
            p=25,
            leaf_rotation=90,
            leaf_font_size=7.5,
            show_contracted=True,
            color_threshold=cut_h,
            above_threshold_color="#555555",
            ax=ax,
        )
        ax.axhline(cut_h, color="#C0392B", linestyle="--", linewidth=1.6, label=f"Cut for K={k_cut} (h={cut_h:.2f})")
        ax.set_title(f"{title}\nCophenetic r = {cophenetic_scores[method]:.4f}", fontsize=10.5)
        ax.set_xlabel("Cluster Leaf / (Merged Sample Count)")
        ax.set_ylabel("Euclidean Linkage Distance" if method == "single" else "")
        ax.legend(loc="upper right", fontsize=8.5, frameon=True)
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Comparison of Required Hierarchical Linkage Dendrograms (Red Wine, n = 1,359; Last 25 Merges)", y=1.03)
    fig.tight_layout()
    return _save(fig, out_dir, "fig05_dendrograms_three_linkages.png")


def plot_detailed_complete_and_ward_dendrograms(
    linkage_matrices: dict[str, np.ndarray],
    cophenetic_scores: dict[str, float],
    out_dir: Path,
) -> Path:
    """Fig 6: Detailed Complete Linkage cut-level analysis + Bonus Ward Linkage dendrogram."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8))

    # Left: Complete linkage with K=2, K=3, K=4 cut lines
    Z_comp = linkage_matrices["complete"]
    h2 = get_cut_height(Z_comp, 2)
    h3 = get_cut_height(Z_comp, 3)
    h4 = get_cut_height(Z_comp, 4)
    dendrogram(
        Z_comp, truncate_mode="lastp", p=30, leaf_rotation=90, leaf_font_size=7.5,
        show_contracted=True, color_threshold=h3, above_threshold_color="#444444", ax=ax1,
    )
    ax1.axhline(h2, color="#8E44AD", linestyle=":", linewidth=1.4, label=f"K=2 cut (h={h2:.2f})")
    ax1.axhline(h3, color="#C0392B", linestyle="--", linewidth=1.8, label=f"Chosen K=3 cut (h={h3:.2f})")
    ax1.axhline(h4, color="#2E86C1", linestyle="-.", linewidth=1.3, label=f"K=4 cut (h={h4:.2f})")
    ax1.set_title(f"(a) Complete Linkage — Reading Horizontal Cut Levels\nCophenetic r = {cophenetic_scores['complete']:.4f}")
    ax1.set_xlabel("Merged Sub-Clusters (Sample Counts in Parentheses)")
    ax1.set_ylabel("Euclidean Linkage Distance")
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True)
    ax1.grid(axis="y", alpha=0.25)

    # Right: Bonus Ward linkage dendrogram
    Z_ward = linkage_matrices["ward"]
    hw3 = get_cut_height(Z_ward, 3)
    dendrogram(
        Z_ward, truncate_mode="lastp", p=30, leaf_rotation=90, leaf_font_size=7.5,
        show_contracted=True, color_threshold=hw3, above_threshold_color="#444444", ax=ax2,
    )
    ax2.axhline(hw3, color="#C0392B", linestyle="--", linewidth=1.8, label=f"K=3 cut (h={hw3:.2f})")
    ax2.set_title(f"(b) Bonus Benchmark: Ward's Minimum-Variance Linkage\nCophenetic r = {cophenetic_scores['ward']:.4f}")
    ax2.set_xlabel("Merged Sub-Clusters (Sample Counts in Parentheses)")
    ax2.set_ylabel("Ward Variance-Increase Distance")
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle("Selecting the Optimal Number of Clusters (K = 3) via Dendrogram Branch Gaps", y=1.02)
    fig.tight_layout()
    return _save(fig, out_dir, "fig06_dendrogram_complete_and_ward.png")


def plot_metrics_across_k(
    eval_df: pd.DataFrame,
    cophenetic_scores: dict[str, float],
    out_dir: Path,
) -> Path:
    """Fig 7: 2x2 evaluation dashboard across K = 2..8 + Cophenetic r comparison."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
    ax_sil, ax_ch, ax_db, ax_bal = axes.flatten()

    markers = {"Single": "o", "Complete": "s", "Average": "^", "Ward": "D"}
    styles = {"Single": "--", "Complete": "-", "Average": "-.", "Ward": ":"}

    for name in ["Single", "Complete", "Average", "Ward"]:
        sub = eval_df[eval_df["Linkage"] == name]
        kw = dict(color=PALETTE[name], marker=markers[name], linestyle=styles[name], linewidth=2.1, markersize=6, label=name)
        ax_sil.plot(sub["K"], sub["Silhouette"], **kw)
        ax_ch.plot(sub["K"], sub["Calinski-Harabasz"], **kw)
        ax_db.plot(sub["K"], sub["Davies-Bouldin"], **kw)
        ax_bal.plot(sub["K"], sub["Largest Cluster %"], **kw)

    ax_sil.set_title("(a) Silhouette Score vs. K (Caution: Inflated by Micro-Clusters)")
    ax_sil.set_ylabel("Mean Silhouette Score")
    ax_sil.set_xlabel("Number of Clusters (K)")
    ax_sil.grid(alpha=0.28)
    ax_sil.legend()

    ax_ch.set_title("(b) Calinski–Harabasz Index vs. K (Higher = Stronger Partition)")
    ax_ch.set_ylabel("Calinski–Harabasz Score")
    ax_ch.set_xlabel("Number of Clusters (K)")
    ax_ch.grid(alpha=0.28)
    ax_ch.legend()

    ax_db.set_title("(c) Davies–Bouldin Index vs. K (Lower = Better Separation)")
    ax_db.set_ylabel("Davies–Bouldin Index")
    ax_db.set_xlabel("Number of Clusters (K)")
    ax_db.grid(alpha=0.28)
    ax_db.legend()

    ax_bal.axhline(95, color="#C0392B", linestyle=":", linewidth=1.2, alpha=0.8)
    ax_bal.axhspan(95, 104, color="#FADBD8", alpha=0.25)
    ax_bal.text(
        7.95, 96.3, "Chaining Warning Zone (>95% in 1 cluster)",
        fontsize=8.1, color="#922B21", ha="right",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.8),
    )
    ax_bal.set_title("(d) Largest Cluster Share (%) — Diagnosing Chaining vs. Balance")
    ax_bal.set_ylabel("Samples in Largest Cluster (%)")
    ax_bal.set_xlabel("Number of Clusters (K)")
    ax_bal.set_ylim(30, 104)
    ax_bal.grid(alpha=0.28)
    ax_bal.legend(loc="lower left")

    fig.suptitle("Multi-Metric Cluster Quality Comparison Across Linkage Methods (K = 2 to 8)", y=1.01)
    fig.tight_layout()
    return _save(fig, out_dir, "fig07_metrics_across_k.png")


def plot_silhouette_diagrams_k3(
    labels_map: dict[str, np.ndarray],
    sil_map: dict[str, np.ndarray],
    out_dir: Path,
) -> Path:
    """Fig 8: Per-sample Silhouette diagrams at K=3 for Single, Complete, Average, Ward."""
    fig, axes = plt.subplots(1, 4, figsize=(17, 5.2), sharey=False)
    methods = ["single", "complete", "average", "ward"]

    for ax, method in zip(axes, methods):
        labels = labels_map[method]
        sample_sil = sil_map[method]
        avg_sil = float(sample_sil.mean())

        y_lower = 25
        for c_id in sorted(np.unique(labels)):
            c_vals = np.sort(sample_sil[labels == c_id])
            c_size = len(c_vals)
            # Ensure tiny micro-clusters (size 2) still render clearly without overlapping labels
            vis_height = max(c_size, 28)
            y_upper = y_lower + vis_height
            color = CLUSTER_COLORS[(c_id - 1) % len(CLUSTER_COLORS)]
            if c_size >= vis_height:
                y_grid = np.arange(y_lower, y_upper)
                vals_plot = c_vals
            else:
                y_grid = np.linspace(y_lower, y_upper, max(c_size, 2))
                vals_plot = c_vals if c_size >= 2 else np.repeat(c_vals, 2)
            ax.fill_betweenx(y_grid, 0, vals_plot, facecolor=color, edgecolor=color, alpha=0.85)
            ax.text(-0.28, y_lower + 0.5 * vis_height, f"C{c_id} ({c_size})", fontsize=8.2, fontweight="bold", va="center")
            y_lower = y_upper + 65

        ax.axvline(avg_sil, color="#C0392B", linestyle="--", linewidth=1.5, label=f"Mean = {avg_sil:.3f}")
        ax.axvline(0, color="#333333", linewidth=0.8)
        ax.set_xlim(-0.30, 0.72)
        ax.set_yticks([])
        ax.set_xlabel("Silhouette Coefficient")
        ax.set_title(f"{method.capitalize()} Linkage (K = 3)")
        ax.legend(loc="lower right", fontsize=8.5, frameon=True)
        ax.grid(axis="x", alpha=0.25)

    axes[0].set_ylabel("Wine Samples Grouped by Cluster")
    fig.suptitle("Per-Sample Silhouette Analysis at K = 3 (Exposing Chaining vs. Balanced Partitions)", y=1.03)
    fig.tight_layout()
    return _save(fig, out_dir, "fig08_silhouette_analysis_k3.png")


def plot_pca_and_profiles(
    X_scaled: np.ndarray,
    labels_complete: np.ndarray,
    profile_z: pd.DataFrame,
    profile_orig: pd.DataFrame,
    out_dir: Path,
) -> Path:
    """Fig 9: PCA 2D scatter of Complete Linkage (K=3) + Chemical Profile Heatmap."""
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    var1, var2 = 100.0 * pca.explained_variance_ratio_

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8), gridspec_kw={"width_ratios": [1.0, 1.15]})

    cluster_names = {
        1: f"C1: Core Balanced Dry Reds (n={int(profile_orig.loc[1, 'Samples (n)'])})",
        2: f"C2: High-Acidity Full-Bodied (n={int(profile_orig.loc[2, 'Samples (n)'])})",
        3: f"C3: Sweet & High-SO2 Reds (n={int(profile_orig.loc[3, 'Samples (n)'])})",
    }
    for c_id in [1, 2, 3]:
        mask = labels_complete == c_id
        ax1.scatter(
            coords[mask, 0], coords[mask, 1],
            s=22, alpha=0.72, color=CLUSTER_COLORS[c_id - 1],
            edgecolor="white", linewidth=0.25, label=cluster_names[c_id],
        )
        cx, cy = coords[mask, 0].mean(), coords[mask, 1].mean()
        ax1.scatter(cx, cy, s=160, color=CLUSTER_COLORS[c_id - 1], marker="X", edgecolor="black", linewidth=1.2, zorder=5)

    ax1.set_xlabel(f"Principal Component 1 ({var1:.1f}% variance)")
    ax1.set_ylabel(f"Principal Component 2 ({var2:.1f}% variance)")
    ax1.set_title("(a) PCA 2D Projection — Complete Linkage Clusters (K = 3)")
    ax1.legend(loc="upper right", fontsize=8.3, frameon=True)
    ax1.grid(alpha=0.25)

    # Right: Z-score heatmap of cluster centroids
    hm_data = profile_z.copy()
    hm_data.index = [
        f"C{i} (n={int(profile_orig.loc[i, 'Samples (n)'])}\nQual={profile_orig.loc[i, 'quality']:.2f})"
        for i in hm_data.index
    ]
    sns.heatmap(
        hm_data,
        annot=True,
        fmt="+.2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1.6,
        vmax=2.2,
        linewidths=0.6,
        cbar_kws={"label": "Mean Z-Score vs. Dataset Average"},
        annot_kws={"size": 8.2},
        ax=ax2,
    )
    ax2.set_title("(b) Chemical Signature Heatmap (Standardized Cluster Centroids)")
    ax2.set_xticklabels([c.replace(" ", "\n") for c in FEATURE_COLUMNS], rotation=35, ha="right", fontsize=8.2)
    ax2.set_yticklabels(ax2.get_yticklabels(), rotation=0, fontsize=8.8)

    fig.suptitle("Complete Linkage (K = 3): Spatial Separation & Physicochemical Cluster Interpretation", y=1.02)
    fig.tight_layout()
    return _save(fig, out_dir, "fig09_pca_and_cluster_profiles.png")


def plot_bonus_combined_validation(
    df_combined: pd.DataFrame,
    X_combined_scaled: np.ndarray,
    val_df: pd.DataFrame,
    labels_combined: dict[str, np.ndarray],
    out_dir: Path,
) -> Path:
    """Fig 10: Bonus Combined Red+White (n=5,320) Unsupervised Variety Discovery."""
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_combined_scaled)
    var1, var2 = 100.0 * pca.explained_variance_ratio_

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    ax1, ax2, ax3 = axes

    # Panel 1: True Wine Variety (Hidden ground truth, never used in clustering)
    for wtype, col in [("White", "#E6B800"), ("Red", "#8B1E3F")]:
        m = df_combined["wine_type"].values == wtype
        ax1.scatter(coords[m, 0], coords[m, 1], s=8, alpha=0.45, color=col, label=f"{wtype} (n={m.sum()})")
    ax1.set_title("(a) Ground Truth (Hidden During Clustering)\nRed vs. White Wine Chemistry")
    ax1.set_xlabel(f"PC1 ({var1:.1f}%)")
    ax1.set_ylabel(f"PC2 ({var2:.1f}%)")
    ax1.legend(markerscale=2.5, frameon=True)
    ax1.grid(alpha=0.22)

    # Panel 2: Complete Linkage K=2 Unsupervised Discovery
    comp_lbl = labels_combined["complete"]
    # Identify which cluster matches Red vs White
    ct = pd.crosstab(df_combined["wine_type"], comp_lbl)
    red_cid = ct.loc["Red"].idxmax()
    for cid in sorted(np.unique(comp_lbl)):
        m = comp_lbl == cid
        col = "#8B1E3F" if cid == red_cid else "#E6B800"
        tag = "Pred. Red-like" if cid == red_cid else "Pred. White-like"
        ax2.scatter(coords[m, 0], coords[m, 1], s=8, alpha=0.45, color=col, label=f"{tag} (n={m.sum()})")
    comp_row = val_df[val_df["Linkage"] == "Complete"].iloc[0]
    ax2.set_title(f"(b) Complete Linkage (K = 2, Unsupervised)\nPurity = {comp_row['Variety Purity (%)']:.1f}%, ARI = {comp_row['Adjusted Rand Index (ARI)']:.3f}")
    ax2.set_xlabel(f"PC1 ({var1:.1f}%)")
    ax2.legend(markerscale=2.5, frameon=True)
    ax2.grid(alpha=0.22)

    # Panel 3: Bar chart comparing ARI & Purity across all 4 linkages
    x = np.arange(len(val_df))
    w = 0.36
    b1 = ax3.bar(x - w / 2, val_df["Variety Purity (%)"], width=w, color="#2E86C1", label="Variety Purity (%)")
    b2 = ax3.bar(x + w / 2, val_df["Adjusted Rand Index (ARI)"] * 100.0, width=w, color="#27AE60", label="ARI × 100")
    for bar in b1:
        ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5, f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    for bar in b2:
        val = bar.get_height()
        ari_val = val / 100.0
        lbl = "0.00" if abs(ari_val) < 0.005 else f"{ari_val:.2f}"
        ax3.text(bar.get_x() + bar.get_width() / 2, max(val, 0) + 1.5, lbl, ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax3.set_xticks(x)
    ax3.set_xticklabels(val_df["Linkage"])
    ax3.set_ylim(-5, 112)
    ax3.axhline(0, color="black", linewidth=0.7)
    ax3.set_ylabel("Score (%) / ARI × 100")
    ax3.set_title("(c) Unsupervised Red vs. White Recovery\nAcross All Four Linkage Methods")
    ax3.legend(loc="upper left", fontsize=8.3, frameon=True)
    ax3.grid(axis="y", alpha=0.25)

    fig.suptitle("Bonus Validation: Can Unsupervised Hierarchical Clustering Rediscover Red vs. White Wine? (n = 5,320)", y=1.03)
    fig.tight_layout()
    return _save(fig, out_dir, "fig10_bonus_combined_red_white.png")
