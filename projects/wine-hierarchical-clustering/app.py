"""
app.py
------
Interactive Streamlit Dashboard for Live Viva Demonstration:
DS-206 Data Mining Final Individual Project (ID: I22)
"Wine Sample Grouping with Hierarchical Clustering"
Student: Muhammad Arsalan (24PWAI0015) | UET Peshawar

Run locally:
    streamlit run app.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from scipy.cluster.hierarchy import linkage, fcluster, cophenet, dendrogram
from scipy.spatial.distance import pdist
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    silhouette_score,
    silhouette_samples,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
)

from src.data_loader import FEATURE_COLUMNS, TARGET_COLUMN, load_wine_datasets
from src.preprocessing import build_combined_dataset
from src.clustering import get_cut_height, build_cluster_profiles

# ---------------------------------------------------------------------------
# Page Config & Styling
# ---------------------------------------------------------------------------
PROJ_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJ_DIR / "data"
FIG_DIR = PROJ_DIR / "outputs" / "figures"
TBL_DIR = PROJ_DIR / "outputs" / "tables"

st.set_page_config(
    page_title="Wine Hierarchical Clustering | Project I22",
    page_icon="🍷",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .hero-banner {
        background: linear-gradient(95deg, #1B365D 0%, #7B1E3A 100%);
        color: white;
        padding: 1.15rem 1.5rem;
        border-radius: 10px;
        margin-bottom: 1rem;
    }
    .hero-banner h1 { margin: 0; font-size: 1.75rem; color: white; }
    .hero-banner p  { margin: 0.3rem 0 0 0; font-size: 0.95rem; opacity: 0.92; }
    .metric-note {
        background: #F4F6F9;
        border-left: 4px solid #7B1E3A;
        padding: 0.65rem 0.9rem;
        border-radius: 4px;
        font-size: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

CLUSTER_COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9", "#8B1E3F", "#333333"]


# ---------------------------------------------------------------------------
# Cached Data & Model Computations
# ---------------------------------------------------------------------------
@st.cache_data
def get_raw_datasets():
    df_red, df_white = load_wine_datasets(DATA_DIR)
    red_dedup = df_red.drop_duplicates().reset_index(drop=True)
    comb_dedup = build_combined_dataset(df_red, df_white)
    return df_red, df_white, red_dedup, comb_dedup


@st.cache_data
def compute_matrix_and_linkage(dataset_mode: str, use_winsorize: bool, use_scale: bool, method: str):
    _, _, red_dedup, comb_dedup = get_raw_datasets()
    df = red_dedup if dataset_mode == "Red Wine (Primary, n = 1,359)" else comb_dedup
    X = df[FEATURE_COLUMNS].copy()

    if use_winsorize:
        for col in FEATURE_COLUMNS:
            lo, hi = X[col].quantile([0.01, 0.99])
            X[col] = X[col].clip(lo, hi)

    scaler = StandardScaler()
    if use_scale:
        X_mat = scaler.fit_transform(X)
    else:
        scaler.fit(X)
        X_mat = X.values.astype(float)

    D = pdist(X_mat, metric="euclidean")
    Z = linkage(X_mat, method=method, metric="euclidean")
    coph_r, _ = cophenet(Z, D)
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_mat)
    var_ratio = pca.explained_variance_ratio_
    return df, X_mat, Z, float(coph_r), coords, var_ratio, scaler


def get_sorted_labels(Z: np.ndarray, k: int) -> np.ndarray:
    raw = fcluster(Z, t=k, criterion="maxclust")
    order = pd.Series(raw).value_counts().index.tolist()
    remap = {old_id: new_id for new_id, old_id in enumerate(order, start=1)}
    return np.array([remap[v] for v in raw])


# ---------------------------------------------------------------------------
# Header Banner
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <h1>Wine Sample Grouping with Hierarchical Clustering</h1>
        <p><b>DS-206 Data Mining — Final Individual Project (ID: I22)</b> &nbsp;|&nbsp;
        Student: <b>Muhammad Arsalan (24PWAI0015)</b> &nbsp;|&nbsp;
        Department of AI &amp; Data Science, UET Peshawar &nbsp;|&nbsp; Instructor: Mr. Hasnain Shakeel</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar Interactive Controls
# ---------------------------------------------------------------------------
st.sidebar.header("Live Clustering Controls")

dataset_mode = st.sidebar.radio(
    "Dataset",
    ["Red Wine (Primary, n = 1,359)", "Combined Red + White (Bonus, n = 5,320)"],
    index=0,
)

linkage_label = st.sidebar.selectbox(
    "Linkage Criterion",
    ["complete", "average", "single", "ward"],
    index=0,
    format_func=lambda m: {
        "complete": "Complete Linkage (Required — Best Balanced)",
        "average": "Average Linkage / UPGMA (Required — Top Fidelity)",
        "single": "Single Linkage (Required — Demonstrates Chaining)",
        "ward": "Ward's Linkage (Lecture 10–11 Benchmark)",
    }[m],
)

default_k = 3 if dataset_mode.startswith("Red") else 2
k_val = st.sidebar.slider("Number of Clusters (K)", min_value=2, max_value=8, value=default_k)

st.sidebar.markdown("---")
st.sidebar.subheader("Preprocessing Toggles (Live Proof)")
use_scale = st.sidebar.checkbox("Z-Score Standardization (StandardScaler)", value=True)
use_winsorize = st.sidebar.checkbox("1st–99th Percentile Winsorization", value=True)

st.sidebar.markdown("---")
st.sidebar.info(
    "**Strictly Unsupervised:** Only the 11 measured physicochemical features are passed to clustering. "
    "Sensory `quality` (and `wine_type`) are excluded and shown strictly for post-hoc validation."
)

# Run cached clustering
with st.spinner("Computing hierarchical clustering..."):
    df_active, X_mat, Z, coph_r, pca_coords, pca_var, fitted_scaler = compute_matrix_and_linkage(
        dataset_mode, use_winsorize, use_scale, linkage_label
    )
    labels = get_sorted_labels(Z, k_val)
    cut_h = get_cut_height(Z, k_val)
    sil = float(silhouette_score(X_mat, labels))
    db = float(davies_bouldin_score(X_mat, labels))
    ch = float(calinski_harabasz_score(X_mat, labels))
    counts = pd.Series(labels).value_counts().sort_index()
    largest_pct = 100.0 * counts.max() / len(labels)

# ---------------------------------------------------------------------------
# Main Dashboard Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Overview & Live Metrics",
    "2. Interactive Dendrogram",
    "3. Clusters & Chemical Profiles",
    "4. EDA & Publication Figures",
    "5. Live Wine Cluster Matcher",
])

# ===================== TAB 1: OVERVIEW & METRICS ===========================
with tab1:
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Unique Samples", f"{len(df_active):,}")
    c2.metric("Cophenetic r", f"{coph_r:.4f}")
    c3.metric("Silhouette", f"{sil:.4f}")
    c4.metric("Calinski–Harabasz", f"{ch:.1f}")
    c5.metric("Davies–Bouldin", f"{db:.3f}")
    c6.metric("Largest Cluster %", f"{largest_pct:.1f}%")

    if not use_scale:
        st.warning(
            "**Scale Dominance Warning:** Z-Score Standardization is OFF! Without scaling, "
            "`total sulfur dioxide` (90.6%) and `free sulfur dioxide` (8.9%) dominate **99.5%** of Euclidean variance, "
            "creating a 1D illusion where 9 chemical features are ignored."
        )
    if largest_pct > 95.0:
        st.error(
            f"**Chaining / Outlier Collapse Detected ({largest_pct:.1f}% in Cluster 1):** "
            "Notice how mean Silhouette can look deceptively high while almost all wines collapse into one giant cluster!"
        )
    elif linkage_label == "complete" and use_scale and use_winsorize and k_val == 3 and dataset_mode.startswith("Red"):
        st.success(
            "**Recommended Solution Active:** Complete Linkage at K = 3 (Cut Height h = 10.95) yields three "
            "well-separated, oenologically distinct red wine profiles (1,092 / 177 / 90)."
        )

    col_l, col_r = st.columns([1.05, 1.35])
    with col_l:
        st.subheader(f"Active Partition Sizes ({linkage_label.capitalize()}, K = {k_val})")
        sz_df = pd.DataFrame({
            "Cluster": [f"Cluster {i}" for i in counts.index],
            "Samples (n)": counts.values,
            "Share (%)": [round(100.0 * v / len(labels), 2) for v in counts.values],
            "Post-Hoc Mean Quality": [
                round(float(df_active.loc[labels == i, TARGET_COLUMN].mean()), 3) for i in counts.index
            ],
        })
        st.dataframe(sz_df, use_container_width=True, hide_index=True)

        if "wine_type" in df_active.columns and k_val == 2:
            ct = pd.crosstab(df_active["wine_type"], pd.Series(labels, name="Cluster"))
            purity = 100.0 * ct.max(axis=0).sum() / len(df_active)
            ari = adjusted_rand_score(df_active["wine_type"], labels)
            st.subheader("Hidden Variety Recovery (Post-Hoc)")
            mc1, mc2 = st.columns(2)
            mc1.metric("Red vs. White Purity", f"{purity:.2f}%")
            mc2.metric("Adjusted Rand Index (ARI)", f"{ari:.4f}")
            st.dataframe(ct, use_container_width=True)

    with col_r:
        st.subheader("All Four Linkages — Precomputed Summary (Red Wine, K = 3)")
        k3_csv = TBL_DIR / "07_linkage_comparison_k3.csv"
        if k3_csv.exists():
            st.dataframe(pd.read_csv(k3_csv), use_container_width=True, hide_index=True)

        st.subheader("Bonus Combined Red + White Validation (n = 5,320, K = 2)")
        bonus_csv = TBL_DIR / "12_bonus_combined_red_white_validation.csv"
        if bonus_csv.exists():
            st.dataframe(pd.read_csv(bonus_csv), use_container_width=True, hide_index=True)

# ===================== TAB 2: INTERACTIVE DENDROGRAM =======================
with tab2:
    st.subheader(f"Live Truncated Dendrogram — {linkage_label.capitalize()} Linkage (K = {k_val}, Cut Height h = {cut_h:.2f})")
    p_leaves = st.slider("Number of Visible Merged Branches (truncate_mode='lastp')", 12, 45, 25)

    fig_d, ax_d = plt.subplots(figsize=(13, 5.2))
    dendrogram(
        Z,
        truncate_mode="lastp",
        p=p_leaves,
        leaf_rotation=90,
        leaf_font_size=8.5,
        show_contracted=True,
        color_threshold=cut_h,
        above_threshold_color="#555555",
        ax=ax_d,
    )
    ax_d.axhline(cut_h, color="#C0392B", linestyle="--", linewidth=1.8, label=f"Horizontal Cut for K = {k_val} (h = {cut_h:.2f})")
    ax_d.set_title(f"{linkage_label.capitalize()} Linkage Dendrogram | Cophenetic r = {coph_r:.4f} | Cut crosses {k_val} branches")
    ax_d.set_xlabel("Cluster Leaf / (Merged Sample Count)")
    ax_d.set_ylabel("Euclidean Linkage Distance")
    ax_d.legend(loc="upper right")
    ax_d.grid(axis="y", alpha=0.25)
    st.pyplot(fig_d)
    plt.close(fig_d)

    st.markdown(
        '<div class="metric-note"><b>How to read this dendrogram in your viva:</b> Leaves at the bottom represent '
        'merged wine sub-groups (numbers in parentheses show sample counts). <b>Lower joins</b> mean very similar chemistry; '
        '<b>higher joins</b> mean greater dissimilarity. Drawing a horizontal cut line at height <b>h</b> crosses exactly '
        '<b>K</b> vertical branches, defining your K clusters.</div>',
        unsafe_allow_html=True,
    )

    st.subheader("Side-by-Side Comparison of the Three Required Linkages (Red Wine, K = 3)")
    f5 = FIG_DIR / "fig05_dendrograms_three_linkages.png"
    if f5.exists():
        st.image(str(f5), use_container_width=True)

# ===================== TAB 3: CLUSTERS & CHEMICAL PROFILES =================
with tab3:
    st.subheader(f"Spatial Separation (PCA 2D) & Chemical Signature Heatmap — {linkage_label.capitalize()} (K = {k_val})")

    # Build profiles for active clustering
    X_for_z = StandardScaler().fit_transform(df_active[FEATURE_COLUMNS]) if not use_scale else X_mat
    prof_orig, prof_z = build_cluster_profiles(df_active, X_for_z, labels)

    col_pca, col_hm = st.columns([1.0, 1.15])
    with col_pca:
        fig_p, ax_p = plt.subplots(figsize=(6.8, 5.2))
        for cid in sorted(np.unique(labels)):
            mask = labels == cid
            ax_p.scatter(
                pca_coords[mask, 0], pca_coords[mask, 1],
                s=18 if len(labels) < 2000 else 8,
                alpha=0.7 if len(labels) < 2000 else 0.45,
                color=CLUSTER_COLORS[(cid - 1) % len(CLUSTER_COLORS)],
                label=f"C{cid} (n={mask.sum()})",
                edgecolor="white" if len(labels) < 2000 else "none",
                linewidth=0.25,
            )
            ax_p.scatter(
                pca_coords[mask, 0].mean(), pca_coords[mask, 1].mean(),
                s=140, marker="X", color=CLUSTER_COLORS[(cid - 1) % len(CLUSTER_COLORS)],
                edgecolor="black", linewidth=1.1, zorder=5,
            )
        ax_p.set_xlabel(f"PC1 ({100*pca_var[0]:.1f}% variance)")
        ax_p.set_ylabel(f"PC2 ({100*pca_var[1]:.1f}% variance)")
        ax_p.set_title(f"PCA 2D Projection ({linkage_label.capitalize()}, K = {k_val})")
        ax_p.legend(loc="upper right", fontsize=8.5)
        ax_p.grid(alpha=0.25)
        st.pyplot(fig_p)
        plt.close(fig_p)

    with col_hm:
        fig_h, ax_h = plt.subplots(figsize=(7.6, 5.2))
        hm_df = prof_z.copy()
        hm_df.index = [f"C{i} (n={int(prof_orig.loc[i, 'Samples (n)'])}, Q={prof_orig.loc[i, 'quality']:.2f})" for i in hm_df.index]
        sns.heatmap(
            hm_df, annot=True, fmt="+.2f", cmap="RdBu_r", center=0, vmin=-1.8, vmax=2.4,
            linewidths=0.5, annot_kws={"size": 8}, ax=ax_h,
            cbar_kws={"label": "Mean Z-Score vs. Dataset Average"},
        )
        ax_h.set_title("Standardized Chemical Centroids (Z-Scores)")
        ax_h.set_xticklabels([c.replace(" ", "\n") for c in FEATURE_COLUMNS], rotation=35, ha="right", fontsize=8)
        ax_h.set_yticklabels(ax_h.get_yticklabels(), rotation=0, fontsize=8.5)
        st.pyplot(fig_h)
        plt.close(fig_h)

    st.subheader("Mean Physicochemical Values by Cluster (Original Physical Units + Post-Hoc Quality)")
    st.dataframe(prof_orig, use_container_width=True)

# ===================== TAB 4: EDA & PUBLICATION FIGURES ====================
with tab4:
    st.subheader("All 10 Publication-Grade Figures (300 DPI)")
    gallery = [
        ("fig01_eda_distributions.png", "EDA: Red Wine Feature Distributions & Skewness"),
        ("fig02_eda_boxplots_outliers.png", "Preprocessing: Outlier Investigation & 1st–99th Pct Winsorization"),
        ("fig03_correlation_heatmap.png", "EDA: Pearson Correlation Heatmap"),
        ("fig04_normalization_impact.png", "Preprocessing: Proof of Scale Dominance & Capping Impact"),
        ("fig06_dendrogram_complete_and_ward.png", "Dendrograms: Complete Linkage Cut Levels & Ward Benchmark"),
        ("fig07_metrics_across_k.png", "Evaluation: Multi-Metric Curves Across K = 2..8"),
        ("fig08_silhouette_analysis_k3.png", "Evaluation: Per-Sample Silhouette Plots at K = 3 (Chaining vs. Balance)"),
        ("fig09_pca_and_cluster_profiles.png", "Interpretation: Complete Linkage (K = 3) PCA & Chemical Heatmap"),
        ("fig10_bonus_combined_red_white.png", "Bonus Validation: Combined Red + White Unsupervised Recovery (n = 5,320)"),
    ]
    selected_fig = st.selectbox("Select Figure to Inspect", gallery, format_func=lambda x: x[1])
    img_p = FIG_DIR / selected_fig[0]
    if img_p.exists():
        st.image(str(img_p), caption=selected_fig[1], use_container_width=True)

# ===================== TAB 5: LIVE WINE CLUSTER MATCHER ====================
with tab5:
    st.subheader("Interactive Demo: Match a New Wine Sample to Discovered Red Wine Groups")
    st.write(
        "Adjust the 11 laboratory measurements below to see which of our three **Complete Linkage ($K = 3$)** "
        "Red Wine chemical profiles a new bottle is closest to in standardized Euclidean space:"
    )

    red_df, X_red_s, Z_red, _, _, _, red_scaler = compute_matrix_and_linkage(
        "Red Wine (Primary, n = 1,359)", True, True, "complete"
    )
    red_labels = get_sorted_labels(Z_red, 3)
    _, red_centroids_z = build_cluster_profiles(red_df, X_red_s, red_labels)

    persona_info = {
        1: ("Cluster 1 — Core Balanced Dry Red (80.4% of dataset)", "#0072B2", "Balanced dry table red wine with moderate acidity, low residual sugar, and typical SO₂ levels. Post-hoc average quality: 5.61."),
        2: ("Cluster 2 — High-Acidity, Full-Bodied & Sulphate-Rich Red (13.0%)", "#E69F00", "Crisp, structured red wine with high fixed/citric acidity, low pH, rich sulphates, and low volatile acidity. Highest post-hoc average quality: 5.73."),
        3: ("Cluster 3 — Sweet & High-SO₂ Preserved Red (6.6%)", "#009E73", "Noticeably sweeter red wine with elevated residual sugar (~6.15 g/L) and higher sulfur dioxide preservative levels. Post-hoc average quality: 5.56."),
    }

    cols_in = st.columns(4)
    user_vals = {}
    for idx, col in enumerate(FEATURE_COLUMNS):
        s = red_df[col]
        lo, hi, med = float(s.min()), float(s.max()), float(s.median())
        step = round((hi - lo) / 100.0, 4) or 0.01
        user_vals[col] = cols_in[idx % 4].slider(
            col.title() if col != "pH" else "pH",
            min_value=lo, max_value=hi, value=med, step=step,
        )

    # Apply identical 1st-99th capping & StandardScaler transform
    capped_vec = []
    for col in FEATURE_COLUMNS:
        q_lo, q_hi = red_df[col].quantile([0.01, 0.99])
        capped_vec.append(float(np.clip(user_vals[col], q_lo, q_hi)))

    z_vec = red_scaler.transform(pd.DataFrame([capped_vec], columns=FEATURE_COLUMNS))[0]
    dists = {cid: float(np.linalg.norm(z_vec - red_centroids_z.loc[cid].values)) for cid in [1, 2, 3]}
    best_cid = min(dists, key=dists.get)
    title_p, color_p, desc_p = persona_info[best_cid]

    st.markdown(
        f"""
        <div style="background:#F8FAFC; border-left:6px solid {color_p}; padding:1rem 1.2rem; border-radius:6px; margin-top:0.6rem;">
            <h3 style="margin:0; color:#1B365D;">Matched Group: {title_p}</h3>
            <p style="margin:0.4rem 0 0 0; color:#2C3E50;">{desc_p}</p>
            <p style="margin:0.4rem 0 0 0; font-size:0.88rem; color:#5D6D7E;">
                Euclidean distance to cluster centroids — C1: <b>{dists[1]:.2f}</b> &nbsp;|&nbsp;
                C2: <b>{dists[2]:.2f}</b> &nbsp;|&nbsp; C3: <b>{dists[3]:.2f}</b>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
