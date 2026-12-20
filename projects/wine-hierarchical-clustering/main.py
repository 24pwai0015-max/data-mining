"""
main.py
-------
End-to-end executable pipeline for Data Mining Final Individual Project (I22):
"Wine Sample Grouping with Hierarchical Clustering"
Student: Muhammad Arsalan (24PWAI0015) | UET Peshawar | DS-206 Data Mining

Running `python main.py` executes:
  1. Official UCI Wine Quality dataset loading & data-quality auditing
  2. Unsupervised preprocessing (deduplication, Winsorization, Z-score scaling)
  3. Hierarchical clustering across Single, Complete, Average (+ Ward benchmark)
  4. Multi-metric evaluation (Silhouette, Cophenetic r, Davies-Bouldin, Calinski-Harabasz)
  5. Chemical cluster profiling & post-hoc quality comparison
  6. Bonus combined Red + White unsupervised validation (n = 5,320)
  7. Export of all summary CSV/JSON tables, clustered dataset, and 10 high-DPI figures
"""

import json
from pathlib import Path
import pandas as pd

from src.data_loader import (
    load_wine_datasets,
    audit_dataset,
    descriptive_statistics,
)
from src.preprocessing import preprocess_wine_data, build_combined_dataset
from src.clustering import (
    fit_all_linkages,
    evaluate_linkages_over_k,
    extract_labels_and_silhouettes,
    build_cluster_profiles,
    compare_normalization_and_outliers,
    evaluate_combined_red_white_validation,
)
from src.visualization import (
    plot_eda_distributions,
    plot_boxplots_before_after_capping,
    plot_correlation_heatmap,
    plot_normalization_impact,
    plot_three_required_dendrograms,
    plot_detailed_complete_and_ward_dendrograms,
    plot_metrics_across_k,
    plot_silhouette_diagrams_k3,
    plot_pca_and_profiles,
    plot_bonus_combined_validation,
)


def run_pipeline() -> dict:
    project_root = Path(__file__).resolve().parent
    data_dir = project_root / "data"
    fig_dir = project_root / "outputs" / "figures"
    tbl_dir = project_root / "outputs" / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tbl_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("DS-206 DATA MINING FINAL PROJECT (I22)")
    print("Wine Sample Grouping with Hierarchical Clustering")
    print("Student: Muhammad Arsalan (24PWAI0015)")
    print("=" * 72)

    # 1. Load & Audit UCI Datasets
    df_red, df_white = load_wine_datasets(data_dir)
    audit_red = audit_dataset(df_red, "UCI Red Wine Quality")
    audit_white = audit_dataset(df_white, "UCI White Wine Quality")
    audit_df = pd.DataFrame([audit_red, audit_white])
    audit_df.to_csv(tbl_dir / "01_dataset_audit.csv", index=False)
    print("\n[1/7] Dataset Audit:")
    print(audit_df.to_string(index=False))

    # 2. Preprocessing (Primary Study: Red Wine)
    prep_red = preprocess_wine_data(df_red, lower_q=0.01, upper_q=0.99)
    stats_df = descriptive_statistics(prep_red.df_dedup)
    stats_df.to_csv(tbl_dir / "02_descriptive_statistics.csv", index=False)
    prep_red.capping_bounds.to_csv(tbl_dir / "03_winsorization_summary.csv", index=False)
    prep_red.variance_comparison.to_csv(tbl_dir / "04_variance_normalization_impact.csv", index=False)
    print(f"\n[2/7] Red Wine Preprocessed: {len(df_red)} raw -> {len(prep_red.df_dedup)} unique samples, 11 features scaled.")

    # 3. Preprocessing Sensitivity Benchmark (Unscaled vs. Raw Z-score vs. Winsorized Z-score vs. Min-Max)
    prep_bench_df = compare_normalization_and_outliers(
        X_unscaled=prep_red.X_raw_features.values,
        X_scaled_raw=prep_red.X_scaled_raw,
        X_scaled_win=prep_red.X_scaled_winsorized,
        X_minmax_win=prep_red.X_minmax_winsorized,
        k=3,
    )
    prep_bench_df.to_csv(tbl_dir / "05_preprocessing_sensitivity_k3.csv", index=False)
    print("\n[3/7] Preprocessing Sensitivity (Complete Linkage, K=3):")
    print(prep_bench_df[prep_bench_df["Linkage"] == "Complete"].to_string(index=False))

    # 4. Hierarchical Clustering & Multi-Metric Evaluation across K = 2..8
    linkage_matrices, cophenetic_scores = fit_all_linkages(prep_red.X_scaled_winsorized)
    eval_df = evaluate_linkages_over_k(
        prep_red.X_scaled_winsorized, linkage_matrices, cophenetic_scores, k_values=range(2, 9)
    )
    eval_df.to_csv(tbl_dir / "06_linkage_evaluation_k2_to_k8.csv", index=False)
    eval_k3 = eval_df[eval_df["K"] == 3].reset_index(drop=True)
    eval_k3.to_csv(tbl_dir / "07_linkage_comparison_k3.csv", index=False)
    print("\n[4/7] Linkage Comparison at Chosen K = 3:")
    print(eval_k3[["Linkage", "Role", "Cophenetic r", "Silhouette", "Davies-Bouldin", "Calinski-Harabasz", "Cluster Sizes"]].to_string(index=False))

    # 5. Extract K = 3 Clusters & Build Chemical Profiles
    labels_k3, sil_k3 = extract_labels_and_silhouettes(prep_red.X_scaled_winsorized, linkage_matrices, k=3)
    prof_comp_orig, prof_comp_z = build_cluster_profiles(prep_red.df_dedup, prep_red.X_scaled_winsorized, labels_k3["complete"])
    prof_avg_orig, prof_avg_z = build_cluster_profiles(prep_red.df_dedup, prep_red.X_scaled_winsorized, labels_k3["average"])
    prof_ward_orig, prof_ward_z = build_cluster_profiles(prep_red.df_dedup, prep_red.X_scaled_winsorized, labels_k3["ward"])

    prof_comp_orig.to_csv(tbl_dir / "08_complete_k3_profiles_original.csv")
    prof_comp_z.to_csv(tbl_dir / "09_complete_k3_profiles_zscore.csv")
    prof_avg_orig.to_csv(tbl_dir / "10_average_k3_profiles_original.csv")
    prof_ward_orig.to_csv(tbl_dir / "11_ward_k3_profiles_original.csv")

    # Save clustered Red Wine dataset
    df_clustered = prep_red.df_dedup.copy()
    for m in ["single", "complete", "average", "ward"]:
        df_clustered[f"cluster_{m}_k3"] = labels_k3[m]
    df_clustered.to_csv(data_dir / "winequality_red_cleaned_clustered.csv", index=False)
    print("\n[5/7] Complete Linkage (K = 3) Cluster Profiles (Original Scale):")
    print(prof_comp_orig[["Samples (n)", "Share (%)", "fixed acidity", "citric acid", "residual sugar", "total sulfur dioxide", "sulphates", "alcohol", "quality"]].to_string())

    # 6. Bonus Validation: Combined Red + White Wine (n = 5,320, Strictly Unsupervised)
    df_combined = build_combined_dataset(df_red, df_white)
    prep_comb = preprocess_wine_data(df_combined, lower_q=0.01, upper_q=0.99)
    val_df, labels_comb, crosstabs_comb = evaluate_combined_red_white_validation(
        prep_comb.df_dedup, prep_comb.X_scaled_winsorized
    )
    val_df.to_csv(tbl_dir / "12_bonus_combined_red_white_validation.csv", index=False)
    for m, ct in crosstabs_comb.items():
        ct.to_csv(tbl_dir / f"13_combined_crosstab_{m}.csv")
    print("\n[6/7] Bonus Combined Red + White Unsupervised Validation (n = 5,320, K = 2):")
    print(val_df.to_string(index=False))

    # 7. Generate All 10 Publication-Grade Figures (300 DPI)
    print("\n[7/7] Generating 10 publication-grade figures (300 DPI)...")
    fig_paths = [
        plot_eda_distributions(prep_red.df_dedup, fig_dir),
        plot_boxplots_before_after_capping(prep_red.X_scaled_raw, prep_red.X_scaled_winsorized, fig_dir),
        plot_correlation_heatmap(prep_red.df_dedup, fig_dir),
        plot_normalization_impact(prep_red.variance_comparison, prep_bench_df, fig_dir),
        plot_three_required_dendrograms(linkage_matrices, cophenetic_scores, k_cut=3, out_dir=fig_dir),
        plot_detailed_complete_and_ward_dendrograms(linkage_matrices, cophenetic_scores, fig_dir),
        plot_metrics_across_k(eval_df, cophenetic_scores, fig_dir),
        plot_silhouette_diagrams_k3(labels_k3, sil_k3, fig_dir),
        plot_pca_and_profiles(prep_red.X_scaled_winsorized, labels_k3["complete"], prof_comp_z, prof_comp_orig, fig_dir),
        plot_bonus_combined_validation(prep_comb.df_dedup, prep_comb.X_scaled_winsorized, val_df, labels_comb, fig_dir),
    ]
    for p in fig_paths:
        print(f"   Saved: {p.name}")

    summary = {
        "audit_red": audit_red,
        "audit_white": audit_white,
        "cophenetic_red": {k: round(v, 4) for k, v in cophenetic_scores.items()},
        "figures": [p.name for p in fig_paths],
    }
    with open(tbl_dir / "pipeline_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print("\nPipeline completed successfully!")
    return summary


if __name__ == "__main__":
    run_pipeline()
