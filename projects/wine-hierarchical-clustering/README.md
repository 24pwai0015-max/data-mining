# Wine Sample Grouping with Hierarchical Clustering (Project ID: `I22`)

> **DS-206 Data Mining — Final Individual Project**  
> **Student:** Muhammad Arsalan (`24PWAI0015`)  
> **Department:** Artificial Intelligence & Data Science, UET Peshawar (5th Semester)  
> **Instructor:** Mr. Hasnain Shakeel  
> **Dataset:** [UCI Machine Learning Repository — Wine Quality (ID: 186)](https://archive.ics.uci.edu/dataset/186/wine+quality)

---

## Project Overview

This project applies bottom-up **Agglomerative Hierarchical Clustering** to group Portuguese *Vinho Verde* wine samples using strictly unsupervised physicochemical measurements (11 laboratory features; sensory `quality` and `wine_type` are excluded from all clustering inputs and reserved strictly for post-hoc evaluation).

We systematically compare the three required linkage methods—**Single**, **Complete**, and **Average (UPGMA)**—alongside **Ward's linkage** as a Lecture 10–11 benchmark, evaluate cluster quality across $K = 2 \dots 8$ using **Silhouette Score**, **Cophenetic Correlation Coefficient ($r$)**, **Davies–Bouldin Index**, and **Calinski–Harabasz Index**, interpret discovered wine personas via PCA and Z-score heatmaps, and perform a bonus cross-variety unsupervised validation on **5,320 combined Red + White wines**.

---

## Key Results at a Glance

| Linkage (Red Wine, $n = 1,359$, $K = 3$) | Cophenetic $r$ | Silhouette | Davies–Bouldin | Calinski–Harabasz | Cluster Sizes | Bonus Red+White Purity ($n = 5,320$, $K = 2$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Single** *(Required)* | 0.6907 | 0.3534* | 0.670 | 8.72 | `[1355, 2, 2]` | 74.45% (ARI = 0.000) |
| **Complete** *(Required — Best Balanced)* | 0.5716 | **0.2236** | 1.854 | **143.64** | **`[1092, 177, 90]`** | **87.09% (ARI = 0.534)** |
| **Average** *(Required — Highest Fidelity)* | **0.7547** | 0.3650 | 1.063 | 108.39 | `[1300, 35, 24]` | 74.45% (ARI = 0.000) |
| **Ward** *(Lecture 10–11 Benchmark)* | 0.4205 | 0.1398 | 2.072 | **218.73** | `[488, 454, 417]` | **97.14% (ARI = 0.883)** |

*\*Single linkage's Silhouette score is artificially inflated by extreme chaining (99.7% of wines merged into one cluster).*

---

## Directory Structure & Deliverables

```text
wine-hierarchical-clustering/
├── main.py                                                          # Reproducible end-to-end Python pipeline
├── Wine_Hierarchical_Clustering.ipynb                               # Fully executed Jupyter Notebook with embedded charts
├── VIVA_PREPARATION_GUIDE.md                                        # Individual viva Q&A defense guide
├── README.md                                                        # Project documentation
├── data/
│   ├── winequality-red.csv                                          # Official UCI Red Wine dataset (1,599 rows)
│   ├── winequality-white.csv                                        # Official UCI White Wine dataset (4,898 rows)
│   ├── winequality.names                                            # Official UCI attribute documentation
│   └── winequality_red_cleaned_clustered.csv                        # Cleaned (1,359 unique) + cluster assignments
├── src/
│   ├── data_loader.py                                               # UCI loader & data-quality audit
│   ├── preprocessing.py                                             # Deduplication, 1–99% Winsorization, Z-score scaling
│   ├── clustering.py                                                # Single/Complete/Average/Ward linkage, metrics, profiles
│   └── visualization.py                                             # 10 publication-grade 300-DPI charts
├── outputs/
│   ├── figures/                                                     # 10 high-resolution PNG figures (fig01–fig10)
│   └── tables/                                                      # 13 exported CSV tables + pipeline_summary.json
└── report/
    ├── generate_report.py                                           # Reproducible PDF report generator (ReportLab)
    └── Muhammad_Arsalan_24PWAI0015_Data_Mining_Project_Report.pdf   # Final 15-page, 14-section PDF report
```

---

## How to Run

```bash
cd "projects/wine-hierarchical-clustering"

# 1. Execute the complete clustering, profiling, and visualization pipeline
python main.py

# 2. (Optional) Regenerate the 14-section PDF report from exported tables & figures
python report/generate_report.py

# 3. Launch the interactive Streamlit localhost demo dashboard (http://localhost:8501)
streamlit run app.py

# 4. (Optional) Open the interactive notebook in Jupyter / VS Code
# Wine_Hierarchical_Clustering.ipynb
```

---

## References
- Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009). Modeling wine preferences by data mining from physicochemical properties. *Decision Support Systems*, 47(4), 547–553.
- UCI Machine Learning Repository — Wine Quality Dataset: https://archive.ics.uci.edu/dataset/186/wine+quality
