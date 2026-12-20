"""
preprocessing.py
----------------
Prepares wine physicochemical data strictly for UNSUPERVISED clustering:
1. Removes exact duplicate records so identical samples do not bias pairwise distances.
2. Separates the 11 measured physicochemical attributes from the sensory `quality`
   score (and `wine_type` when combined), ensuring NO target label leaks into clustering.
3. Investigates extreme chemical outliers via IQR and applies gentle 1st-99th
   percentile Winsorization (capping) so extreme anomalies do not hijack top-level
   dendrogram merges while preserving 100% of unique wine records.
4. Applies Z-score Standardization (StandardScaler: mean = 0, std = 1) so every
   physicochemical measurement contributes equally to Euclidean distance.
"""

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler

from .data_loader import FEATURE_COLUMNS, TARGET_COLUMN


@dataclass
class PreprocessedWineData:
    """Container holding raw, cleaned, winsorized, and scaled representations."""

    df_raw: pd.DataFrame
    df_dedup: pd.DataFrame
    X_raw_features: pd.DataFrame
    X_winsorized: pd.DataFrame
    X_scaled_raw: np.ndarray
    X_scaled_winsorized: np.ndarray
    X_minmax_winsorized: np.ndarray
    scaler: StandardScaler
    capping_bounds: pd.DataFrame
    variance_comparison: pd.DataFrame


def preprocess_wine_data(
    df: pd.DataFrame,
    lower_q: float = 0.01,
    upper_q: float = 0.99,
) -> PreprocessedWineData:
    """Run the full unsupervised preprocessing pipeline on a wine DataFrame."""
    # Step 1: Remove exact duplicate rows
    df_dedup = df.drop_duplicates().reset_index(drop=True)

    # Step 2: Isolate purely unsupervised physicochemical inputs (exclude quality / wine_type)
    X_raw = df_dedup[FEATURE_COLUMNS].copy()

    # Step 3: Gentle 1st-99th percentile Winsorization to restrain extreme chemical outliers
    X_win = X_raw.copy()
    bound_rows = []
    for col in FEATURE_COLUMNS:
        lo = float(X_raw[col].quantile(lower_q))
        hi = float(X_raw[col].quantile(upper_q))
        n_low = int((X_raw[col] < lo).sum())
        n_high = int((X_raw[col] > hi).sum())
        X_win[col] = X_raw[col].clip(lower=lo, upper=hi)
        bound_rows.append(
            {
                "Feature": col,
                "Raw Min": round(float(X_raw[col].min()), 4),
                "1st Pct Cap": round(lo, 4),
                "99th Pct Cap": round(hi, 4),
                "Raw Max": round(float(X_raw[col].max()), 4),
                "Values Capped Low": n_low,
                "Values Capped High": n_high,
                "Skew Before": round(float(X_raw[col].skew()), 3),
                "Skew After": round(float(X_win[col].skew()), 3),
            }
        )
    capping_bounds = pd.DataFrame(bound_rows)

    # Step 4: Z-score standardization (and Min-Max for comparative verification)
    scaler_raw = StandardScaler()
    X_scaled_raw = scaler_raw.fit_transform(X_raw)

    scaler_win = StandardScaler()
    X_scaled_win = scaler_win.fit_transform(X_win)

    X_minmax_win = MinMaxScaler().fit_transform(X_win)

    # Step 5: Quantify variance share before vs. after Z-score normalization
    raw_vars = X_raw.var(ddof=0)
    raw_share = 100.0 * raw_vars / raw_vars.sum()
    scaled_vars = pd.Series(X_scaled_win.var(axis=0), index=FEATURE_COLUMNS)
    scaled_share = 100.0 * scaled_vars / scaled_vars.sum()

    variance_comparison = pd.DataFrame(
        {
            "Feature": FEATURE_COLUMNS,
            "Raw Std": [round(float(X_raw[c].std(ddof=0)), 4) for c in FEATURE_COLUMNS],
            "Raw Variance": [round(float(raw_vars[c]), 4) for c in FEATURE_COLUMNS],
            "Raw Variance Share (%)": [round(float(raw_share[c]), 3) for c in FEATURE_COLUMNS],
            "Scaled Variance Share (%)": [round(float(scaled_share[c]), 3) for c in FEATURE_COLUMNS],
        }
    ).sort_values("Raw Variance Share (%)", ascending=False).reset_index(drop=True)

    return PreprocessedWineData(
        df_raw=df,
        df_dedup=df_dedup,
        X_raw_features=X_raw,
        X_winsorized=X_win,
        X_scaled_raw=X_scaled_raw,
        X_scaled_winsorized=X_scaled_win,
        X_minmax_winsorized=X_minmax_win,
        scaler=scaler_win,
        capping_bounds=capping_bounds,
        variance_comparison=variance_comparison,
    )


def build_combined_dataset(df_red: pd.DataFrame, df_white: pd.DataFrame) -> pd.DataFrame:
    """
    Combine deduplicated Red and White datasets for a bonus unsupervised validation
    experiment. The `wine_type` column is stored strictly for post-hoc evaluation
    and is NEVER passed to the clustering algorithms.
    """
    r = df_red.drop_duplicates().copy()
    r["wine_type"] = "Red"
    w = df_white.drop_duplicates().copy()
    w["wine_type"] = "White"
    return pd.concat([r, w], ignore_index=True)
