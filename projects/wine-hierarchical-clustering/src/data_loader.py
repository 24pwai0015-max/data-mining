"""
data_loader.py
--------------
Loads the official UCI Machine Learning Repository Wine Quality datasets
(Red Wine and White Wine) and computes an initial data-quality audit.

Dataset Source:
    Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009).
    Wine Quality [Dataset]. UCI Machine Learning Repository.
    https://archive.ics.uci.edu/dataset/186/wine+quality
"""

from pathlib import Path
import pandas as pd


FEATURE_COLUMNS = [
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
]

TARGET_COLUMN = "quality"


def load_wine_datasets(data_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the Red and White UCI Wine Quality CSV files (semicolon-delimited)."""
    data_path = Path(data_dir)
    red_path = data_path / "winequality-red.csv"
    white_path = data_path / "winequality-white.csv"

    if not red_path.exists():
        raise FileNotFoundError(f"Red wine dataset not found at: {red_path}")
    if not white_path.exists():
        raise FileNotFoundError(f"White wine dataset not found at: {white_path}")

    df_red = pd.read_csv(red_path, sep=";")
    df_white = pd.read_csv(white_path, sep=";")
    return df_red, df_white


def audit_dataset(df: pd.DataFrame, name: str = "Dataset") -> dict:
    """Return a structured data-quality audit dictionary for reporting."""
    n_rows, n_cols = df.shape
    missing_total = int(df.isna().sum().sum())
    exact_duplicates = int(df.duplicated().sum())
    feature_duplicates = int(df.duplicated(subset=FEATURE_COLUMNS).sum())

    return {
        "dataset": name,
        "raw_rows": n_rows,
        "columns": n_cols,
        "feature_count": len(FEATURE_COLUMNS),
        "missing_values": missing_total,
        "exact_duplicate_rows": exact_duplicates,
        "feature_only_duplicates": feature_duplicates,
        "unique_rows": n_rows - exact_duplicates,
    }


def descriptive_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute comprehensive descriptive statistics and IQR outlier counts."""
    rows = []
    for col in FEATURE_COLUMNS + [TARGET_COLUMN]:
        s = df[col]
        q1 = s.quantile(0.25)
        q3 = s.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        n_out = int(((s < lower) | (s > upper)).sum())
        rows.append(
            {
                "Feature": col,
                "Mean": round(float(s.mean()), 4),
                "Std": round(float(s.std()), 4),
                "Min": round(float(s.min()), 4),
                "Q1 (25%)": round(float(q1), 4),
                "Median": round(float(s.median()), 4),
                "Q3 (75%)": round(float(q3), 4),
                "Max": round(float(s.max()), 4),
                "Skewness": round(float(s.skew()), 3),
                "IQR Outliers": n_out,
                "Outlier %": round(100.0 * n_out / len(df), 2),
            }
        )
    return pd.DataFrame(rows)
