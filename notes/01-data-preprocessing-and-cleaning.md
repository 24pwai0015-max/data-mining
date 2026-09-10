# Module 01: Data Preprocessing & Cleaning

Data preprocessing is a crucial step in the **Knowledge Discovery in Databases (KDD)** process. Real-world data is often incomplete, noisy, and inconsistent.

---

## 1. The KDD Process
1. **Data Cleaning:** Remove noise and inconsistent data.
2. **Data Integration:** Combine data from multiple sources.
3. **Data Selection:** Retrieve data relevant to the analysis task.
4. **Data Transformation:** Consolidate data into forms appropriate for mining (e.g., normalization, aggregation).
5. **Data Mining:** Apply intelligent methods to extract data patterns.
6. **Pattern Evaluation:** Identify truly interesting patterns representing knowledge.
7. **Knowledge Presentation:** Visualize and present extracted knowledge.

---

## 2. Handling Missing Values

Missing values occur due to faulty equipment, survey non-responses, or transmission errors.

### Missing Data Mechanisms
- **MCAR (Missing Completely at Random):** Probability of missingness is unrelated to any observed or unobserved data.
- **MAR (Missing at Random):** Missingness is related to observed data but not the missing value itself.
- **MNAR (Missing Not at Random):** Missingness depends on the unobserved value itself.

### Common Treatment Techniques

#### A. Deletion
- **Listwise (Row-wise):** Remove any record containing missing values (`df.dropna()`).
- **Column-wise:** Remove features with high missing rates (`df.drop(columns=[...])`).

#### B. Statistical Imputation
- **Mode Imputation:** Ideal for categorical features.
  ```python
  df['category'] = df['category'].fillna(df['category'].mode()[0])
  ```
- **Mean Imputation:** Best suited for symmetric numerical data without extreme outliers.
  ```python
  df['sales'] = df['sales'].fillna(df['sales'].mean())
  ```
- **Median Imputation:** Robust for skewed numerical features containing outliers.
  ```python
  df['rating'] = df['rating'].fillna(df['rating'].median())
  ```

#### C. Advanced Imputation
- **K-Nearest Neighbors (KNN Imputer):** Imputes based on the nearest neighboring samples.
- **Iterative / MICE (Multiple Imputation by Chained Equations):** Models each feature with missing values as a function of other features.

---

## 3. Key Pandas Operations for Cleaning

```python
# Check missing counts
df.isnull().sum()

# Check data summary & types
df.info()
df.describe()

# Fill missing values
df['col'].fillna(value, inplace=True)
```
