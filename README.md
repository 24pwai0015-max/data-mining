# Data Mining

> Coursework, practical laboratory implementations, assignments, projects, and algorithms for 5th Semester Data Mining.

---

## 📁 Repository Structure

```text
data-mining/
├── .gitignore
├── README.md
├── requirements.txt                      # Core Python dependencies
├── labs/                                 # Weekly lab experiments & implementations
│   └── lab-01-data-cleaning/
│       └── lab01_data_cleaning.ipynb
├── assignments/                          # Course assignments & problem sets
│   └── README.md
├── datasets/                             # Datasets directory & documentation
│   └── README.md
├── projects/                             # Semester case studies & projects
│   ├── README.md
│   ├── 01-exploratory-data-analysis/
│   ├── 02-customer-segmentation-clustering/
│   └── 03-predictive-modeling/
├── personal-notes/                       # Personal study notes & revision materials
│   └── README.md
└── connections-to-ai-robotics/           # Cross-disciplinary systems mappings
    ├── sensor-data-mining-robotics.md
    └── feature-engineering-ai-agents.md
```

---

## 🧪 Laboratory Work

| Lab | Topic | Notebook / Code | Description |
| :--- | :--- | :--- | :--- |
| **Lab 01** | Data Preprocessing & Cleaning | [`lab01_data_cleaning.ipynb`](labs/lab-01-data-cleaning/lab01_data_cleaning.ipynb) | DataFrame creation & missing value imputation (Mean, Median, Mode) |

---

## 🤖 Connections to AI & Robotics

| Document | Domain | Focus Area |
| :--- | :--- | :--- |
| [`sensor-data-mining-robotics.md`](connections-to-ai-robotics/sensor-data-mining-robotics.md) | Robotics (ROS 2) | Telemetry mining, IMU/LiDAR anomaly detection, sensor streams |
| [`feature-engineering-ai-agents.md`](connections-to-ai-robotics/feature-engineering-ai-agents.md) | AI & Agents | Data cleaning for embeddings, clustering for vector retrieval (RAG) |

---

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- Jupyter Notebook / JupyterLab or Google Colab

### Local Setup
1. **Clone the repository:**
   ```bash
   git clone https://github.com/24pwai0015-max/data-mining.git
   cd data-mining
   ```

2. **(Optional) Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # macOS/Linux:
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch Jupyter:**
   ```bash
   jupyter lab
   ```

---

## 🛠️ Tech Stack & Libraries
- **Language:** Python
- **Data Manipulation:** NumPy, Pandas
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning / Mining:** Scikit-Learn
- **Environment:** Jupyter Notebook / Google Colab

---

## 📄 License
This repository is maintained for academic and educational purposes.
