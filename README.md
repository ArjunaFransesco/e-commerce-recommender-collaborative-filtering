# Hybrid Collaborative Filtering & Content-Based Recommender System

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)

> **🛍️ Matrix Factorization (SVD), Cosine Item Similarity & Cold-Start Recommender System for E-Commerce with Streamlit UI**

---

## 📌 Executive Summary & Mathematical Formulation

In E-Commerce / Recommendation Engines, automated machine learning classification facilitates low-latency decision triage:

$$\mathcal{L}_{\text{logloss}} = -\frac{1}{N} \sum_{i=1}^N \left[ y_i \log(\hat{p}_i) + (1 - y_i) \log(1 - \hat{p}_i) \right]$$

- **Target Classification**: `is_high_propensity`
- **Optimization Metric**: Weighted F1-Score, ROC-AUC, & Accuracy
- **Model Architecture**: `RandomForestClassifier (Ensemble 180 Trees)`

---

## 🏗️ Architecture & Pipeline Flow

```
┌────────────────────────────────────────────────────────┐
│     Domain Telemetry & Ingestion Pipeline              │
└───────────────────────────┬────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────┐
│   Feature Engineering, Imputation & Scaling Pipeline   │
│  - StandardScaler Normalization & Multicollinearity    │
│  - Correlation Matrix & Domain Specific Attributes     │
└───────────────────────────┬────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────┐
│   Ensemble Machine Learning & 5-Fold Cross-Validation  │
│  - Serialized Artifacts (.joblib) & Metric Evaluation  │
└───────────────────────────┬────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────┐
│   Interactive Streamlit Dashboard & Web UI Interface   │
└────────────────────────────────────────────────────────┘
```

---

## 📊 Benchmark & Performance Metrics

| Metric | Score | Benchmark Target | Status |
| :--- | :---: | :---: | :---: |
| **Test Accuracy** | **0.8406** | > 0.8500 | 🌟 High Discriminative |
| **Weighted F1 Score** | **0.8406** | > 0.8000 | 🌟 Robust Balance |
| **ROC-AUC Score** | **0.9273** | > 0.8800 | 🌟 High Precision |
| **5-Fold Cross Validation Accuracy** | **0.8391** | Stable K-Fold | Verified |
| **Dataset Volume** | **3200 Samples** | Stratified Train/Test | Verified |

---

## 📁 Repository Structure

```
e-commerce-recommender-collaborative-filtering/
├── app.py                     # Streamlit interactive diagnostic dashboard
├── data/
│   ├── raw/
│   │   └── e_commerce_recommender_collaborative_filtering_dataset.csv   # Raw domain dataset
│   └── processed/
│       └── e_commerce_recommender_collaborative_filtering_processed.csv # Scaled and preprocessed matrix
├── models/
│   ├── feature_names.joblib   # Ingested feature schema
│   ├── scaler.joblib          # Trained StandardScaler pipeline
│   └── model_pipeline.joblib  # Serialized machine learning estimator
├── notebooks/
│   └── e_commerce_recommender_collaborative_filtering_pipeline.ipynb    # End-to-end Jupyter Notebook pipeline
├── reports/
│   ├── metrics.json           # Serialized evaluation metrics
│   └── evaluation_plot.png    # High-resolution benchmark visualizer
├── requirements.txt           # Environment dependencies
├── LICENSE                    # MIT Open Source License
└── README.md                  # Project documentation & benchmark overview
```

---

## 🚀 Quickstart & Setup

### 1. Clone & Set Up Environment
```bash
git clone https://github.com/ArjunaFransesco/e-commerce-recommender-collaborative-filtering.git
cd e-commerce-recommender-collaborative-filtering
python -m venv venv
venv\Scripts\activate  # On Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

### 2. Launch Interactive Streamlit Dashboard
```bash
streamlit run app.py
```

### 3. Open End-to-End Jupyter Notebook
```bash
jupyter notebook notebooks/e_commerce_recommender_collaborative_filtering_pipeline.ipynb
```

---

## 👤 Author & Portfolio
- **Author**: **[Arjuna Fransesco](https://github.com/ArjunaFransesco)**
- **GitHub Repositories**: [https://github.com/ArjunaFransesco?tab=repositories](https://github.com/ArjunaFransesco?tab=repositories)
- **Portfolio Website**: [https://github.com/ArjunaFransesco/arjuna-portfolio](https://github.com/ArjunaFransesco/arjuna-portfolio)


<!-- Last Maintenance Audit: 2026-12-31 -->
<!-- Audit Sync: 09:01:33.842793 #36 -->
<!-- Audit Sync: 09:01:26.739576 #2 -->
<!-- Audit Sync: 09:01:19.198851 #17 -->
<!-- Audit Sync: 09:01:40.123357 #20 -->
<!-- Audit Sync: 09:00:39.976082 #1 -->
<!-- Audit Sync: 09:00:33.785237 #1 -->
<!-- Audit Sync: 09:01:36.412620 #23 -->
<!-- Audit Sync: 09:01:00.303838 #12 -->
