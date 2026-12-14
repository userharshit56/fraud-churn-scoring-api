# Real-Time Fraud & Customer Churn Scoring API

End-to-end machine learning scoring service and analytics dashboard built with **XGBoost**, **SMOTE**, **SHAP**, **FastAPI**, and **Streamlit**.

## Key Engineering Highlights
- **Imbalanced Learning & Threshold Optimization:** Trained on 25,000 transaction/account risk events (2.72% positive class rate) using leakage-free **SMOTE** oversampling strictly inside the training split and Precision-Recall curve threshold tuning (`0.6887` tuned threshold).
- **Sub-50ms Real-Time Inference:** Serves predictions and per-request **TreeSHAP** feature explanations via FastAPI with **4.93 ms p50** and **9.35 ms p95** model inference latency (200-request sequential benchmark).
- **Interactive Explainability & Cohort Analytics:** Streamlit dashboard providing live what-if risk scoring, local SHAP feature attribution charts, and 12-month customer cohort retention curves across 39,035 activity records.

## Project Structure
```text
fraud-churn-scoring-api/
├── data/
│   ├── generate_data.py        # Reproducible imbalanced risk + cohort retention data generator
│   ├── risk_events.csv         # 25,000 transaction/account risk records
│   └── cohort_activity.csv     # 39,035 monthly cohort retention records
├── models/
│   └── risk_model_bundle.joblib
├── src/
│   ├── train.py                # Stratified split, SMOTE, XGBoost & PR-threshold tuning
│   ├── api.py                  # FastAPI /predict & /health endpoints with TreeSHAP
│   └── dashboard.py            # Streamlit live risk scorer, SHAP plot & cohort matrix
├── tests/
│   └── benchmark_latency.py    # 200-request p50/p95/p99 latency verification
├── Dockerfile
└── requirements.txt 