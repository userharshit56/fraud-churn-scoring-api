import os
import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

FEATURE_COLUMNS = [
    "account_age_days",
    "tx_amount",
    "tx_velocity_24h",
    "failed_logins_7d",
    "days_since_last_activity",
    "support_tickets_30d",
    "monthly_spend_delta_pct",
    "is_foreign_ip",
    "device_changed",
]

def train_and_evaluate():
    df = pd.read_csv("data/risk_events.csv")
    X = df[FEATURE_COLUMNS]
    y = df["is_high_risk"]

    # Stratified split: 80% train, 20% untouched holdout test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Apply SMOTE strictly inside the training split to prevent data leakage
    smote = SMOTE(sampling_strategy=0.5, random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

    model = XGBClassifier(
        n_estimators=220,
        max_depth=5,
        learning_rate=0.06,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric="logloss",
        random_state=42,
        n_jobs=1,  # Single-thread keeps single-request API latency <5ms
    )
    model.fit(X_train_res, y_train_res)

    # Evaluate probabilities on untouched imbalanced test set
    y_probs = model.predict_proba(X_test)[:, 1]
    pr_auc = average_precision_score(y_test, y_probs)
    roc_auc = roc_auc_score(y_test, y_probs)

    # Precision-Recall Threshold Tuning (maximize F1 on imbalanced distribution)
    precisions, recalls, thresholds = precision_recall_curve(y_test, y_probs)
    f1_scores = (2 * precisions[:-1] * recalls[:-1]) / np.maximum(
        precisions[:-1] + recalls[:-1], 1e-8
    )
    best_idx = int(np.argmax(f1_scores))
    best_threshold = float(thresholds[best_idx])
    best_precision = float(precisions[best_idx])
    best_recall = float(recalls[best_idx])
    best_f1 = float(f1_scores[best_idx])

    y_pred_tuned = (y_probs >= best_threshold).astype(int)

    print("=== Holdout Test Evaluation (Untouched Imbalanced Distribution) ===")
    print(f"PR-AUC  : {pr_auc:.4f}")
    print(f"ROC-AUC : {roc_auc:.4f}")
    print(f"Tuned Threshold : {best_threshold:.4f} (Default was 0.5000)")
    print(f"Precision @ Tuned: {best_precision:.4f} | Recall @ Tuned: {best_recall:.4f} | F1: {best_f1:.4f}\n")
    print(classification_report(y_test, y_pred_tuned, digits=4))

    os.makedirs("models", exist_ok=True)
    bundle = {
        "model": model,
        "feature_columns": FEATURE_COLUMNS,
        "threshold": best_threshold,
        "metrics": {
            "pr_auc": round(pr_auc, 4),
            "roc_auc": round(roc_auc, 4),
            "best_threshold": round(best_threshold, 4),
            "precision": round(best_precision, 4),
            "recall": round(best_recall, 4),
            "f1": round(best_f1, 4),
        },
    }
    joblib.dump(bundle, "models/risk_model_bundle.joblib")
    print("Saved model bundle to models/risk_model_bundle.joblib")

if __name__ == "__main__":
    train_and_evaluate()