import time
from typing import Dict, List
import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI
from pydantic import BaseModel, Field

bundle = joblib.load("models/risk_model_bundle.joblib")
model = bundle["model"]
FEATURE_COLUMNS: List[str] = bundle["feature_columns"]
THRESHOLD: float = bundle["threshold"]
MODEL_METRICS: Dict[str, float] = bundle["metrics"]

explainer = shap.TreeExplainer(model)

app = FastAPI(
    title="Real-Time Fraud & Customer Churn Scoring API",
    description="Sub-50ms XGBoost risk scoring with SMOTE threshold tuning and SHAP explainability.",
    version="1.0.0",
)

class RiskRequest(BaseModel):
    account_age_days: int = Field(..., ge=0, example=45)
    tx_amount: float = Field(..., ge=0.0, example=620.50)
    tx_velocity_24h: int = Field(..., ge=0, example=7)
    failed_logins_7d: int = Field(..., ge=0, example=3)
    days_since_last_activity: float = Field(..., ge=0.0, example=28.0)
    support_tickets_30d: int = Field(..., ge=0, example=2)
    monthly_spend_delta_pct: float = Field(..., example=-42.5)
    is_foreign_ip: int = Field(..., ge=0, le=1, example=1)
    device_changed: int = Field(..., ge=0, le=1, example=1)

class FeatureContribution(BaseModel):
    feature: str
    value: float
    shap_impact: float

class RiskResponse(BaseModel):
    risk_probability: float
    is_high_risk: bool
    decision_threshold: float
    risk_tier: str
    inference_latency_ms: float
    top_shap_drivers: List[FeatureContribution]

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_metrics": MODEL_METRICS,
        "decision_threshold": THRESHOLD,
    }

@app.post("/predict", response_model=RiskResponse)
def predict_risk(payload: RiskRequest):
    t0 = time.perf_counter()

    row = pd.DataFrame([payload.model_dump()])[FEATURE_COLUMNS]
    prob = float(model.predict_proba(row)[0, 1])
    is_high_risk = prob >= THRESHOLD

    shap_vals = explainer.shap_values(row)[0]
    contributions = [
        FeatureContribution(
            feature=feat,
            value=float(row.iloc[0][feat]),
            shap_impact=round(float(val), 4),
        )
        for feat, val in zip(FEATURE_COLUMNS, shap_vals)
    ]
    contributions.sort(key=lambda x: abs(x.shap_impact), reverse=True)

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    if prob >= THRESHOLD:
        tier = "HIGH"
    elif prob >= THRESHOLD * 0.5:
        tier = "MEDIUM"
    else:
        tier = "LOW"

    return RiskResponse(
        risk_probability=round(prob, 4),
        is_high_risk=is_high_risk,
        decision_threshold=round(THRESHOLD, 4),
        risk_tier=tier,
        inference_latency_ms=latency_ms,
        top_shap_drivers=contributions[:5],
    )