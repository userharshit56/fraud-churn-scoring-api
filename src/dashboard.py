import time
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import requests
import shap
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Real-Time Fraud & Churn Scoring Engine",
    layout="wide",
)

@st.cache_resource
def load_local_engine():
    bundle = joblib.load("models/risk_model_bundle.joblib")
    explainer = shap.TreeExplainer(bundle["model"])
    return bundle, explainer

def score_in_process(payload: dict):
    bundle, explainer = load_local_engine()
    model = bundle["model"]
    feature_cols = bundle["feature_columns"]
    threshold = bundle["threshold"]

    t0 = time.perf_counter()
    row = pd.DataFrame([payload])[feature_cols]
    prob = float(model.predict_proba(row)[0, 1])
    shap_vals = explainer.shap_values(row)[0]

    contributions = [
        {
            "feature": feat,
            "value": float(row.iloc[0][feat]),
            "shap_impact": round(float(val), 4),
        }
        for feat, val in zip(feature_cols, shap_vals)
    ]
    contributions.sort(key=lambda x: abs(x["shap_impact"]), reverse=True)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    if prob >= threshold:
        tier = "HIGH"
    elif prob >= threshold * 0.5:
        tier = "MEDIUM"
    else:
        tier = "LOW"

    return {
        "risk_probability": round(prob, 4),
        "is_high_risk": prob >= threshold,
        "decision_threshold": round(threshold, 4),
        "risk_tier": tier,
        "inference_latency_ms": latency_ms,
        "top_shap_drivers": contributions[:5],
    }

st.title("Real-Time Fraud & Customer Churn Scoring Engine")
st.caption("XGBoost + SMOTE Threshold Tuning | <50ms Inference | TreeSHAP Explainability & Cohort Retention")

# Use FastAPI if running locally, otherwise use cached in-process engine for Streamlit Cloud
use_api = False
try:
    health = requests.get(f"{API_URL}/health", timeout=0.6).json()
    metrics = health["model_metrics"]
    use_api = True
except Exception:
    bundle, _ = load_local_engine()
    metrics = bundle["metrics"]

m1, m2, m3, m4 = st.columns(4)
m1.metric("Holdout PR-AUC", f"{metrics['pr_auc']:.4f}")
m2.metric("Holdout ROC-AUC", f"{metrics['roc_auc']:.4f}")
m3.metric("Tuned F1 Threshold", f"{metrics['best_threshold']:.4f}")
m4.metric("F1 @ Tuned Threshold", f"{metrics['f1']:.4f}")

st.divider()

# Sidebar inputs for live risk scoring
st.sidebar.header("Live Account / Transaction Signals")
account_age_days = st.sidebar.slider("Account Age (days)", 1, 1825, 45)
tx_amount = st.sidebar.number_input("Transaction Amount ($)", min_value=0.0, max_value=10000.0, value=620.50, step=10.0)
tx_velocity_24h = st.sidebar.slider("24h Transaction Velocity", 0, 25, 7)
failed_logins_7d = st.sidebar.slider("Failed Logins (7d)", 0, 15, 3)
days_since_last_activity = st.sidebar.slider("Days Since Last Activity", 0.0, 90.0, 28.0, step=0.5)
support_tickets_30d = st.sidebar.slider("Support Tickets (30d)", 0, 10, 2)
monthly_spend_delta_pct = st.sidebar.slider("Monthly Spend Delta (%)", -100.0, 150.0, -42.5, step=1.0)
is_foreign_ip = int(st.sidebar.checkbox("Foreign IP Address", value=True))
device_changed = int(st.sidebar.checkbox("New / Unrecognized Device", value=True))

payload = {
    "account_age_days": account_age_days,
    "tx_amount": tx_amount,
    "tx_velocity_24h": tx_velocity_24h,
    "failed_logins_7d": failed_logins_7d,
    "days_since_last_activity": days_since_last_activity,
    "support_tickets_30d": support_tickets_30d,
    "monthly_spend_delta_pct": monthly_spend_delta_pct,
    "is_foreign_ip": is_foreign_ip,
    "device_changed": device_changed,
}

if use_api:
    resp = requests.post(f"{API_URL}/predict", json=payload, timeout=5).json()
else:
    resp = score_in_process(payload)

left_col, right_col = st.columns([1, 1.1])

with left_col:
    st.subheader("1. Real-Time Risk Decision & SHAP Drivers")
    c1, c2, c3 = st.columns(3)
    c1.metric("Risk Probability", f"{resp['risk_probability'] * 100:.1f}%")
    c2.metric("Decision Tier", resp["risk_tier"])
    c3.metric("Inference Latency", f"{resp['inference_latency_ms']:.2f} ms")

    if resp["is_high_risk"]:
        st.error(f"FLAGGED HIGH RISK (Probability {resp['risk_probability']:.4f} >= Tuned Threshold {resp['decision_threshold']:.4f})")
    else:
        st.success(f"CLEARED / LOW RISK (Probability {resp['risk_probability']:.4f} < Tuned Threshold {resp['decision_threshold']:.4f})")

    shap_df = pd.DataFrame(resp["top_shap_drivers"]).iloc[::-1]
    fig_shap, ax_shap = plt.subplots(figsize=(6.5, 3.6))
    colors = ["#d9534f" if val > 0 else "#2b7bba" for val in shap_df["shap_impact"]]
    ax_shap.barh(shap_df["feature"], shap_df["shap_impact"], color=colors)
    ax_shap.axvline(0, color="#666666", linewidth=0.9)
    ax_shap.set_xlabel("SHAP Log-Odds Contribution (+ increases risk, - reduces risk)")
    ax_shap.set_title("Top Local Feature Explanations (TreeSHAP)")
    plt.tight_layout()
    st.pyplot(fig_shap)

with right_col:
    st.subheader("2. Monthly Customer Cohort Retention Curves")
    df_cohorts = pd.read_csv("data/cohort_activity.csv")
    cohort_counts = (
        df_cohorts.groupby(["cohort_month", "months_since_signup"])["customer_id"]
        .nunique()
        .unstack(fill_value=0)
    )
    cohort_sizes = cohort_counts[0]
    retention_pct = cohort_counts.div(cohort_sizes, axis=0) * 100.0

    for idx, cohort_label in enumerate(retention_pct.index):
        valid_months = len(retention_pct.index) - idx
        retention_pct.iloc[idx, valid_months:] = float("nan")

    fig_ret, ax_ret = plt.subplots(figsize=(6.5, 3.6))
    for cohort_label in retention_pct.index[::2]:
        series = retention_pct.loc[cohort_label].dropna()
        ax_ret.plot(series.index, series.values, marker="o", linewidth=1.8, label=cohort_label)

    ax_ret.set_xlabel("Months Since Signup")
    ax_ret.set_ylabel("Active Customer Retention (%)")
    ax_ret.set_ylim(0, 105)
    ax_ret.grid(True, linestyle="--", alpha=0.4)
    ax_ret.legend(title="Signup Cohort", fontsize=8, ncol=2)
    ax_ret.set_title("Cohort Retention Decay Curves (2025 Cohorts)")
    plt.tight_layout()
    st.pyplot(fig_ret)

st.subheader("Full Monthly Cohort Retention Matrix (%)")
st.dataframe(retention_pct.round(1), use_container_width=True)