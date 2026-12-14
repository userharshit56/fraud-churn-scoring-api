import os
import numpy as np
import pandas as pd

def generate_datasets(seed: int = 42):
    rng = np.random.default_rng(seed)
    os.makedirs("data", exist_ok=True)

    # 1. Transaction & Account Risk Dataset (25,000 rows, ~4.5% fraud/churn risk)
    n_samples = 25000
    account_age_days = rng.integers(1, 1825, size=n_samples)
    tx_amount = np.round(rng.lognormal(mean=4.2, sigma=1.1, size=n_samples), 2)
    tx_velocity_24h = rng.poisson(lam=2.2, size=n_samples)
    failed_logins_7d = rng.poisson(lam=0.4, size=n_samples)
    days_since_last_activity = rng.exponential(scale=12.0, size=n_samples).round(1)
    support_tickets_30d = rng.poisson(lam=0.35, size=n_samples)
    monthly_spend_delta_pct = np.round(rng.normal(loc=0.0, scale=28.0, size=n_samples), 1)
    is_foreign_ip = rng.binomial(1, 0.09, size=n_samples)
    device_changed = rng.binomial(1, 0.12, size=n_samples)

    logit = (
        -4.6
        + 0.0028 * np.clip(tx_amount - 150, 0, None)
        + 0.42 * np.clip(tx_velocity_24h - 3, 0, None)
        + 0.65 * failed_logins_7d
        + 0.045 * np.clip(days_since_last_activity - 14, 0, None)
        + 0.55 * support_tickets_30d
        - 0.022 * monthly_spend_delta_pct
        + 1.35 * is_foreign_ip
        + 1.15 * device_changed
        - 0.0012 * account_age_days
        + rng.normal(0, 0.45, size=n_samples)
    )
    prob = 1 / (1 + np.exp(-logit))
    is_high_risk = (rng.uniform(0, 1, size=n_samples) < prob).astype(int)

    df_risk = pd.DataFrame({
        "account_age_days": account_age_days,
        "tx_amount": tx_amount,
        "tx_velocity_24h": tx_velocity_24h,
        "failed_logins_7d": failed_logins_7d,
        "days_since_last_activity": days_since_last_activity,
        "support_tickets_30d": support_tickets_30d,
        "monthly_spend_delta_pct": monthly_spend_delta_pct,
        "is_foreign_ip": is_foreign_ip,
        "device_changed": device_changed,
        "is_high_risk": is_high_risk,
    })
    df_risk.to_csv("data/risk_events.csv", index=False)

    # 2. Monthly Customer Cohort Retention Dataset (12,000 customers across 12 cohorts)
    n_customers = 12000
    cohort_months = pd.date_range("2025-01-01", periods=12, freq="MS")
    assigned_cohorts = rng.choice(cohort_months, size=n_customers)
    records = []

    for cust_id, cohort_start in enumerate(assigned_cohorts, start=1):
        cohort_start = pd.Timestamp(cohort_start)
        cohort_idx = (cohort_start.year - 2025) * 12 + (cohort_start.month - 1)
        max_months = 12 - cohort_idx
        base_retention = 0.84 + 0.006 * cohort_idx
        active = True
        for m in range(max_months):
            if m == 0:
                records.append((cust_id, cohort_start.strftime("%Y-%m"), m))
            else:
                retain_prob = min(0.96, base_retention * (0.93 ** (m - 1)))
                if active and rng.uniform() < retain_prob:
                    records.append((cust_id, cohort_start.strftime("%Y-%m"), m))
                else:
                    active = False
                    break

    df_cohorts = pd.DataFrame(records, columns=["customer_id", "cohort_month", "months_since_signup"])
    df_cohorts.to_csv("data/cohort_activity.csv", index=False)

    pos_rate = df_risk["is_high_risk"].mean() * 100
    print(f"Saved data/risk_events.csv ({len(df_risk):,} rows | High-risk positive rate: {pos_rate:.2f}%)")
    print(f"Saved data/cohort_activity.csv ({len(df_cohorts):,} activity records across 12 cohorts)")

if __name__ == "__main__":
    generate_datasets()