import time
import numpy as np
import requests

URL = "http://127.0.0.1:8000/predict"

SAMPLE_PAYLOAD = {
    "account_age_days": 45,
    "tx_amount": 620.50,
    "tx_velocity_24h": 7,
    "failed_logins_7d": 3,
    "days_since_last_activity": 28.0,
    "support_tickets_30d": 2,
    "monthly_spend_delta_pct": -42.5,
    "is_foreign_ip": 1,
    "device_changed": 1,
}

def run_benchmark(n_requests: int = 200):
    # Warm-up requests
    for _ in range(10):
        requests.post(URL, json=SAMPLE_PAYLOAD, timeout=5)

    roundtrip_ms = []
    server_ms = []

    for _ in range(n_requests):
        t0 = time.perf_counter()
        resp = requests.post(URL, json=SAMPLE_PAYLOAD, timeout=5)
        resp.raise_for_status()
        roundtrip_ms.append((time.perf_counter() - t0) * 1000.0)
        server_ms.append(resp.json()["inference_latency_ms"])

    print(f"=== Latency Benchmark ({n_requests} sequential requests) ===")
    print(f"Model + SHAP Inference Latency -> p50: {np.percentile(server_ms, 50):.2f} ms | p95: {np.percentile(server_ms, 95):.2f} ms | p99: {np.percentile(server_ms, 99):.2f} ms")
    print(f"End-to-End HTTP Roundtrip      -> p50: {np.percentile(roundtrip_ms, 50):.2f} ms | p95: {np.percentile(roundtrip_ms, 95):.2f} ms")

if __name__ == "__main__":
    run_benchmark()