"""Measure HTTP scoring latency percentiles and throughput."""
from __future__ import annotations

import argparse
import statistics
import time

import httpx


PAYLOAD = {
    "step": 250, "type": "TRANSFER", "amount": 123.45,
    "oldbalanceOrg": 1_000.00, "oldbalanceDest": 500.00,
}


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int((len(ordered) - 1) * p))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000/predict")
    parser.add_argument("--requests", type=int, default=200)
    args = parser.parse_args()
    latencies = []
    started = time.perf_counter()
    with httpx.Client(timeout=10.0) as client:
        for _ in range(args.requests):
            tick = time.perf_counter()
            response = client.post(args.url, json=PAYLOAD)
            response.raise_for_status()
            latencies.append((time.perf_counter() - tick) * 1000)
    elapsed = time.perf_counter() - started
    print({"requests": args.requests, "p50_ms": round(percentile(latencies, .50), 3),
           "p95_ms": round(percentile(latencies, .95), 3), "p99_ms": round(percentile(latencies, .99), 3),
           "mean_ms": round(statistics.mean(latencies), 3), "requests_per_second": round(args.requests / elapsed, 2)})


if __name__ == "__main__":
    main()
