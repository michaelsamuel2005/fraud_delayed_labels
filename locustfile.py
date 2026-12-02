"""
locustfile.py — load test for the fraud scoring service.

Runs 50 concurrent users, each hitting /score with realistic synthetic
transactions.  Reports median and p99 latency against the 300 ms SLA.

Usage (local, service already running on :8000):
    pip install locust
    locust -f locustfile.py --host http://localhost:8000 \\
           --headless --users 50 --spawn-rate 10 --run-time 60s

The script also runs stand-alone via run_load_test() if locust is unavailable:
    python3 locustfile.py
"""

from __future__ import annotations

import json
import os
import random
import string
import time
from datetime import datetime, timezone, timedelta
from typing import List

# ------------------------------------------------------------------ sample data

MERCHANTS   = [f"Merchant_{i}" for i in range(100)]
CATEGORIES  = ["grocery", "gas_station", "online_retail", "restaurant", "pharmacy"]
POS_MODES   = ["05", "02", "90", "10"]
TX_TYPES    = ["PURCHASE", "REVERSAL", "ADDRESS_VERIFICATION"]
COUNTRIES   = ["US", "GB", "CA", "AU", "DE"]


def _random_tx(ts: datetime | None = None) -> dict:
    if ts is None:
        ts = datetime.now(tz=timezone.utc) - timedelta(seconds=random.randint(0, 3600))
    return {
        "customerId":               f"C{random.randint(1, 10000):05d}",
        "cardLast4Digits":          f"{random.randint(1000, 9999)}",
        "merchantName":             random.choice(MERCHANTS),
        "transactionDateTime":      ts.isoformat(),
        "transactionAmount":        round(random.uniform(1.0, 500.0), 2),
        "creditLimit":              round(random.uniform(1000.0, 10000.0), 2),
        "availableMoney":           round(random.uniform(100.0, 5000.0), 2),
        "currentBalance":           round(random.uniform(0.0, 2000.0), 2),
        "cardPresent":              random.choice([True, False]),
        "expirationDateKeyInMatch": random.choice([True, False]),
        "posOnPremises":            random.choice([True, False]),
        "recurringAuthInd":         random.choice([True, False]),
        "cardCVV":                  f"{random.randint(100, 999)}",
        "enteredCVV":               f"{random.randint(100, 999)}",
        "merchantCategoryCode":     random.choice(CATEGORIES),
        "posEntryMode":             random.choice(POS_MODES),
        "posConditionCode":         random.choice(["00", "01"]),
        "transactionType":          random.choice(TX_TYPES),
        "acqCountry":               random.choice(COUNTRIES),
        "merchantCountryCode":      random.choice(COUNTRIES),
        "shadow":                   False,
    }


# ------------------------------------------------------------------ locust task

try:
    from locust import HttpUser, task, between, events
    import locust.stats

    class FraudScorerUser(HttpUser):
        """
        Simulates a payment gateway calling /score for each transaction.
        Wait 0–100 ms between requests (simulates ~10 RPS per user).
        """
        wait_time = between(0.0, 0.1)

        @task(10)
        def score_single(self):
            payload = _random_tx()
            with self.client.post(
                "/score",
                json=payload,
                catch_response=True,
            ) as resp:
                if resp.status_code != 200:
                    resp.failure(f"HTTP {resp.status_code}: {resp.text[:200]}")
                else:
                    data = resp.json()
                    if data.get("decision") not in ("ALLOW", "REVIEW", "PREVENT"):
                        resp.failure(f"Invalid decision: {data.get('decision')}")
                    else:
                        resp.success()

        @task(1)
        def health_check(self):
            self.client.get("/health")

        @task(1)
        def metrics_check(self):
            self.client.get("/metrics")

    @events.quitting.add_listener
    def _report_sla(environment, **kwargs):
        """Print a summary with median and p99 against the 300 ms SLA."""
        stats = environment.runner.stats.total
        p50  = stats.get_response_time_percentile(0.50) or 0
        p99  = stats.get_response_time_percentile(0.99) or 0
        sla  = 300  # ms
        pass_p50  = "✅" if p50  <= sla else "❌"
        pass_p99  = "✅" if p99  <= sla else "❌"
        rps  = stats.current_rps
        fail = stats.fail_ratio * 100

        print("\n" + "─"*60)
        print("  Load test summary")
        print("─"*60)
        print(f"  Requests:         {stats.num_requests:,}")
        print(f"  Failures:         {stats.num_failures:,}  ({fail:.1f}%)")
        print(f"  Throughput:       {rps:.1f} RPS")
        print(f"  Median latency:   {p50:5.0f} ms  {pass_p50}  (SLA: {sla} ms)")
        print(f"  p99 latency:      {p99:5.0f} ms  {pass_p99}  (SLA: {sla} ms)")
        print("─"*60)

        sla_met = p50 <= sla and p99 <= sla
        if not sla_met:
            environment.process_exit_code = 1

except ImportError:
    pass   # locust not available; stand-alone mode below


# ------------------------------------------------------------------ stand-alone runner

def run_load_test(
    host: str = "http://localhost:8000",
    n_requests: int = 500,
    concurrency: int = 10,
) -> dict:
    """
    Minimal stand-alone load test using urllib (no locust required).
    Returns a summary dict with p50, p99, and SLA verdict.
    """
    import urllib.request
    import urllib.error
    import concurrent.futures

    headers = {"Content-Type": "application/json"}
    latencies: list[float] = []
    failures: int = 0

    def _one() -> float:
        payload = json.dumps(_random_tx()).encode()
        t0 = time.perf_counter()
        try:
            req = urllib.request.Request(f"{host}/score", data=payload, headers=headers)
            with urllib.request.urlopen(req, timeout=5) as resp:
                body = json.loads(resp.read())
                if body.get("decision") not in ("ALLOW", "REVIEW", "PREVENT"):
                    raise ValueError(f"Bad decision: {body.get('decision')}")
        except Exception:
            nonlocal failures
            failures += 1
            return 9999.0
        return (time.perf_counter() - t0) * 1000

    # Warmup: 20 sequential requests so the model's JIT is primed
    print("  Warming up service (20 requests)...")
    for _ in range(20):
        _one()

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        latencies = list(pool.map(lambda _: _one(), range(n_requests)))

    good = [l for l in latencies if l < 9000]
    if not good:
        return {"error": "All requests failed"}

    arr = sorted(good)
    p50 = arr[int(len(arr) * 0.50)]
    p99 = arr[int(len(arr) * 0.99)]
    sla = 300

    p95 = arr[int(len(arr) * 0.95)]
    result = {
        "host":        host,
        "concurrency": concurrency,
        "warmup_requests": 20,
        "n_requests":  n_requests,
        "n_failures":  failures,
        "fail_pct":    round(failures / n_requests * 100, 1),
        "median_ms":   round(p50, 1),
        "p95_ms":      round(p95, 1),
        "p99_ms":      round(p99, 1),
        "max_ms":      round(arr[-1], 1),
        "sla_ms":      sla,
        "p50_sla_met": p50 <= sla,
        "p99_sla_met": p99 <= sla,
        "sla_verdict": "PASS" if p50 <= sla and p99 <= sla else "FAIL",
    }

    print("\n" + "─"*55)
    print("  Stand-alone load test results")
    print("─"*55)
    print(f"  Requests:        {n_requests}  ({failures} failed)")
    print(f"  Median latency:  {p50:6.1f} ms  "
          f"{'✅' if p50 <= sla else '❌'}  (SLA: {sla} ms)")
    print(f"  p99 latency:     {p99:6.1f} ms  "
          f"{'✅' if p99 <= sla else '❌'}  (SLA: {sla} ms)")
    print(f"  Verdict:         {result['sla_verdict']}")
    print("─"*55)
    return result


if __name__ == "__main__":
    import sys
    host = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    out = sys.argv[3] if len(sys.argv) > 3 else None
    result = run_load_test(host=host, n_requests=n, concurrency=20)
    if out:
        with open(out, "w") as f:
            json.dump(result, f, indent=2)
    sys.exit(0 if result.get("sla_verdict") == "PASS" else 1)
