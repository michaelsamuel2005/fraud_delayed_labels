"""
main.py — FastAPI real-time fraud scoring service.

Endpoints
---------
  POST /score          score a single transaction
  POST /score/batch    score up to 100 transactions
  GET  /health         liveness, live and shadow model versions
  GET  /metrics        latency quantiles and shadow agreement (Prometheus text)

Model versions (models/)
------------------------
  "c"  lgbm_velocity.txt  24 tabular + 18 velocity features. Promoted over "a"
                          under the pre-registered rule (src/pipeline_c.py).
  "a"  lgbm_champion.txt  24 tabular features (Project A champion).

Configuration (environment variables)
-------------------------------------
  MODEL_VERSION         live model: "c" (default) or "a".  Rollback = set "a"
                        and restart; every response reports the live version.
  SHADOW_MODEL_VERSION  model scored in shadow (default: the other version;
                        "none" disables shadow scoring).
  SHADOW_MODE           "request" (default): shadow-score only requests sent
                        with shadow=true;  "all": shadow-score every request;
                        "off": never.
  VELOCITY_STORE        "memory" (default) or "redis";  REDIS_URL for redis.
  T_ALLOW, T_PREVENT    optional threshold overrides for the live model.

Shadow deployment
-----------------
  The shadow model scores the same feature vector after the live decision is
  made.  Its score is returned for comparison and counted in /metrics
  (requests, decision agreement, mean absolute score difference) but never
  changes the decision.

Run locally:
  uvicorn app.main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import collections
import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, Optional

import lightgbm as lgb
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse

from app.feature_serving import _load_cat_mappings, feats_to_array, featurise_and_record
from app.models import BatchRequest, BatchResponse, Decision, HealthResponse, ScoreResponse, TransactionRequest
from app.velocity import InMemoryVelocityStore, RedisVelocityStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("fraud_service")

ROOT = Path(__file__).parent.parent

REGISTRY: Dict[str, Dict[str, Path]] = {
    "a": {"model": ROOT / "models" / "lgbm_champion.txt",
          "features": ROOT / "models" / "feature_names.json",
          "results": ROOT / "output" / "results.json"},
    "c": {"model": ROOT / "models" / "lgbm_velocity.txt",
          "features": ROOT / "models" / "feature_names_c.json",
          "results": ROOT / "output" / "results_c.json"},
}


def _default_live() -> str:
    return "c" if REGISTRY["c"]["model"].exists() else "a"


MODEL_VERSION = os.environ.get("MODEL_VERSION", _default_live()).lower().strip()
if MODEL_VERSION not in REGISTRY:
    raise RuntimeError(f"MODEL_VERSION must be one of {sorted(REGISTRY)}, got {MODEL_VERSION!r}")
_other = "a" if MODEL_VERSION == "c" else "c"
SHADOW_MODEL_VERSION = os.environ.get("SHADOW_MODEL_VERSION", _other).lower().strip()
if SHADOW_MODEL_VERSION in ("none", "", MODEL_VERSION) or SHADOW_MODEL_VERSION not in REGISTRY:
    SHADOW_MODEL_VERSION = "none"
SHADOW_MODE = os.environ.get("SHADOW_MODE", "request").lower().strip()


class LoadedModel:
    def __init__(self, version: str):
        paths = REGISTRY[version]
        if not paths["model"].exists():
            raise RuntimeError(f"Model file not found: {paths['model']}")
        self.version = version
        self.booster = lgb.Booster(model_file=str(paths["model"]))
        with open(paths["features"]) as f:
            self.feature_names = json.load(f)
        self.t_allow, self.t_prevent = 0.001, 0.5
        if paths["results"].exists():
            with open(paths["results"]) as f:
                thr = json.load(f).get("thresholds", {})
            self.t_allow   = float(thr.get("t_allow",   self.t_allow))
            self.t_prevent = float(thr.get("t_prevent", self.t_prevent))

    def score(self, feats: Dict[str, float]) -> float:
        X = feats_to_array(feats, self.feature_names).reshape(1, -1)
        return float(self.booster.predict(X)[0])

    def decide(self, score: float) -> Decision:
        if score >= self.t_prevent:
            return "PREVENT"
        if score < self.t_allow:
            return "ALLOW"
        return "REVIEW"


# ------------------------------------------------------------------ state
_start_time = time.time()
_live:   Optional[LoadedModel] = None
_shadow: Optional[LoadedModel] = None
_cat_mappings: dict = {}
_velocity_store = InMemoryVelocityStore()
_latency_hist: collections.deque = collections.deque(maxlen=10_000)
_shadow_lock = threading.Lock()
_shadow_stats = {"requests": 0, "agree": 0, "abs_diff_sum": 0.0}


def _startup() -> None:
    global _live, _shadow, _cat_mappings, _velocity_store
    _live = LoadedModel(MODEL_VERSION)
    if os.environ.get("T_ALLOW") and os.environ.get("T_PREVENT"):
        _live.t_allow, _live.t_prevent = float(os.environ["T_ALLOW"]), float(os.environ["T_PREVENT"])
    _shadow = LoadedModel(SHADOW_MODEL_VERSION) if SHADOW_MODEL_VERSION != "none" and SHADOW_MODE != "off" else None
    _cat_mappings = _load_cat_mappings()
    if os.environ.get("VELOCITY_STORE", "memory").lower() == "redis":
        _velocity_store = RedisVelocityStore(os.environ.get("REDIS_URL", "redis://localhost:6379/0"))
    else:
        _velocity_store = InMemoryVelocityStore()
    with _shadow_lock:
        _shadow_stats.update(requests=0, agree=0, abs_diff_sum=0.0)
    log.info(f"Live model {MODEL_VERSION!r} ({len(_live.feature_names)} features), "
             f"shadow {SHADOW_MODEL_VERSION!r} mode {SHADOW_MODE!r}; "
             f"t_allow={_live.t_allow:.4f} t_prevent={_live.t_prevent:.4f}")


@asynccontextmanager
async def _lifespan(app: FastAPI):
    _startup()
    yield


app = FastAPI(
    title="Fraud Scoring Service",
    description="Real-time fraud decisions: allow / review / prevent",
    version="1.1.0",
    lifespan=_lifespan,
)


# ------------------------------------------------------------------ scoring

def _score_one(tx: TransactionRequest) -> ScoreResponse:
    t0 = time.perf_counter_ns()
    feats = featurise_and_record(tx.model_dump(), _velocity_store, _cat_mappings)

    score = _live.score(feats)
    decision = _live.decide(score)

    shadow_score = None
    if _shadow is not None and (SHADOW_MODE == "all" or (SHADOW_MODE == "request" and tx.shadow)):
        shadow_score = _shadow.score(feats)
        with _shadow_lock:
            _shadow_stats["requests"] += 1
            _shadow_stats["agree"] += int(_shadow.decide(shadow_score) == decision)
            _shadow_stats["abs_diff_sum"] += abs(shadow_score - score)

    latency_ms = (time.perf_counter_ns() - t0) / 1e6
    _latency_hist.append(latency_ms)
    return ScoreResponse(
        decision=decision,
        score_champion=round(score, 6),
        score_challenger=round(shadow_score, 6) if shadow_score is not None else None,
        model_version=MODEL_VERSION,
        shadow_model_version=_shadow.version if shadow_score is not None else None,
        latency_ms=round(latency_ms, 3),
    )


@app.post("/score", response_model=ScoreResponse)
def score_one(tx: TransactionRequest):
    """Score one transaction and return the allow / review / prevent decision."""
    try:
        return _score_one(tx)
    except Exception as e:
        log.error(f"Scoring error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/score/batch", response_model=BatchResponse)
def score_batch(req: BatchRequest):
    """Score up to 100 transactions, in order."""
    if len(req.transactions) > 100:
        raise HTTPException(status_code=400, detail="Batch size limit is 100")
    t0 = time.perf_counter()
    results = [_score_one(tx) for tx in req.transactions]
    return BatchResponse(results=results, batch_size=len(results),
                         total_ms=round((time.perf_counter() - t0) * 1000, 2))


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok" if _live is not None else "degraded",
        model_version=MODEL_VERSION,
        shadow_model_version=_shadow.version if _shadow is not None else None,
        uptime_s=round(time.time() - _start_time, 1),
    )


@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    lines = []
    if _latency_hist:
        arr = np.array(list(_latency_hist))
        lines += [
            "# HELP fraud_latency_ms In-process scoring latency in milliseconds",
            "# TYPE fraud_latency_ms summary",
            f'fraud_latency_ms{{quantile="0.5"}} {np.percentile(arr, 50):.3f}',
            f'fraud_latency_ms{{quantile="0.9"}} {np.percentile(arr, 90):.3f}',
            f'fraud_latency_ms{{quantile="0.99"}} {np.percentile(arr, 99):.3f}',
            f"fraud_latency_ms_count {len(arr)}",
            f"fraud_latency_ms_sum {arr.sum():.3f}",
        ]
    else:
        lines.append("# No requests yet")
    with _shadow_lock:
        n = _shadow_stats["requests"]
        lines += [
            "# HELP fraud_shadow_requests Requests also scored by the shadow model",
            f"fraud_shadow_requests {n}",
            f"fraud_shadow_decision_agreement {(_shadow_stats['agree'] / n) if n else 0:.4f}",
            f"fraud_shadow_mean_abs_score_diff {(_shadow_stats['abs_diff_sum'] / n) if n else 0:.6f}",
        ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=False)
