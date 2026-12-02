"""
velocity.py — sliding-window velocity feature store.

Tracks per-entity event counts and amounts across multiple time windows
as transactions arrive in real time.  Used both by the serving layer
(app/main.py) and by the training pipeline when computing velocity
features offline.

Design
------
- Each entity key (card, customer, merchant) has a deque of (timestamp, amount) pairs.
- On every lookup the deque is trimmed to remove events older than the longest window.
- Thread-safe via a simple lock (fine for single-process serving; for multi-worker,
  use Redis — see RedisVelocityStore below).

Velocity features computed
--------------------------
  For each entity type × time window × metric:
    {entity}_count_{window}h    — number of transactions in the last N hours
    {entity}_amount_{window}h   — sum of amounts in the last N hours

Example
-------
    store = InMemoryVelocityStore()
    store.record("card",     "1234", tx_time, amount)
    store.record("customer", "C001", tx_time, amount)
    feats = store.features("card", "1234", tx_time)
    # → {"card_count_1h": 3, "card_amount_1h": 149.0, "card_count_24h": 12, ...}
"""

from __future__ import annotations

import threading
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
from typing import Any, Deque, Dict, List, Tuple

import numpy as np

# ------------------------------------------------------------------ config

WINDOWS_HOURS: List[int] = [1, 24, 168]   # 1 h, 24 h, 7 days
ENTITY_TYPES:  List[str] = ["card", "customer", "merchant"]

VELOCITY_FEATURE_COLS: List[str] = [
    f"{entity}_{metric}_{window}h"
    for entity in ENTITY_TYPES
    for window in WINDOWS_HOURS
    for metric in ["count", "amount"]
]  # 3 entities × 3 windows × 2 metrics = 18 features


def _empty_velocity() -> Dict[str, float]:
    return {col: 0.0 for col in VELOCITY_FEATURE_COLS}


# ------------------------------------------------------------------ in-memory store

class InMemoryVelocityStore:
    """
    Thread-safe sliding-window velocity store backed by in-process deques.

    Suitable for single-process serving or unit tests.
    For multi-worker production use, replace with RedisVelocityStore.
    """

    def __init__(self) -> None:
        self._max_window = timedelta(hours=max(WINDOWS_HOURS))
        # nested dict:  entity_type → entity_value → deque[(ts, amount)]
        self._store: Dict[str, Dict[str, Deque[Tuple[datetime, float]]]] = {
            et: defaultdict(deque) for et in ENTITY_TYPES
        }
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- write

    def record(
        self,
        entity_type: str,
        entity_value: str,
        ts: datetime,
        amount: float,
    ) -> None:
        """
        Record a new transaction for entity_type / entity_value.

        entity_type must be one of ENTITY_TYPES.
        ts should be timezone-aware; a naive datetime is treated as UTC.
        """
        if entity_type not in ENTITY_TYPES:
            raise ValueError(f"Unknown entity type {entity_type!r}; expected {ENTITY_TYPES}")
        ts = _ensure_utc(ts)
        with self._lock:
            dq = self._store[entity_type][entity_value]
            dq.append((ts, float(amount)))
            self._trim(dq, ts)

    # ---------------------------------------------------------------- read

    def features(
        self,
        entity_type: str,
        entity_value: str,
        as_of: datetime,
    ) -> Dict[str, float]:
        """
        Return velocity features for one entity as of a given timestamp.

        The features cover only events **strictly before** as_of,
        matching training-time semantics (the current transaction has not
        yet been recorded when features are computed).
        """
        if entity_type not in ENTITY_TYPES:
            raise ValueError(f"Unknown entity type {entity_type!r}")
        as_of = _ensure_utc(as_of)
        cutoffs = [as_of - timedelta(hours=w) for w in WINDOWS_HOURS]
        counts  = [0] * len(WINDOWS_HOURS)
        amounts = [0.0] * len(WINDOWS_HOURS)
        with self._lock:
            dq = self._store[entity_type].get(entity_value)
            if dq:
                # One pass over the entity's events; a window counts an event
                # when cutoff < t < as_of (both ends exclusive).
                for t, a in dq:
                    if t >= as_of:
                        continue
                    for i, cutoff in enumerate(cutoffs):
                        if t > cutoff:
                            counts[i]  += 1
                            amounts[i] += a
        result: Dict[str, float] = {}
        for i, window_h in enumerate(WINDOWS_HOURS):
            result[f"{entity_type}_count_{window_h}h"]  = float(counts[i])
            result[f"{entity_type}_amount_{window_h}h"] = float(amounts[i])
        return result

    def all_features(
        self,
        card: str,
        customer: str,
        merchant: str,
        as_of: datetime,
    ) -> Dict[str, float]:
        """Convenience: return features for all three entity types at once."""
        out = {}
        for et, val in [("card", card), ("customer", customer), ("merchant", merchant)]:
            out.update(self.features(et, val, as_of))
        return out

    # ---------------------------------------------------------------- helpers

    def _trim(self, dq: Deque, now: datetime) -> None:
        cutoff = now - self._max_window
        while dq and dq[0][0] < cutoff:
            dq.popleft()

    def clear(self) -> None:
        with self._lock:
            for et in ENTITY_TYPES:
                self._store[et].clear()

    def __len__(self) -> int:
        with self._lock:
            return sum(len(v) for et_dict in self._store.values() for v in et_dict.values())


# ------------------------------------------------------------------ redis store (optional)

class RedisVelocityStore:
    """
    Velocity store backed by Redis sorted sets.

    Each entity gets a sorted-set key  fraud:vel:{type}:{value}
    with score = unix timestamp and member = "{ts}:{amount}".

    Requires:  pip install redis
    Set REDIS_URL in the environment (default: redis://localhost:6379/0).
    """

    def __init__(self, redis_url: str = "redis://localhost:6379/0") -> None:
        try:
            import redis
        except ImportError:
            raise ImportError("pip install redis to use RedisVelocityStore")
        self._r = redis.from_url(redis_url, decode_responses=True)
        self._max_window_s = max(WINDOWS_HOURS) * 3600

    def _key(self, entity_type: str, entity_value: str) -> str:
        return f"fraud:vel:{entity_type}:{entity_value}"

    def record(self, entity_type: str, entity_value: str, ts: datetime, amount: float) -> None:
        import uuid
        ts_s = _ensure_utc(ts).timestamp()
        # A unique suffix stops two events with the same time and amount
        # collapsing into one sorted-set member.
        member = f"{ts_s}:{amount}:{uuid.uuid4().hex[:8]}"
        key = self._key(entity_type, entity_value)
        pipe = self._r.pipeline()
        pipe.zadd(key, {member: ts_s})
        pipe.zremrangebyscore(key, "-inf", ts_s - self._max_window_s)
        pipe.expire(key, self._max_window_s + 60)
        pipe.execute()

    def features(self, entity_type: str, entity_value: str, as_of: datetime) -> Dict[str, float]:
        as_of_s = _ensure_utc(as_of).timestamp()
        key = self._key(entity_type, entity_value)
        result: Dict[str, float] = {}
        for window_h in WINDOWS_HOURS:
            cutoff_s = as_of_s - window_h * 3600
            # Exclusive at both ends, matching InMemoryVelocityStore.
            members = self._r.zrangebyscore(key, f"({cutoff_s}", f"({as_of_s}")
            count = len(members)
            amount = sum(float(m.split(":")[1]) for m in members)
            result[f"{entity_type}_count_{window_h}h"]  = float(count)
            result[f"{entity_type}_amount_{window_h}h"] = float(amount)
        return result

    def all_features(self, card: str, customer: str, merchant: str, as_of: datetime) -> Dict[str, float]:
        out = {}
        for et, val in [("card", card), ("customer", customer), ("merchant", merchant)]:
            out.update(self.features(et, val, as_of))
        return out

    def clear(self) -> None:
        for key in self._r.scan_iter("fraud:vel:*"):
            self._r.delete(key)


# ------------------------------------------------------------------ utilities

def _ensure_utc(ts: datetime) -> datetime:
    if ts.tzinfo is None:
        return ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc)


# Training-time velocity features are produced by replaying transactions, in
# time order, through this same InMemoryVelocityStore class: see
# app.feature_serving.featurise_and_record and build_training_matrix.  There is
# deliberately no second (vectorised) implementation that could drift from it.
