"""
test_serving_parity.py — Project C serving parity and velocity feature tests.

TC-S01 … TC-S36

Verifies that:
  1. The velocity store counts events correctly within sliding windows.
  2. The Project A tabular features match between src/data.engineer_features
     and app/feature_serving.assemble_features.
  3. Training and serving share one code path (featurise_and_record): the
     training matrix equals what the live API computes for the same
     transactions, sent one by one over HTTP (TC-S29, TC-S30).
  4. The FastAPI service, shadow scoring, rollback and metrics work.

No data file or trained model is required for the velocity and parity tests.
The service tests require the model artefacts in models/.
"""

import json
import os
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from app.velocity import InMemoryVelocityStore, VELOCITY_FEATURE_COLS, WINDOWS_HOURS
from app.feature_serving import assemble_features, feats_to_array

# ------------------------------------------------------------------ helpers

def _make_tx_dict(**overrides) -> dict:
    """Return a minimal valid transaction dict."""
    base = {
        "customerId":               "C00001",
        "cardLast4Digits":          "1234",
        "merchantName":             "TestMerchant",
        "transactionDateTime":      datetime(2016, 6, 15, 14, 30, 0, tzinfo=timezone.utc),
        "transactionAmount":        99.99,
        "creditLimit":              5000.0,
        "availableMoney":           2000.0,
        "currentBalance":           800.0,
        "cardPresent":              True,
        "expirationDateKeyInMatch": False,
        "posOnPremises":            True,
        "recurringAuthInd":         False,
        "cardCVV":                  "123",
        "enteredCVV":               "123",
        "merchantCategoryCode":     "grocery",
        "posEntryMode":             "05",
        "posConditionCode":         "00",
        "transactionType":          "PURCHASE",
        "acqCountry":               "US",
        "merchantCountryCode":      "US",
        "isFraud":                  0,
    }
    base.update(overrides)
    return base


# ===================================================================== velocity store tests

class TestInMemoryVelocityStore:

    def test_tc_s01_empty_store_returns_zeros(self):
        """TC-S01 | velocity | Empty store returns 0 for all features"""
        store = InMemoryVelocityStore()
        feats = store.features("card", "9999", datetime.now(tz=timezone.utc))
        assert all(v == 0.0 for v in feats.values())

    def test_tc_s02_single_event_counted_in_all_windows(self):
        """TC-S02 | velocity | A recent event is counted in all windows"""
        store = InMemoryVelocityStore()
        now = datetime.now(tz=timezone.utc)
        store.record("card", "1234", now - timedelta(minutes=5), 50.0)
        feats = store.features("card", "1234", now)
        for w in WINDOWS_HOURS:
            assert feats[f"card_count_{w}h"] == 1.0, f"window {w}h"
            assert feats[f"card_amount_{w}h"] == 50.0, f"window {w}h"

    def test_tc_s03_old_event_excluded_from_1h_window(self):
        """TC-S03 | velocity | Event older than 1h excluded from 1h window"""
        store = InMemoryVelocityStore()
        now = datetime.now(tz=timezone.utc)
        store.record("card", "1234", now - timedelta(hours=2), 100.0)
        feats = store.features("card", "1234", now)
        assert feats["card_count_1h"] == 0.0
        assert feats["card_count_24h"] == 1.0

    def test_tc_s04_event_at_exactly_window_boundary_excluded(self):
        """TC-S04 | velocity | Event exactly at window boundary is excluded (strict <)"""
        store = InMemoryVelocityStore()
        now = datetime.now(tz=timezone.utc)
        # Record event exactly 1 hour ago
        store.record("card", "1234", now - timedelta(hours=1), 10.0)
        feats = store.features("card", "1234", now)
        # Event at now-1h is not strictly within [now-1h, now)
        assert feats["card_count_1h"] == 0.0

    def test_tc_s05_current_tx_not_counted(self):
        """TC-S05 | velocity | The as_of timestamp itself is excluded (feature uses prior events)"""
        store = InMemoryVelocityStore()
        now = datetime.now(tz=timezone.utc)
        store.record("card", "1234", now, 50.0)
        feats = store.features("card", "1234", now)
        assert feats["card_count_1h"] == 0.0

    def test_tc_s06_multiple_events_summed(self):
        """TC-S06 | velocity | Multiple events within window are all counted and summed"""
        store = InMemoryVelocityStore()
        now = datetime.now(tz=timezone.utc)
        for i in range(5):
            # Shift by +5 min so no event lands at as_of=now
            store.record("card", "1234", now - timedelta(minutes=i*10 + 5), float(i + 1))
        feats = store.features("card", "1234", now)
        assert feats["card_count_1h"] == 5.0
        assert abs(feats["card_amount_1h"] - (1+2+3+4+5)) < 0.01

    def test_tc_s07_different_entities_independent(self):
        """TC-S07 | velocity | Different card values have independent counts"""
        store = InMemoryVelocityStore()
        now = datetime.now(tz=timezone.utc)
        store.record("card", "AAAA", now - timedelta(minutes=5), 10.0)
        f_a = store.features("card", "AAAA", now)
        f_b = store.features("card", "BBBB", now)
        assert f_a["card_count_1h"] == 1.0
        assert f_b["card_count_1h"] == 0.0

    def test_tc_s08_all_features_returns_all_entity_types(self):
        """TC-S08 | velocity | all_features covers card, customer, merchant"""
        store = InMemoryVelocityStore()
        now = datetime.now(tz=timezone.utc)
        feats = store.all_features("1234", "C001", "MerchantX", now)
        assert set(feats.keys()) == set(VELOCITY_FEATURE_COLS)

    def test_tc_s09_velocity_feature_col_count(self):
        """TC-S09 | velocity | VELOCITY_FEATURE_COLS has 18 entries (3 entities × 3 windows × 2 metrics)"""
        assert len(VELOCITY_FEATURE_COLS) == 18

    def test_tc_s10_clear_resets_all_state(self):
        """TC-S10 | velocity | clear() removes all recorded events"""
        store = InMemoryVelocityStore()
        now = datetime.now(tz=timezone.utc)
        store.record("card", "1234", now - timedelta(minutes=5), 99.0)
        store.clear()
        feats = store.features("card", "1234", now)
        assert feats["card_count_1h"] == 0.0

    def test_tc_s11_thread_safety_no_exception(self):
        """TC-S11 | velocity | Concurrent reads and writes do not raise"""
        import threading
        store = InMemoryVelocityStore()
        errors = []

        def writer():
            now = datetime.now(tz=timezone.utc)
            for _ in range(50):
                try:
                    store.record("card", "XXXX", now - timedelta(seconds=1), 1.0)
                except Exception as e:
                    errors.append(e)

        def reader():
            now = datetime.now(tz=timezone.utc)
            for _ in range(50):
                try:
                    store.features("card", "XXXX", now)
                except Exception as e:
                    errors.append(e)

        threads = [threading.Thread(target=writer) for _ in range(3)]
        threads += [threading.Thread(target=reader) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors, f"Thread errors: {errors}"


# ===================================================================== feature parity tests

class TestFeatureServingParity:

    @pytest.fixture
    def cat_mappings(self):
        path = ROOT / "models" / "cat_mappings.json"
        if not path.exists():
            pytest.skip("models/cat_mappings.json not found — run pipeline first")
        with open(path) as f:
            raw = json.load(f)
        return {col: {k: int(v) for k, v in m.items()} for col, m in raw.items()}

    @pytest.fixture
    def feature_names(self):
        path = ROOT / "models" / "feature_names.json"
        if not path.exists():
            pytest.skip("models/feature_names.json not found — run pipeline first")
        with open(path) as f:
            return json.load(f)

    def test_tc_s12_assemble_features_returns_dict(self, cat_mappings):
        """TC-S12 | parity | assemble_features returns a dict"""
        tx = _make_tx_dict()
        feats = assemble_features(tx, cat_mappings)
        assert isinstance(feats, dict)
        assert len(feats) > 0

    def test_tc_s13_feature_names_match_training(self, cat_mappings, feature_names):
        """TC-S13 | parity | Serving feature names are a superset of training feature names"""
        tx = _make_tx_dict()
        feats = assemble_features(tx, cat_mappings)
        # Every training feature must be produceable by the serving path
        missing = [f for f in feature_names if f not in feats and "velocity" not in f]
        assert not missing, f"Missing features: {missing}"

    def test_tc_s14_cvv_match_flag_correct(self, cat_mappings):
        """TC-S14 | parity | cvv_match=1 when card/entered CVV match"""
        tx = _make_tx_dict(cardCVV="456", enteredCVV="456")
        feats = assemble_features(tx, cat_mappings)
        assert feats["cvv_match"] == 1.0

    def test_tc_s15_cvv_mismatch_flag(self, cat_mappings):
        """TC-S15 | parity | cvv_match=0 when CVVs differ"""
        tx = _make_tx_dict(cardCVV="111", enteredCVV="999")
        feats = assemble_features(tx, cat_mappings)
        assert feats["cvv_match"] == 0.0

    def test_tc_s16_time_features_correct(self, cat_mappings):
        """TC-S16 | parity | hour, dow, is_weekend, is_night derived correctly"""
        # Saturday 23:00 UTC
        ts = datetime(2016, 1, 2, 23, 0, 0, tzinfo=timezone.utc)  # Saturday
        tx = _make_tx_dict(transactionDateTime=ts)
        feats = assemble_features(tx, cat_mappings)
        assert feats["hour"]       == 23.0
        assert feats["is_weekend"] == 1.0
        assert feats["is_night"]   == 1.0

    def test_tc_s17_weekday_flag(self, cat_mappings):
        """TC-S17 | parity | Monday at noon is not weekend, not night"""
        ts = datetime(2016, 1, 4, 12, 0, 0, tzinfo=timezone.utc)  # Monday
        tx = _make_tx_dict(transactionDateTime=ts)
        feats = assemble_features(tx, cat_mappings)
        assert feats["is_weekend"] == 0.0
        assert feats["is_night"]   == 0.0

    def test_tc_s18_amount_ratio_features(self, cat_mappings):
        """TC-S18 | parity | amount_to_limit = amount / (credit_limit + 1)"""
        tx = _make_tx_dict(transactionAmount=100.0, creditLimit=999.0)
        feats = assemble_features(tx, cat_mappings)
        expected = 100.0 / (999.0 + 1.0)
        assert abs(feats["amount_to_limit"] - expected) < 1e-9

    def test_tc_s19_feats_to_array_length(self, cat_mappings, feature_names):
        """TC-S19 | parity | feats_to_array returns array of length == n_features"""
        tx = _make_tx_dict()
        feats = assemble_features(tx, cat_mappings)
        arr = feats_to_array(feats, feature_names)
        assert arr.shape == (len(feature_names),)

    def test_tc_s20_feats_to_array_no_nan(self, cat_mappings, feature_names):
        """TC-S20 | parity | feats_to_array contains no NaN or Inf"""
        tx = _make_tx_dict()
        feats = assemble_features(tx, cat_mappings)
        arr = feats_to_array(feats, feature_names)
        assert not np.isnan(arr).any()
        assert not np.isinf(arr).any()

    def test_tc_s21_training_vs_serving_identical(self, cat_mappings, feature_names):
        """TC-S21 | parity | Training path and serving path produce identical feature vectors"""
        # Build a one-row DataFrame that engineer_features can process
        from src.data import engineer_features, CAT_COLS

        ts = datetime(2016, 6, 15, 14, 30, 0, tzinfo=timezone.utc)
        row = {
            "transactionDateTime":      pd.Timestamp(ts),
            "transactionAmount":        99.99,
            "creditLimit":              5000.0,
            "availableMoney":           2000.0,
            "currentBalance":           800.0,
            "cardPresent":              1.0,
            "expirationDateKeyInMatch": 0.0,
            "posOnPremises":            1.0,
            "recurringAuthInd":         0.0,
            "cardCVV":                  "123",
            "enteredCVV":               "123",
            "cvv_match":                1.0,
            "merchantCategoryCode":     "grocery",
            "posEntryMode":             "05",
            "posConditionCode":         "00",
            "transactionType":          "PURCHASE",
            "acqCountry":               "US",
            "merchantCountryCode":      "US",
        }
        df_row = pd.DataFrame([row])
        X_train, _ = engineer_features(df_row, cat_mappings)

        # Serving path
        tx = _make_tx_dict(transactionDateTime=ts)
        feats_srv = assemble_features(tx, cat_mappings)

        # Compare every tabular feature (not velocity, which isn't in training path)
        for col in feature_names:
            if "count" in col or "amount" in col and any(f"{w}h" in col for w in WINDOWS_HOURS):
                continue   # skip velocity features
            if col not in X_train.columns:
                continue
            train_val = float(X_train[col].iloc[0])
            serve_val = float(feats_srv.get(col, float("nan")))
            assert abs(train_val - serve_val) < 1e-5, (
                f"Feature {col!r}: train={train_val} ≠ serve={serve_val}"
            )


# ===================================================================== service tests

class TestFastAPIService:

    @pytest.fixture
    def client(self):
        models_ok = (
            (ROOT / "models" / "lgbm_champion.txt").exists()
            and (ROOT / "models" / "cat_mappings.json").exists()
            and (ROOT / "models" / "feature_names.json").exists()
        )
        if not models_ok:
            pytest.skip("Trained model artefacts not found — run pipeline first")
        from fastapi.testclient import TestClient
        from app.main import app
        # Use context-manager form so lifespan (_startup) fires correctly
        with TestClient(app) as client:
            yield client

    def test_tc_s22_health_endpoint_ok(self, client):
        """TC-S22 | service | /health returns status=ok"""
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert "model_version" in data

    def test_tc_s23_score_endpoint_valid_decision(self, client):
        """TC-S23 | service | /score returns valid decision"""
        tx = _make_tx_dict()
        tx["transactionDateTime"] = tx["transactionDateTime"].isoformat()
        resp = client.post("/score", json=tx)
        assert resp.status_code == 200
        data = resp.json()
        assert data["decision"] in ("ALLOW", "REVIEW", "PREVENT")

    def test_tc_s24_score_response_has_latency(self, client):
        """TC-S24 | service | /score response includes latency_ms"""
        tx = _make_tx_dict()
        tx["transactionDateTime"] = tx["transactionDateTime"].isoformat()
        resp = client.post("/score", json=tx)
        assert resp.status_code == 200
        data = resp.json()
        assert "latency_ms" in data
        assert data["latency_ms"] >= 0

    def test_tc_s25_score_champion_in_0_1(self, client):
        """TC-S25 | service | score_champion is a probability in [0, 1]"""
        tx = _make_tx_dict()
        tx["transactionDateTime"] = tx["transactionDateTime"].isoformat()
        resp = client.post("/score", json=tx)
        assert resp.status_code == 200
        score = resp.json()["score_champion"]
        assert 0.0 <= score <= 1.0

    def test_tc_s26_batch_endpoint_returns_all_results(self, client):
        """TC-S26 | service | /score/batch returns one result per input"""
        txs = [_make_tx_dict() for _ in range(5)]
        for tx in txs:
            tx["transactionDateTime"] = tx["transactionDateTime"].isoformat()
        resp = client.post("/score/batch", json={"transactions": txs})
        assert resp.status_code == 200
        data = resp.json()
        assert data["batch_size"] == 5
        assert len(data["results"]) == 5

    def test_tc_s27_metrics_endpoint_returns_text(self, client):
        """TC-S27 | service | /metrics returns Prometheus text"""
        # Score something first so histogram is non-empty
        tx = _make_tx_dict()
        tx["transactionDateTime"] = tx["transactionDateTime"].isoformat()
        client.post("/score", json=tx)
        resp = client.get("/metrics")
        assert resp.status_code == 200
        assert "fraud_latency_ms" in resp.text

    def test_tc_s28_batch_too_large_rejected(self, client):
        """TC-S28 | service | Batch > 100 returns 400"""
        txs = [_make_tx_dict() for _ in range(101)]
        for tx in txs:
            tx["transactionDateTime"] = tx["transactionDateTime"].isoformat()
        resp = client.post("/score/batch", json={"transactions": txs})
        assert resp.status_code == 400


# ===================================================================== one code path, end to end

def _service_ready():
    need = ["lgbm_champion.txt", "lgbm_velocity.txt", "cat_mappings.json",
            "feature_names.json", "feature_names_c.json"]
    return all((ROOT / "models" / n).exists() for n in need)


def _jsonable(tx: dict) -> dict:
    out = dict(tx)
    out.pop("isFraud", None)
    ts = out["transactionDateTime"]
    out["transactionDateTime"] = ts.isoformat() if hasattr(ts, "isoformat") else str(ts)
    return out


def _synthetic_sequence(n=60):
    """Three cards, two merchants, events minutes apart (velocity is non-trivial)."""
    t0 = datetime(2016, 11, 1, 9, 0, 0, tzinfo=timezone.utc)
    seq = []
    for i in range(n):
        seq.append(_make_tx_dict(
            customerId=f"C{i % 3}", cardLast4Digits=str(1000 + i % 3),
            merchantName=["Shop A", "Shop B"][i % 2],
            transactionDateTime=t0 + timedelta(minutes=7 * i),
            transactionAmount=round(5 + (i * 13.7) % 400, 2),
            cardPresent=bool(i % 2), enteredCVV="123" if i % 5 else "999"))
    return seq


class TestOneCodePath:

    @pytest.fixture
    def client(self, monkeypatch):
        if not _service_ready():
            pytest.skip("Model artefacts for versions a and c not found — run the pipelines first")
        from fastapi.testclient import TestClient
        import app.main as m
        with TestClient(m.app) as c:
            yield c, m

    def test_tc_s29_training_matrix_equals_live_api_synthetic(self, client):
        """TC-S29 | parity | Training matrix equals the live API's features and scores for a synthetic sequence"""
        from app.feature_serving import build_training_matrix, featurise_and_record, _load_cat_mappings
        from app.models import TransactionRequest
        c, m = client
        seq = _synthetic_sequence()
        names = m._live.feature_names
        X_train = build_training_matrix(seq, _load_cat_mappings(), names)
        # Serving: the same transactions through JSON, pydantic and the shared function
        store = InMemoryVelocityStore()
        X_serve = np.vstack([feats_to_array(featurise_and_record(
            TransactionRequest(**_jsonable(tx)).model_dump(), store, _load_cat_mappings()), names)
            for tx in seq])
        assert np.array_equal(X_train, X_serve)
        # And over HTTP: the live scores equal the model's scores on the training matrix
        expected = m._live.booster.predict(X_train)
        got = [c.post("/score", json=_jsonable(tx)).json()["score_champion"] for tx in seq]
        assert np.allclose(got, expected, atol=1e-6)
        assert X_train[:, names.index("card_count_1h")].max() >= 1   # velocity actually moved

    def test_tc_s30_training_matrix_equals_live_api_real_rows(self, client):
        """TC-S30 | parity | First 2,000 dataset rows: identical feature vectors, and live API scores match to 1e-6"""
        data = ROOT / "data" / "transactions.txt"
        if not data.exists():
            pytest.skip("data/transactions.txt not found")
        from app.feature_serving import build_training_matrix, row_to_tx, _load_cat_mappings
        rows = []
        with open(data) as fh:
            for line in fh:
                rows.append(json.loads(line))
                if len(rows) == 2000:
                    break
        rows.sort(key=lambda r: r["transactionDateTime"])
        c, m = client
        names = m._live.feature_names
        X_train = build_training_matrix(rows, _load_cat_mappings(), names)
        # Features: the same rows as the API receives them (JSON, then pydantic)
        from app.feature_serving import featurise_and_record
        from app.models import TransactionRequest
        store = InMemoryVelocityStore()
        X_serve = np.vstack([feats_to_array(featurise_and_record(
            TransactionRequest(**_jsonable(row_to_tx(r))).model_dump(), store, _load_cat_mappings()), names)
            for r in rows])
        assert np.array_equal(X_train, X_serve)
        # Scores: over HTTP from the live service
        expected = m._live.booster.predict(X_train)
        got = []
        for r in rows:
            tx = row_to_tx(r)
            resp = c.post("/score", json=_jsonable(tx))
            assert resp.status_code == 200
            got.append(resp.json()["score_champion"])
        assert np.allclose(got, expected, atol=1e-6)

    def test_tc_s31_shadow_scores_without_changing_decision(self, client):
        """TC-S31 | shadow | shadow=true returns the shadow score; the decision is the live model's"""
        c, m = client
        tx = _jsonable(_make_tx_dict(shadow=True))
        r = c.post("/score", json=tx).json()
        assert r["shadow_model_version"] == m.SHADOW_MODEL_VERSION != m.MODEL_VERSION
        assert r["score_challenger"] is not None and 0.0 <= r["score_challenger"] <= 1.0
        assert r["decision"] == m._live.decide(r["score_champion"])
        metrics = c.get("/metrics").text
        assert "fraud_shadow_requests 1" in metrics

    def test_tc_s32_no_shadow_score_unless_requested(self, client):
        """TC-S32 | shadow | Without shadow=true (SHADOW_MODE=request) no shadow score is returned"""
        c, _ = client
        r = c.post("/score", json=_jsonable(_make_tx_dict())).json()
        assert r["score_challenger"] is None and r["shadow_model_version"] is None

    def test_tc_s33_default_live_model_is_promoted_velocity_model(self, client):
        """TC-S33 | rollback | Default live model is version c (42 features); shadow is version a"""
        c, m = client
        h = c.get("/health").json()
        assert h["model_version"] == "c" and h["shadow_model_version"] == "a"
        assert len(m._live.feature_names) == 42

    def test_tc_s34_rollback_by_environment_variable(self, monkeypatch):
        """TC-S34 | rollback | MODEL_VERSION=a restarts the service on the Project A model"""
        if not _service_ready():
            pytest.skip("Model artefacts not found")
        import importlib
        from fastapi.testclient import TestClient
        import app.main as m
        monkeypatch.setenv("MODEL_VERSION", "a")
        try:
            m2 = importlib.reload(m)
            with TestClient(m2.app) as c:
                h = c.get("/health").json()
                r = c.post("/score", json=_jsonable(_make_tx_dict())).json()
            assert h["model_version"] == "a" and r["model_version"] == "a"
            assert len(m2._live.feature_names) == 24
        finally:
            monkeypatch.delenv("MODEL_VERSION", raising=False)
            importlib.reload(m)

    def test_tc_s35_unknown_model_version_refuses_to_start(self, monkeypatch):
        """TC-S35 | rollback | An unknown MODEL_VERSION fails fast instead of serving a wrong model"""
        import importlib
        import app.main as m
        monkeypatch.setenv("MODEL_VERSION", "zz")
        try:
            with pytest.raises(RuntimeError):
                importlib.reload(m)
        finally:
            monkeypatch.delenv("MODEL_VERSION", raising=False)
            importlib.reload(m)

    def test_tc_s36_transaction_never_counts_towards_itself(self):
        """TC-S36 | velocity | featurise_and_record: first event sees 0, second sees 1, same card"""
        from app.feature_serving import featurise_and_record
        store = InMemoryVelocityStore()
        t = datetime(2016, 5, 1, 12, 0, tzinfo=timezone.utc)
        f1 = featurise_and_record(_make_tx_dict(transactionDateTime=t), store, {})
        f2 = featurise_and_record(_make_tx_dict(transactionDateTime=t + timedelta(minutes=1)), store, {})
        assert f1["card_count_1h"] == 0 and f2["card_count_1h"] == 1
        assert f2["card_amount_1h"] == pytest.approx(99.99)
