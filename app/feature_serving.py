"""
feature_serving.py — shared feature engineering code for training and serving.

IMPORTANT: This module is the single source of truth for feature computation.
Both the training pipeline (src/data.py calls engineer_features) and the
serving layer (app/main.py) call assemble_features() from here to guarantee
training/serving parity.

The parity test in tests/test_serving_parity.py verifies that identical inputs
produce identical feature vectors regardless of which code path is taken.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Feature order must match what the model was trained on.
# Loaded at module import from the saved artefact.
_feature_names_path = os.path.join(ROOT, "models", "feature_names.json")
_cat_mappings_path  = os.path.join(ROOT, "models", "cat_mappings.json")

CAT_COLS = [
    "merchantCategoryCode",
    "posEntryMode",
    "posConditionCode",
    "transactionType",
    "acqCountry",
    "merchantCountryCode",
]


def _load_cat_mappings() -> Dict[str, Dict[str, int]]:
    with open(_cat_mappings_path) as f:
        raw = json.load(f)
    return {col: {k: int(v) for k, v in mapping.items()} for col, mapping in raw.items()}


def _label_encode(value: Any, mapping: Dict[str, int]) -> int:
    return mapping.get(str(value), -1)


def assemble_features(
    tx: Dict[str, Any],
    cat_mappings: Optional[Dict[str, Dict[str, int]]] = None,
    velocity_features: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """
    Convert a raw transaction dict into a flat feature dict.

    Parameters
    ----------
    tx : dict
        Raw transaction fields (same keys as TransactionRequest).
    cat_mappings : dict, optional
        Categorical label-encoding maps (loaded from models/ if None).
    velocity_features : dict, optional
        Pre-computed velocity features from the VelocityStore.
        If None, velocity features default to 0.

    Returns
    -------
    dict mapping feature_name → float, in the order expected by the model.
    """
    if cat_mappings is None:
        cat_mappings = _load_cat_mappings()

    dt = tx["transactionDateTime"]
    if isinstance(dt, str):
        dt = datetime.fromisoformat(dt)
    if hasattr(dt, "hour"):
        hour = dt.hour
        dow  = dt.weekday()
        month = dt.month
    else:
        hour = dow = month = 0

    amount       = float(tx.get("transactionAmount", 0))
    credit_limit = float(tx.get("creditLimit", 1))
    avail_money  = float(tx.get("availableMoney", 0))
    cur_bal      = float(tx.get("currentBalance", 0))

    card_cvv    = str(tx.get("cardCVV", ""))
    entered_cvv = str(tx.get("enteredCVV", ""))
    cvv_match   = 1.0 if (card_cvv and card_cvv == entered_cvv) else 0.0

    feats: Dict[str, float] = {
        # time
        "hour":       float(hour),
        "dow":        float(dow),
        "month":      float(month),
        "is_weekend": float(dow >= 5),
        "is_night":   float(hour < 6 or hour >= 22),
        # amount
        "amount":              amount,
        "log_amount":          float(np.log1p(amount)),
        "credit_limit":        credit_limit,
        "available_money":     avail_money,
        "current_balance":     cur_bal,
        "amount_to_limit":     amount / (credit_limit + 1),
        "amount_to_available": amount / (abs(avail_money) + 1),
        "utilisation":         1 - avail_money / (credit_limit + 1),
        # card flags
        "cvv_match":         cvv_match,
        "card_present":      float(bool(tx.get("cardPresent", False))),
        "exp_key_in_match":  float(bool(tx.get("expirationDateKeyInMatch", False))),
        "pos_on_premises":   float(bool(tx.get("posOnPremises", False))),
        "recurring":         float(bool(tx.get("recurringAuthInd", False))),
    }

    # categoricals
    for col in CAT_COLS:
        val = tx.get(col, "")
        feats[col] = float(_label_encode(val, cat_mappings.get(col, {})))

    # velocity (default to 0 if not provided)
    if velocity_features:
        feats.update({k: float(v) for k, v in velocity_features.items()})

    return feats


def feats_to_array(
    feats: Dict[str, float],
    feature_names: Optional[list] = None,
) -> np.ndarray:
    """
    Convert a feature dict to a 1-D numpy array in model column order.
    """
    if feature_names is None:
        with open(_feature_names_path) as f:
            feature_names = json.load(f)
    return np.array([feats.get(name, 0.0) for name in feature_names], dtype=np.float32)


# ------------------------------------------------------------------ one code path
#
# featurise_and_record() is the single function that turns a raw transaction
# into the model's feature vector.  The scoring service calls it once per
# request; the training pipeline (src/pipeline_c.py) calls it once per row,
# replaying the history in time order through a fresh velocity store.  Because
# both paths run this exact function, training and serving cannot drift apart;
# tests/test_serving_parity.py checks it end to end through the HTTP API.

def _to_utc(ts: Any) -> datetime:
    if isinstance(ts, str):
        ts = datetime.fromisoformat(ts)
    if isinstance(ts, pd.Timestamp):
        ts = ts.to_pydatetime()
    if ts.tzinfo is None:
        return ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc)


def entity_keys(tx: Dict[str, Any]) -> Dict[str, str]:
    """
    Velocity entities for one transaction.

    The card key combines customer and last four digits, because the last four
    digits alone are shared by unrelated cards.
    """
    customer = str(tx["customerId"])
    return {
        "card":     f"{customer}:{tx['cardLast4Digits']}",
        "customer": customer,
        "merchant": str(tx["merchantName"]),
    }


def featurise_and_record(
    tx: Dict[str, Any],
    store,
    cat_mappings: Dict[str, Dict[str, int]],
) -> Dict[str, float]:
    """
    Compute all features for `tx` as of its own timestamp, then record it.

    Velocity features cover only events strictly before this transaction, so
    the transaction never counts towards its own features.
    """
    ts   = _to_utc(tx["transactionDateTime"])
    keys = entity_keys(tx)
    vel  = store.all_features(card=keys["card"], customer=keys["customer"],
                              merchant=keys["merchant"], as_of=ts)
    tx_local = dict(tx)
    tx_local["transactionDateTime"] = ts
    feats = assemble_features(tx_local, cat_mappings, vel)
    amount = float(tx["transactionAmount"])
    for entity_type, key in keys.items():
        store.record(entity_type, key, ts, amount)
    return feats


RAW_FIELDS = [
    "customerId", "cardLast4Digits", "merchantName", "transactionDateTime",
    "transactionAmount", "creditLimit", "availableMoney", "currentBalance",
    "cardPresent", "expirationDateKeyInMatch", "posOnPremises", "recurringAuthInd",
    "cardCVV", "enteredCVV", "merchantCategoryCode", "posEntryMode",
    "posConditionCode", "transactionType", "acqCountry", "merchantCountryCode",
]


def row_to_tx(row: Dict[str, Any]) -> Dict[str, Any]:
    """Normalise one raw data row to the fields and types the API receives."""
    tx = {k: row.get(k) for k in RAW_FIELDS}
    for k in ("customerId", "cardLast4Digits", "merchantName", "cardCVV", "enteredCVV",
              "merchantCategoryCode", "posEntryMode", "posConditionCode",
              "transactionType", "acqCountry", "merchantCountryCode"):
        tx[k] = "" if tx[k] is None else str(tx[k])
    for k in ("transactionAmount", "creditLimit", "availableMoney", "currentBalance"):
        tx[k] = float(tx[k])
    for k in ("cardPresent", "expirationDateKeyInMatch", "posOnPremises", "recurringAuthInd"):
        tx[k] = bool(tx[k]) if tx[k] is not None and tx[k] == tx[k] else False
    tx["transactionDateTime"] = _to_utc(tx["transactionDateTime"])
    return tx


def build_training_matrix(
    rows,
    cat_mappings: Dict[str, Dict[str, int]],
    feature_names: list,
    n_rows: Optional[int] = None,
) -> np.ndarray:
    """
    Replay `rows` (time-ordered raw transactions) through a fresh in-memory
    velocity store with featurise_and_record, exactly as the service would
    see them, and return the feature matrix in `feature_names` order.
    """
    from app.velocity import InMemoryVelocityStore
    store = InMemoryVelocityStore()
    out = []
    for row in rows:
        feats = featurise_and_record(row_to_tx(row), store, cat_mappings)
        out.append(feats_to_array(feats, feature_names))
    return np.vstack(out) if out else np.empty((0, len(feature_names)), dtype=np.float32)
