"""
data.py — load, split, and feature-engineer the Capital One public transaction dataset.

The dataset is 786,363 real credit card transactions.  Timestamps let us do a
*temporal* split (train on early data, evaluate on later data) instead of a
random one.  The key experiment is the **delayed-label simulation**: at training
time we mask the isFraud flag for the most recent DELAY_DAYS transactions, as a
real AP/fraud team would not yet have received chargebacks for those purchases.
Then we compare performance to a naive random split to quantify how much the
naive approach overstates model quality.

Usage
-----
    from src.data import load_data, make_splits, engineer_features

    df       = load_data("data/transactions.txt")
    splits   = make_splits(df)
    X_train, y_train = engineer_features(splits["train_delayed"]), splits["train_delayed"]["isFraud"]
    X_test,  y_test  = engineer_features(splits["test"]),          splits["test"]["isFraud"]
"""

from __future__ import annotations

import json
import os
from datetime import timedelta
from typing import Dict

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------- config

TRAIN_FRAC  = 0.70  # fraction of time range used for training
VAL_FRAC    = 0.10  # fraction used for validation / threshold-setting
# remaining 0.20 is held-out test
DELAY_DAYS  = 30    # chargebacks typically take 30 days to arrive
RANDOM_SEED = 42

# Categorical columns that will be label-encoded
CAT_COLS = [
    "merchantCategoryCode",
    "posEntryMode",
    "posConditionCode",
    "transactionType",
    "acqCountry",
    "merchantCountryCode",
]

# ---------------------------------------------------------------------- loader

def load_data(path: str) -> pd.DataFrame:
    """Read JSON-lines file, parse timestamps, sort by time."""
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    df["transactionDateTime"] = pd.to_datetime(df["transactionDateTime"])
    df = df.sort_values("transactionDateTime").reset_index(drop=True)
    # Boolean columns → int (handle empty strings and None)
    for col in ["isFraud", "cardPresent", "expirationDateKeyInMatch",
                "posOnPremises", "recurringAuthInd"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(float)
    # CVV match flag
    df["cvv_match"] = (df["cardCVV"] == df["enteredCVV"]).astype(float)
    return df


# ---------------------------------------------------------------------- splits

def make_splits(df: pd.DataFrame, delay_days: int = DELAY_DAYS) -> Dict[str, pd.DataFrame]:
    """
    Return a dict with six keys:

    train_delayed  — training set, isFraud masked for last DELAY_DAYS of train window
    train_full     — same rows but unmasked (used only to measure the naive-vs-temporal gap)
    val            — validation window (labels fully revealed)
    test           — held-out test window (labels fully revealed)
    naive_train    — random 70% sample (for the naive baseline comparison)
    naive_test     — random 30% sample

    The temporal cut is based on the actual timestamps so the model never sees
    future information at training time.
    """
    t_min = df["transactionDateTime"].min()
    t_max = df["transactionDateTime"].max()
    total_seconds = (t_max - t_min).total_seconds()

    cut_train = t_min + timedelta(seconds=total_seconds * TRAIN_FRAC)
    cut_val   = t_min + timedelta(seconds=total_seconds * (TRAIN_FRAC + VAL_FRAC))

    train_df = df[df["transactionDateTime"] <  cut_train].copy()
    val_df   = df[(df["transactionDateTime"] >= cut_train) &
                  (df["transactionDateTime"] <  cut_val)].copy()
    test_df  = df[df["transactionDateTime"] >= cut_val].copy()

    # Delayed-label training set: transactions in the last DELAY_DAYS of the
    # training window have their label zeroed — the chargeback hasn't arrived yet.
    delay_cutoff = cut_train - timedelta(days=delay_days)
    train_delayed = train_df.copy()
    mask = train_delayed["transactionDateTime"] >= delay_cutoff
    train_delayed.loc[mask, "isFraud"] = 0.0

    # Naive split (random, ignores time) — used only for the gap comparison
    rng = np.random.default_rng(RANDOM_SEED)
    idx = rng.permutation(len(df))
    n_train_naive = int(len(df) * TRAIN_FRAC)
    naive_train = df.iloc[idx[:n_train_naive]].copy()
    naive_test  = df.iloc[idx[n_train_naive:]].copy()

    return {
        "train_delayed": train_delayed,
        "train_full": train_df,
        "val": val_df,
        "test": test_df,
        "naive_train": naive_train,
        "naive_test":  naive_test,
    }


# ---------------------------------------------------------------------- features

def _label_encode(series: pd.Series, mapping: dict | None = None):
    """Return (encoded_series, mapping).  Unknown values → -1 at inference."""
    if mapping is None:
        cats = series.dropna().unique()
        mapping = {v: i for i, v in enumerate(sorted(cats, key=str))}
    return series.map(mapping).fillna(-1).astype(int), mapping


def engineer_features(
    df: pd.DataFrame,
    cat_mappings: dict | None = None,
) -> tuple[pd.DataFrame, dict]:
    """
    Build the feature matrix.  Returns (X, cat_mappings).

    cat_mappings should be passed at inference time (learned on the training set).
    If None, mappings are built from the data passed in.
    """
    out = pd.DataFrame(index=df.index)

    # ---- time features
    dt = df["transactionDateTime"]
    out["hour"]       = dt.dt.hour.astype(float)
    out["dow"]        = dt.dt.dayofweek.astype(float)
    out["month"]      = dt.dt.month.astype(float)
    out["is_weekend"] = (out["dow"] >= 5).astype(float)
    out["is_night"]   = ((out["hour"] < 6) | (out["hour"] >= 22)).astype(float)

    # ---- amount features
    out["amount"]              = df["transactionAmount"].astype(float)
    out["log_amount"]          = np.log1p(df["transactionAmount"].astype(float))
    out["credit_limit"]        = df["creditLimit"].astype(float)
    out["available_money"]     = df["availableMoney"].astype(float)
    out["current_balance"]     = df["currentBalance"].astype(float)
    out["amount_to_limit"]     = out["amount"] / (out["credit_limit"] + 1)
    out["amount_to_available"] = out["amount"] / (out["available_money"].abs() + 1)
    out["utilisation"]         = 1 - out["available_money"] / (out["credit_limit"] + 1)

    # ---- card features
    if "cvv_match" in df.columns:
        out["cvv_match"] = df["cvv_match"].astype(float)
    elif "cardCVV" in df.columns and "enteredCVV" in df.columns:
        out["cvv_match"] = (df["cardCVV"] == df["enteredCVV"]).astype(float)
    else:
        out["cvv_match"] = 0.0
    out["card_present"]       = df["cardPresent"].fillna(0).astype(float)
    out["exp_key_in_match"]   = df["expirationDateKeyInMatch"].fillna(0).astype(float)
    out["pos_on_premises"]    = df["posOnPremises"].fillna(0).astype(float)
    out["recurring"]          = df["recurringAuthInd"].fillna(0).astype(float)

    # ---- categorical features (label-encoded)
    if cat_mappings is None:
        cat_mappings = {}
    for col in CAT_COLS:
        if col in df.columns:
            encoded, mapping = _label_encode(df[col], cat_mappings.get(col))
            cat_mappings[col] = mapping
            out[col] = encoded
        else:
            out[col] = -1

    return out, cat_mappings


def get_labels(df: pd.DataFrame) -> pd.Series:
    return df["isFraud"].fillna(0).astype(int)


# ---------------------------------------------------------------- summary stats

def dataset_summary(splits: dict) -> dict:
    summary = {}
    for name, df in splits.items():
        n = len(df)
        fraud = int(df["isFraud"].sum())
        summary[name] = {
            "n": n,
            "fraud": fraud,
            "fraud_pct": round(100 * fraud / n, 2) if n else 0,
            "start": str(df["transactionDateTime"].min())[:10],
            "end":   str(df["transactionDateTime"].max())[:10],
        }
    return summary
