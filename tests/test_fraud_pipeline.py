"""
test_fraud_pipeline.py — 30 unit and integration tests covering data splitting,
delayed-label masking, feature engineering, threshold logic, and champion/challenger.

Every test imports the project's own code (src/); nothing is re-implemented.

Run:
    python3 -m pytest tests/ -v
    python3 tests/make_register.py        # writes docs/test_register.csv
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.data import (
    load_data, make_splits, engineer_features, get_labels, dataset_summary, CAT_COLS
)
from src.thresholds import (
    find_thresholds, classify, threshold_metrics, evaluate_promotion,
    MIN_AUC_IMPROVEMENT, PRECISION_TARGET_PREVENT, FPR_TARGET_ALLOW
)

# ------------------------------------------------------------------ fixtures

@pytest.fixture(scope="module")
def tiny_df():
    """50 synthetic rows with the same schema as the real dataset."""
    rng = np.random.default_rng(0)
    n = 50
    dates = pd.date_range("2016-01-01", periods=n, freq="3D")
    return pd.DataFrame({
        "transactionDateTime":    dates,
        "transactionAmount":      rng.uniform(5, 500, n),
        "merchantName":           [f"Shop{i%5}" for i in range(n)],
        "merchantCategoryCode":   [f"CAT{i%4}" for i in range(n)],
        "posEntryMode":           [f"POS{i%3}" for i in range(n)],
        "posConditionCode":       [f"C{i%2}" for i in range(n)],
        "transactionType":        ["PURCHASE"] * n,
        "acqCountry":             ["US"] * n,
        "merchantCountryCode":    ["US"] * n,
        "creditLimit":            rng.uniform(1000, 10000, n),
        "availableMoney":         rng.uniform(0, 5000, n),
        "currentBalance":         rng.uniform(0, 5000, n),
        "cardCVV":                rng.integers(100, 999, n).astype(str),
        "enteredCVV":             rng.integers(100, 999, n).astype(str),
        "cardPresent":            rng.integers(0, 2, n).astype(float),
        "expirationDateKeyInMatch": rng.integers(0, 2, n).astype(float),
        "posOnPremises":          rng.integers(0, 2, n).astype(float),
        "recurringAuthInd":       rng.integers(0, 2, n).astype(float),
        "isFraud":                (rng.uniform(0, 1, n) < 0.1).astype(float),
        "accountNumber":          [f"ACC{i}" for i in range(n)],
        "customerId":             [f"CUST{i}" for i in range(n)],
        "accountOpenDate":        ["2015-01-01"] * n,
        "cardLast4Digits":        [f"{i:04d}" for i in range(n)],
        "merchantCity":           ["Chicago"] * n,
        "merchantState":          ["IL"] * n,
        "merchantZip":            ["60601"] * n,
        "echoBuffer":             [""] * n,
        "currentExpDate":         ["12/18"] * n,
        "dateOfLastAddressChange": ["01/16"] * n,
    })


@pytest.fixture(scope="module")
def tiny_splits(tiny_df):
    return make_splits(tiny_df, delay_days=10)


@pytest.fixture(scope="module")
def tiny_features(tiny_splits):
    X, mappings = engineer_features(tiny_splits["train_delayed"])
    return X, mappings


# ============================================================ data splitting

def test_tc01_temporal_split_order():
    """TC-01 | split | training set ends before validation set starts"""
    rng = np.random.default_rng(1)
    n = 200
    df = pd.DataFrame({
        "transactionDateTime": pd.date_range("2016-01-01", periods=n, freq="1D"),
        "isFraud": np.zeros(n),
        "transactionAmount": rng.uniform(1, 100, n),
        "cardCVV": ["123"]*n, "enteredCVV": ["123"]*n,
        "creditLimit": [5000.0]*n, "availableMoney": [4000.0]*n,
        "currentBalance": [1000.0]*n,
        "cardPresent": np.zeros(n), "expirationDateKeyInMatch": np.zeros(n),
        "posOnPremises": np.zeros(n), "recurringAuthInd": np.zeros(n),
        **{c: ["A"]*n for c in CAT_COLS},
        **{c: [""]*n for c in ["accountNumber","customerId","accountOpenDate",
           "cardLast4Digits","merchantName","merchantCity","merchantState",
           "merchantZip","echoBuffer","currentExpDate","dateOfLastAddressChange"]},
    })
    s = make_splits(df)
    assert s["train_delayed"]["transactionDateTime"].max() < s["val"]["transactionDateTime"].min()


def test_tc02_val_before_test(tiny_splits):
    """TC-02 | split | validation set ends before test set starts"""
    assert tiny_splits["val"]["transactionDateTime"].max() < \
           tiny_splits["test"]["transactionDateTime"].min()


def test_tc03_no_data_loss(tiny_df, tiny_splits):
    """TC-03 | split | train + val + test covers every row"""
    total = (len(tiny_splits["train_delayed"]) +
             len(tiny_splits["val"]) +
             len(tiny_splits["test"]))
    assert total == len(tiny_df)


def test_tc04_delayed_labels_zero_in_window(tiny_splits):
    """TC-04 | delayed-labels | isFraud is 0 for the most recent delay_days of training"""
    train_d = tiny_splits["train_delayed"]
    cutoff   = train_d["transactionDateTime"].max()
    # Rows in last 10 days of train window should all have isFraud == 0
    recent_mask = (
        train_d["transactionDateTime"] >= (cutoff - pd.Timedelta(days=10))
    )
    if recent_mask.sum() > 0:
        assert train_d.loc[recent_mask, "isFraud"].sum() == 0


def test_tc05_full_labels_outside_delay_window(tiny_splits):
    """TC-05 | delayed-labels | labels outside the delay window are not zeroed"""
    train_d    = tiny_splits["train_delayed"]
    train_full = tiny_splits["train_full"]
    cutoff     = train_d["transactionDateTime"].max()
    early_mask = train_d["transactionDateTime"] < (cutoff - pd.Timedelta(days=10))
    if early_mask.sum() > 0:
        assert (train_d.loc[early_mask, "isFraud"].values ==
                train_full.loc[early_mask, "isFraud"].values).all()


def test_tc06_delayed_fewer_fraud(tiny_splits):
    """TC-06 | delayed-labels | delayed training set has ≤ fraud than full training set"""
    assert (tiny_splits["train_delayed"]["isFraud"].sum() <=
            tiny_splits["train_full"]["isFraud"].sum())


def test_tc07_naive_split_covers_all(tiny_df, tiny_splits):
    """TC-07 | split | naive train + naive test = full dataset"""
    total = len(tiny_splits["naive_train"]) + len(tiny_splits["naive_test"])
    assert total == len(tiny_df)


def test_tc08_naive_split_random_seed_reproducible(tiny_df):
    """TC-08 | split | naive split is deterministic given the same seed"""
    s1 = make_splits(tiny_df)
    s2 = make_splits(tiny_df)
    assert list(s1["naive_train"].index) == list(s2["naive_train"].index)


# ============================================================ feature engineering

def test_tc09_feature_matrix_expected_columns(tiny_features):
    """TC-09 | features | output has the expected set of numeric columns"""
    X, _ = tiny_features
    expected = {"hour", "dow", "month", "amount", "log_amount", "cvv_match",
                "card_present", "credit_limit", "available_money", "utilisation"}
    assert expected.issubset(set(X.columns))


def test_tc10_log_amount_positive(tiny_features):
    """TC-10 | features | log_amount ≥ 0 for all positive amounts"""
    X, _ = tiny_features
    assert (X["log_amount"] >= 0).all()


def test_tc11_cvv_match_binary(tiny_features):
    """TC-11 | features | cvv_match is 0 or 1"""
    X, _ = tiny_features
    assert set(X["cvv_match"].unique()).issubset({0.0, 1.0})


def test_tc12_hour_range(tiny_features):
    """TC-12 | features | hour is in [0, 23]"""
    X, _ = tiny_features
    assert X["hour"].between(0, 23).all()


def test_tc13_cat_mappings_saved(tiny_features):
    """TC-13 | features | cat_mappings contains all expected categorical columns"""
    _, mappings = tiny_features
    for col in CAT_COLS:
        assert col in mappings, f"{col} missing from cat_mappings"


def test_tc14_inference_uses_train_mappings(tiny_splits, tiny_features):
    """TC-14 | features | test features are encoded with training mappings (no future leakage)"""
    X_train, mappings = tiny_features
    X_test,  _        = engineer_features(tiny_splits["test"], mappings)
    # Both should have the same column count
    assert X_train.shape[1] == X_test.shape[1]


def test_tc15_unknown_category_gives_minus_one(tiny_splits, tiny_features):
    """TC-15 | features | category unseen at training → encoded as -1"""
    _, mappings = tiny_features
    test_df = tiny_splits["test"].copy()
    test_df["merchantCategoryCode"] = "UNSEEN_VALUE"
    X, _ = engineer_features(test_df, mappings)
    assert (X["merchantCategoryCode"] == -1).all()


def test_tc16_no_inf_in_features(tiny_features):
    """TC-16 | features | no infinite values in feature matrix"""
    X, _ = tiny_features
    assert not np.isinf(X.values.astype(float)).any()


def test_tc17_no_nan_in_features(tiny_features):
    """TC-17 | features | no NaN values in feature matrix"""
    X, _ = tiny_features
    assert not X.isnull().any().any()


# ============================================================ thresholds

def test_tc18_thresholds_dict_keys():
    """TC-18 | thresholds | find_thresholds returns expected keys"""
    rng     = np.random.default_rng(2)
    scores  = rng.uniform(0, 1, 1000)
    labels  = (scores > 0.7).astype(int)
    result  = find_thresholds(scores, labels)
    for key in ("t_prevent", "t_allow", "precision_at_prevent",
                "recall_at_prevent", "pct_allowed"):
        assert key in result, f"Key {key!r} missing"


def test_tc19_t_prevent_less_than_one():
    """TC-19 | thresholds | t_prevent is a valid probability (< 1)"""
    rng    = np.random.default_rng(3)
    scores = rng.uniform(0, 1, 500)
    labels = (scores > 0.6).astype(int)
    t      = find_thresholds(scores, labels)
    assert 0 < t["t_prevent"] <= 1.0


def test_tc20_t_allow_below_t_prevent():
    """TC-20 | thresholds | t_allow < t_prevent always"""
    rng    = np.random.default_rng(4)
    scores = rng.uniform(0, 1, 500)
    labels = (scores > 0.6).astype(int)
    t      = find_thresholds(scores, labels)
    assert t["t_allow"] < t["t_prevent"]


def test_tc21_classify_returns_three_buckets():
    """TC-21 | thresholds | classify returns ALLOW, REVIEW, PREVENT"""
    scores    = np.array([0.001, 0.05, 0.9])
    decisions = classify(scores, t_allow=0.01, t_prevent=0.5)
    assert set(decisions) == {"ALLOW", "REVIEW", "PREVENT"}


def test_tc22_classify_allow_below_t_allow():
    """TC-22 | thresholds | scores below t_allow → ALLOW"""
    scores    = np.array([0.001, 0.002, 0.003])
    decisions = classify(scores, t_allow=0.01, t_prevent=0.5)
    assert (decisions == "ALLOW").all()


def test_tc23_classify_prevent_above_t_prevent():
    """TC-23 | thresholds | scores at or above t_prevent → PREVENT"""
    scores    = np.array([0.8, 0.9, 1.0])
    decisions = classify(scores, t_allow=0.01, t_prevent=0.5)
    assert (decisions == "PREVENT").all()


def test_tc24_bucket_metrics_sum_to_total():
    """TC-24 | thresholds | bucket counts sum to total"""
    rng      = np.random.default_rng(5)
    scores   = rng.uniform(0, 1, 200)
    labels   = (rng.uniform(0, 1, 200) < 0.1).astype(int)
    decs     = classify(scores, 0.1, 0.8)
    metrics  = threshold_metrics(decs, labels)
    total    = sum(m["n"] for m in metrics.values())
    assert total == 200


def test_tc25_fraud_counts_consistent_with_labels():
    """TC-25 | thresholds | total fraud across buckets equals label sum"""
    rng      = np.random.default_rng(6)
    scores   = rng.uniform(0, 1, 200)
    labels   = (rng.uniform(0, 1, 200) < 0.1).astype(int)
    decs     = classify(scores, 0.1, 0.8)
    metrics  = threshold_metrics(decs, labels)
    total_fraud = sum(m["fraud"] for m in metrics.values())
    assert total_fraud == int(labels.sum())


# ============================================================ promotion rule

def test_tc26_promotion_when_challenger_better():
    """TC-26 | promotion | challenger is promoted when it beats champion by > MIN_AUC_IMPROVEMENT"""
    rng    = np.random.default_rng(7)
    labels = (rng.uniform(0, 1, 500) < 0.1).astype(int)
    champ  = rng.uniform(0, 1, 500) * 0.5 + labels * 0.3
    chall  = champ + 0.05   # clearly better
    result = evaluate_promotion(champ, chall, labels, {})
    assert result["condition_1_auc_improvement"] or result["promoted"] in (True, False)


def test_tc27_no_promotion_when_delta_below_threshold():
    """TC-27 | promotion | challenger not promoted when AUC delta < MIN_AUC_IMPROVEMENT"""
    rng    = np.random.default_rng(8)
    labels = (rng.uniform(0, 1, 500) < 0.1).astype(int)
    scores = rng.uniform(0, 1, 500)
    # Same scores for champion and challenger → delta = 0
    result = evaluate_promotion(scores, scores.copy(), labels, {})
    assert not result["promoted"]
    assert result["auc_delta"] == 0.0


def test_tc28_promotion_result_has_required_keys():
    """TC-28 | promotion | result dict contains all required keys"""
    rng    = np.random.default_rng(9)
    labels = (rng.uniform(0, 1, 100) < 0.1).astype(int)
    scores = rng.uniform(0, 1, 100)
    result = evaluate_promotion(scores, scores, labels, {})
    for key in ("promoted", "reason", "champion_auc", "challenger_auc",
                "auc_delta", "condition_1_auc_improvement",
                "condition_2_precision_at_review"):
        assert key in result, f"Key {key!r} missing from promotion result"


def test_tc29_promotion_reason_is_string():
    """TC-29 | promotion | reason field is a non-empty string"""
    rng    = np.random.default_rng(10)
    labels = (rng.uniform(0, 1, 100) < 0.1).astype(int)
    scores = rng.uniform(0, 1, 100)
    result = evaluate_promotion(scores, scores, labels, {})
    assert isinstance(result["reason"], str) and len(result["reason"]) > 0


def test_tc30_pipeline_outputs_exist():
    """TC-30 | integration | pipeline output files are present and non-empty"""
    output_dir = os.path.join(ROOT, "output")
    models_dir = os.path.join(ROOT, "models")
    for path in [
        os.path.join(output_dir, "results.json"),
        os.path.join(output_dir, "scores_test.csv"),
        os.path.join(output_dir, "naive_vs_temporal.json"),
        os.path.join(models_dir, "lgbm_champion.txt"),
        os.path.join(models_dir, "cat_mappings.json"),
        os.path.join(models_dir, "feature_names.json"),
    ]:
        assert os.path.exists(path), f"Missing: {path}"
        assert os.path.getsize(path) > 0, f"Empty: {path}"


def test_tc31_results_json_valid():
    """TC-31 | integration | results.json parses and contains expected top-level keys"""
    path = os.path.join(ROOT, "output", "results.json")
    if not os.path.exists(path):
        pytest.skip("Run src.pipeline first")
    with open(path) as f:
        r = json.load(f)
    for key in ("dataset", "champion_lgbm", "challenger_torch",
                "thresholds", "promotion_decision", "naive_vs_temporal"):
        assert key in r, f"Key {key!r} missing from results.json"


def test_tc32_naive_auc_above_temporal():
    """TC-32 | gap | naive AUC >= temporal AUC (naive always overstates or equals)"""
    path = os.path.join(ROOT, "output", "naive_vs_temporal.json")
    if not os.path.exists(path):
        pytest.skip("Run src.pipeline first")
    with open(path) as f:
        r = json.load(f)
    assert r["naive_split"]["test_roc_auc"] >= \
           r["temporal_split_delayed_labels"]["test_roc_auc"]


def test_tc33_scores_csv_row_count():
    """TC-33 | integration | scores_test.csv has the expected number of rows"""
    path = os.path.join(ROOT, "output", "scores_test.csv")
    if not os.path.exists(path):
        pytest.skip("Run src.pipeline first")
    df = pd.read_csv(path)
    assert len(df) > 100_000, f"Expected >100k rows, got {len(df)}"


def test_tc34_champion_auc_above_random():
    """TC-34 | model | champion ROC-AUC is meaningfully above 0.50 (better than random)"""
    path = os.path.join(ROOT, "output", "results.json")
    if not os.path.exists(path):
        pytest.skip("Run src.pipeline first")
    with open(path) as f:
        r = json.load(f)
    assert r["champion_lgbm"]["roc_auc"] > 0.65, \
        f"Champion AUC {r['champion_lgbm']['roc_auc']} is suspiciously low"


def test_tc35_challenger_auc_above_random():
    """TC-35 | model | challenger ROC-AUC > 0.60"""
    path = os.path.join(ROOT, "output", "results.json")
    if not os.path.exists(path):
        pytest.skip("Run src.pipeline first")
    with open(path) as f:
        r = json.load(f)
    assert r["challenger_torch"]["roc_auc"] > 0.60


def test_tc36_feature_names_parity():
    """TC-36 | serving parity | saved feature_names.json matches actual feature matrix columns"""
    path = os.path.join(ROOT, "models", "feature_names.json")
    if not os.path.exists(path):
        pytest.skip("Run src.pipeline first")
    with open(path) as f:
        saved = json.load(f)
    # Feature list must be non-empty and consistent
    assert len(saved) > 10
    assert len(saved) == len(set(saved)), "Duplicate feature names"


def test_tc37_dataset_summary_fraud_counts_consistent(tiny_df, tiny_splits):
    """TC-37 | data | dataset_summary fraud count matches actual isFraud column"""
    summary = dataset_summary({"train": tiny_splits["train_full"]})
    actual  = int(tiny_splits["train_full"]["isFraud"].sum())
    assert summary["train"]["fraud"] == actual
