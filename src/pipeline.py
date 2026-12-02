"""
pipeline.py — end-to-end runner.

Produces:
  output/results.json          — all metrics, thresholds, promotion decision
  output/scores_test.csv       — per-transaction scores (champion & challenger)
  output/naive_vs_temporal.json — the gap comparison
  models/lgbm_champion.txt     — LightGBM booster
  models/torch_challenger.pt   — PyTorch state dict
  models/cat_mappings.json     — categorical label encodings (needed at serving time)
  models/feature_names.json    — ordered feature list (parity check)
  output/feature_importance.csv

Run from project root:
    python3 -m src.pipeline
"""

from __future__ import annotations

import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT, "data", "transactions.txt")

from src.data      import load_data, make_splits, engineer_features, get_labels, dataset_summary
from src.lgbm_model  import train_lgbm, evaluate_lgbm, feature_importances
from src.torch_model import train_torch, predict_torch, evaluate_torch
from src.thresholds  import find_thresholds, classify, threshold_metrics, evaluate_promotion


def banner(msg):
    print(f"\n{'─'*60}\n  {msg}\n{'─'*60}")


def run():
    t0 = time.time()
    os.makedirs(os.path.join(ROOT, "output"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)

    # ---------------------------------------------------------------- 1. Load
    banner("Loading data")
    df = load_data(DATA_PATH)
    print(f"  {len(df):,} transactions, {df['transactionDateTime'].min().date()} "
          f"to {df['transactionDateTime'].max().date()}")
    print(f"  fraud: {int(df['isFraud'].sum()):,} ({100*df['isFraud'].mean():.2f}%)")

    # ---------------------------------------------------------------- 2. Split
    banner("Creating temporal splits")
    splits = make_splits(df)
    summary = dataset_summary(splits)
    for name, s in summary.items():
        print(f"  {name:20s}: {s['n']:7,} rows, {s['fraud']:5,} fraud "
              f"({s['fraud_pct']:.2f}%), {s['start']} → {s['end']}")

    # ---------------------------------------------------------------- 3. Features
    banner("Engineering features")
    X_train, cat_mappings = engineer_features(splits["train_delayed"])
    y_train = get_labels(splits["train_delayed"])

    X_train_full, _    = engineer_features(splits["train_full"],    cat_mappings)
    y_train_full       = get_labels(splits["train_full"])  # noqa: F841

    X_val, _  = engineer_features(splits["val"],  cat_mappings)
    y_val     = get_labels(splits["val"])

    X_test, _ = engineer_features(splits["test"], cat_mappings)
    y_test    = get_labels(splits["test"])

    # Naive split features (for gap comparison)
    X_naive_train, naive_mappings = engineer_features(splits["naive_train"])
    y_naive_train                 = get_labels(splits["naive_train"])
    X_naive_test, _               = engineer_features(splits["naive_test"], naive_mappings)
    y_naive_test                  = get_labels(splits["naive_test"])

    # Save cat_mappings and feature names (serving parity)
    with open(os.path.join(ROOT, "models", "cat_mappings.json"), "w") as f:
        json.dump({k: {str(kk): vv for kk, vv in v.items()} for k, v in cat_mappings.items()}, f)
    with open(os.path.join(ROOT, "models", "feature_names.json"), "w") as f:
        json.dump(list(X_train.columns), f)

    print(f"  Feature matrix: {X_train.shape[1]} features × {len(X_train):,} train rows")

    # ---------------------------------------------------------------- 4. Naive baseline (gap measurement)
    banner("Naive random-split baseline (AUC overstatement)")
    naive_res  = train_lgbm(X_naive_train, y_naive_train, X_naive_test, y_naive_test)
    naive_eval = evaluate_lgbm(naive_res["model"], X_naive_test, y_naive_test)
    naive_self = evaluate_lgbm(naive_res["model"], X_naive_train, y_naive_train)
    print(f"  Naive split  → test  AUC {naive_eval['roc_auc']:.4f}  AP {naive_eval['avg_precision']:.4f}")
    print(f"  (train AUC:  {naive_self['roc_auc']:.4f}  — inflated by future info leakage)")

    # ---------------------------------------------------------------- 5. Champion LightGBM (temporal)
    banner("LightGBM champion — temporal / delayed-label split")
    champ_res  = train_lgbm(X_train, y_train, X_val, y_val)
    champ_eval = evaluate_lgbm(champ_res["model"], X_test, y_test)
    champ_ap_val = evaluate_lgbm(champ_res["model"], X_val, y_val)  # noqa: F841
    print(f"  Best round:  {champ_res['best_round']}")
    print(f"  Val  AUC:    {champ_res['val_auc']:.4f}")
    print(f"  Test AUC:    {champ_eval['roc_auc']:.4f}  AP {champ_eval['avg_precision']:.4f}")
    auc_gap = naive_eval["roc_auc"] - champ_eval["roc_auc"]
    print(f"\n  AUC overstatement (naive − temporal): {auc_gap:+.4f} ({auc_gap*100:.2f} pp)")

    champ_res["model"].save_model(os.path.join(ROOT, "models", "lgbm_champion.txt"))

    fi = feature_importances(champ_res["model"])
    fi.to_csv(os.path.join(ROOT, "output", "feature_importance.csv"), index=False)
    print("\n  Top 10 features (by gain):")
    for _, row in fi.head(10).iterrows():
        print(f"    {row['feature']:35s}  gain={row['gain']:.0f}  splits={row['split']}")

    # ---------------------------------------------------------------- 6. Thresholds (set on val set)
    banner("Setting allow / review / prevent thresholds on validation set")
    champ_val_scores = champ_res["model"].predict(X_val)
    thresholds = find_thresholds(champ_val_scores, y_val.values)
    print(f"  t_allow   = {thresholds['t_allow']:.4f}  "
          f"(fraud rate below: {100*thresholds['fraud_rate_below_allow']:.3f}%, "
          f"pct allowed: {100*thresholds['pct_allowed']:.1f}%)")
    print(f"  t_prevent = {thresholds['t_prevent']:.4f}  "
          f"(precision: {100*thresholds['precision_at_prevent']:.1f}%, "
          f"recall: {100*thresholds['recall_at_prevent']:.1f}%)")

    # Bucket distribution on test set
    champ_test_scores = champ_res["model"].predict(X_test)
    decisions = classify(champ_test_scores, thresholds["t_allow"], thresholds["t_prevent"])
    bucket_metrics = threshold_metrics(decisions, y_test.values)
    print("\n  Test set bucket distribution:")
    for bucket, m in bucket_metrics.items():
        print(f"    {bucket:8s}: {m['n']:5,} ({m['pct']:5.1f}%)  "
              f"fraud {m['fraud']:4,}  fraud-rate {m['fraud_rate']:.2f}%")

    # ---------------------------------------------------------------- 7. PyTorch challenger
    banner("PyTorch MLP challenger")
    torch_res  = train_torch(X_train, y_train, X_val, y_val, cat_mappings, epochs=15)
    torch_eval = evaluate_torch(torch_res, X_test, y_test)
    chall_scores = predict_torch(torch_res, X_test)
    print(f"  Best val AUC: {torch_res['best_val_auc']:.4f}")
    print(f"  Test AUC:     {torch_eval['roc_auc']:.4f}  AP {torch_eval['avg_precision']:.4f}")

    import torch
    torch.save(torch_res["model"].state_dict(), os.path.join(ROOT, "models", "torch_challenger.pt"))

    # ---------------------------------------------------------------- 8. Promotion decision
    banner("Champion / challenger promotion decision (pre-registered rule)")
    promotion = evaluate_promotion(
        champ_test_scores, chall_scores, y_test.values, thresholds
    )
    verdict = "✅ PROMOTED" if promotion["promoted"] else "❌ NOT PROMOTED"
    print(f"  {verdict}")
    print(f"  {promotion['reason']}")

    # ---------------------------------------------------------------- 9. Outputs
    banner("Saving outputs")

    # Scores CSV
    test_df = splits["test"].copy()
    test_df["score_champion"]   = champ_test_scores
    test_df["score_challenger"] = chall_scores
    test_df["decision_champion"] = decisions
    test_df["isFraud_true"] = y_test.values
    test_df[["transactionDateTime", "transactionAmount", "merchantName",
             "isFraud_true", "score_champion", "score_challenger",
             "decision_champion"]].to_csv(
        os.path.join(ROOT, "output", "scores_test.csv"), index=False
    )

    # Naive vs temporal JSON
    naive_vs_temporal = {
        "naive_split": {
            "test_roc_auc":    naive_eval["roc_auc"],
            "test_avg_prec":   naive_eval["avg_precision"],
            "train_roc_auc":   naive_self["roc_auc"],
            "note": "Random 70/30 split; test set leaks future transactions into training."
        },
        "temporal_split_delayed_labels": {
            "test_roc_auc":    champ_eval["roc_auc"],
            "test_avg_prec":   champ_eval["avg_precision"],
            "note": f"Train on first 70% of time; labels hidden for last {30} days of training window."
        },
        "auc_overstatement_pp": round((naive_eval["roc_auc"] - champ_eval["roc_auc"]) * 100, 2),
        "conclusion": (
            "Naive random split overstates ROC-AUC by "
            f"{round((naive_eval['roc_auc'] - champ_eval['roc_auc'])*100, 2)} percentage points. "
            "This occurs because: (1) future transactions are included in the training set "
            "(data leakage); (2) labels for recent purchases are revealed early "
            "(chargeback delay ignored).  A fraud model evaluated on a random split "
            "will appear better than it performs in production."
        ),
    }
    with open(os.path.join(ROOT, "output", "naive_vs_temporal.json"), "w") as f:
        json.dump(naive_vs_temporal, f, indent=2)

    # Full results JSON
    results = {
        "dataset": {
            "source": "Capital One public DS challenge dataset (2020)",
            "url": "https://github.com/CapitalOneRecruiting/DS",
            "total_transactions": len(df),
            "fraud_transactions": int(df["isFraud"].sum()),
            "fraud_rate_pct": round(100 * df["isFraud"].mean(), 3),
            "date_range": f"{df['transactionDateTime'].min().date()} to {df['transactionDateTime'].max().date()}",
        },
        "split_summary": summary,
        "naive_vs_temporal": naive_vs_temporal,
        "champion_lgbm": {
            **champ_eval,
            "val_auc": round(champ_res["val_auc"], 4),
            "best_round": champ_res["best_round"],
            "params": champ_res["model"].params,
        },
        "challenger_torch": {
            **torch_eval,
            "best_val_auc": round(torch_res["best_val_auc"], 4),
            "architecture": "MLP: continuous BN → [512 BN ReLU drop0.3] → [256 BN ReLU drop0.3] → 1, entity embeddings for 6 categoricals",
        },
        "thresholds": thresholds,
        "bucket_distribution_test": bucket_metrics,
        "promotion_decision": promotion,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(ROOT, "output", "results.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)

    print("\n  ✓ output/results.json")
    print(f"  ✓ output/scores_test.csv  ({len(test_df):,} rows)")
    print("  ✓ output/naive_vs_temporal.json")
    print("  ✓ output/feature_importance.csv")
    print("  ✓ models/lgbm_champion.txt")
    print("  ✓ models/torch_challenger.pt")
    print("  ✓ models/cat_mappings.json")
    print("  ✓ models/feature_names.json")
    print(f"\n  Total time: {round(time.time()-t0, 1)}s")

    return results


if __name__ == "__main__":
    run()
