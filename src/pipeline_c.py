"""
pipeline_c.py — Project C: velocity features built with the serving code.

Every transaction is replayed in time order through
app.feature_serving.featurise_and_record, the same function the scoring
service runs per request, with a fresh in-memory velocity store.  That gives
the 24 tabular features of Project A plus 18 velocity features (count and
amount per card, customer and merchant over 1 h, 24 h and 7 days).

A LightGBM model is trained on exactly the same delayed-label split and
parameters as the Project A champion, then judged against that champion with
the promotion rule written before Project A was trained
(src/thresholds.evaluate_promotion).  Velocity uses event times and amounts
only, never labels, so replaying the full history leaks no outcomes.

Produces:
  models/lgbm_velocity.txt         LightGBM booster (served as model version "c")
  models/feature_names_c.json      ordered feature list for version "c"
  output/results_c.json            metrics, thresholds, buckets, promotion decision
  output/feature_importance_c.csv

Run from project root:
    python3 -m src.pipeline_c
"""

from __future__ import annotations

import json
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from app.feature_serving import RAW_FIELDS, _load_cat_mappings, build_training_matrix
from app.velocity import VELOCITY_FEATURE_COLS
from src.data import load_data, make_splits, engineer_features, get_labels
from src.lgbm_model import train_lgbm, evaluate_lgbm, feature_importances
from src.thresholds import find_thresholds, classify, threshold_metrics, evaluate_promotion

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT, "data", "transactions.txt")


def banner(msg):
    print(f"\n{'─'*60}\n  {msg}\n{'─'*60}", flush=True)


def run():
    t0 = time.time()

    banner("Loading data and temporal splits (same as Project A)")
    df = load_data(DATA_PATH)
    splits = make_splits(df)
    print(f"  {len(df):,} transactions")

    with open(os.path.join(ROOT, "models", "feature_names.json")) as f:
        tabular_names = json.load(f)
    feature_names = tabular_names + VELOCITY_FEATURE_COLS
    cat_mappings = _load_cat_mappings()

    banner("Replaying every transaction through featurise_and_record")
    t1 = time.time()
    cols = list(RAW_FIELDS)
    rows = (dict(zip(cols, r)) for r in df[cols].itertuples(index=False, name=None))
    X_all = build_training_matrix(rows, cat_mappings, feature_names)
    X_all = pd.DataFrame(X_all, index=df.index, columns=feature_names)
    replay_s = time.time() - t1
    print(f"  {X_all.shape[0]:,} rows × {X_all.shape[1]} features in {replay_s:.0f} s "
          f"({1e6*replay_s/len(df):.0f} µs per transaction)")

    def part(name):
        idx = splits[name].index
        return X_all.loc[idx], get_labels(splits[name])

    X_train, y_train = part("train_delayed")
    X_val,   y_val   = part("val")
    X_test,  y_test  = part("test")

    banner("Training the velocity model (challenger to the Project A champion)")
    res = train_lgbm(X_train, y_train, X_val, y_val)
    model = res["model"]
    test_eval = evaluate_lgbm(model, X_test, y_test)
    print(f"  Val AUC {res['val_auc']:.4f}   Test AUC {test_eval['roc_auc']:.4f}   "
          f"AP {test_eval['avg_precision']:.4f}   best round {res['best_round']}")

    banner("Pre-registered promotion rule against the Project A champion")
    champ = lgb.Booster(model_file=os.path.join(ROOT, "models", "lgbm_champion.txt"))
    Xa_test, _ = engineer_features(splits["test"], {k: dict(v) for k, v in
                                                    json.load(open(os.path.join(ROOT, "models", "cat_mappings.json"))).items()})
    Xa_val, _  = engineer_features(splits["val"], {k: dict(v) for k, v in
                                                   json.load(open(os.path.join(ROOT, "models", "cat_mappings.json"))).items()})
    champ_test = champ.predict(Xa_test[tabular_names])
    champ_val  = champ.predict(Xa_val[tabular_names])
    champ_thr  = find_thresholds(champ_val, y_val.values)
    chall_test = model.predict(X_test)
    promotion  = evaluate_promotion(champ_test, chall_test, y_test.values, champ_thr)
    print(f"  {'PROMOTED' if promotion['promoted'] else 'NOT PROMOTED'}: {promotion['reason']}")

    banner("Allow / review / prevent thresholds (set on validation, applied to test)")
    val_scores = model.predict(X_val)
    thr = find_thresholds(val_scores, y_val.values)
    buckets = threshold_metrics(classify(chall_test, thr["t_allow"], thr["t_prevent"]), y_test.values)
    for b, m in buckets.items():
        print(f"  {b:8s} {m['n']:7,} ({m['pct']:4.1f}%)  fraud {m['fraud']:5,}  rate {m['fraud_rate']:.2f}%")

    model.save_model(os.path.join(ROOT, "models", "lgbm_velocity.txt"))
    with open(os.path.join(ROOT, "models", "feature_names_c.json"), "w") as f:
        json.dump(feature_names, f)
    fi = feature_importances(model)
    fi.to_csv(os.path.join(ROOT, "output", "feature_importance_c.csv"), index=False)

    results = {
        "model": "LightGBM, 24 tabular + 18 velocity features, Project A split and parameters",
        "feature_code": "app.feature_serving.featurise_and_record (shared with the service)",
        "replay_seconds": round(replay_s, 1),
        "velocity_model": {
            "val_auc": round(res["val_auc"], 4),
            "test_roc_auc": round(test_eval["roc_auc"], 4),
            "test_avg_precision": round(test_eval["avg_precision"], 4),
            "best_round": res["best_round"],
        },
        "project_a_champion": {
            "test_roc_auc": round(float(promotion["champion_auc"]), 4),
        },
        "promotion": promotion,
        "thresholds": thr,
        "bucket_distribution_test": buckets,
        "top_features": fi.head(10)[["feature", "gain"]].round(0).to_dict("records"),
        "runtime_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(ROOT, "output", "results_c.json"), "w") as f:
        json.dump(results, f, indent=2, default=float)
    print(f"\n  Saved results_c.json, lgbm_velocity.txt  ({time.time()-t0:.0f} s total)")
    return results


if __name__ == "__main__":
    run()
