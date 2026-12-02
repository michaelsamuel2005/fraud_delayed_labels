"""
lgbm_model.py — LightGBM fraud-detection champion.

Trains on the delayed-label training set, evaluates on the held-out test set,
and also runs the naive random-split baseline to quantify the overstatement.

Usage
-----
    from src.lgbm_model import train_lgbm, evaluate_lgbm

    result = train_lgbm(X_train, y_train, X_val, y_val)
    metrics = evaluate_lgbm(result["model"], X_test, y_test)
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict
from typing import Dict, Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

LGBM_PARAMS = {
    "objective":        "binary",
    "metric":           "auc",
    "learning_rate":    0.05,
    "num_leaves":       127,
    "min_child_samples": 50,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq":     1,
    "lambda_l1":        0.1,
    "lambda_l2":        0.1,
    "verbose":          -1,
    "n_jobs":           -1,
    "seed":             42,
}

MAX_ROUNDS    = 1000
EARLY_STOP    = 50


def train_lgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    params: dict | None = None,
) -> Dict[str, Any]:
    """Train LightGBM with early stopping on the validation set."""
    p = {**LGBM_PARAMS, **(params or {})}
    dtrain = lgb.Dataset(X_train, label=y_train)
    dval   = lgb.Dataset(X_val,   label=y_val, reference=dtrain)

    callbacks = [lgb.early_stopping(EARLY_STOP, verbose=False),
                 lgb.log_evaluation(-1)]

    model = lgb.train(
        p, dtrain,
        num_boost_round=MAX_ROUNDS,
        valid_sets=[dval],
        callbacks=callbacks,
    )
    best_round = model.best_iteration
    val_auc    = roc_auc_score(y_val, model.predict(X_val))
    return {"model": model, "best_round": best_round, "val_auc": val_auc}


def evaluate_lgbm(model: lgb.Booster, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
    scores = model.predict(X)
    return {
        "roc_auc": round(roc_auc_score(y, scores), 4),
        "avg_precision": round(average_precision_score(y, scores), 4),
        "n": len(y),
        "fraud": int(y.sum()),
    }


def feature_importances(model: lgb.Booster) -> pd.DataFrame:
    fi = pd.DataFrame({
        "feature": model.feature_name(),
        "gain":    model.feature_importance("gain"),
        "split":   model.feature_importance("split"),
    }).sort_values("gain", ascending=False).reset_index(drop=True)
    return fi
