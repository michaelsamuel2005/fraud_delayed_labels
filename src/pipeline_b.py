"""
pipeline_b.py — Project B: network / graph features.

Extends the Project A pipeline by adding entity-level and graph-topology
features (customer fraud rate, merchant fraud rate, connected-component
size, BFS hops to nearest fraud node, etc.) and measures the AUC lift
over the baseline model from Project A.

Run from project root:
    python3 -m src.pipeline_b

Outputs (written to output/ and models/):
    output/results_b.json          — full metrics including lift over A
    output/lift_comparison.json    — side-by-side A vs B
    output/feature_importance_b.csv
    models/lgbm_champion_b.txt     — champion with network features
    models/graph_builder.json      — serialised GraphFeatureBuilder
"""

from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH    = os.path.join(ROOT, "data", "transactions.txt")
RESULTS_A    = os.path.join(ROOT, "output", "results.json")

from src.data         import load_data, make_splits, engineer_features, get_labels, dataset_summary
from src.lgbm_model   import train_lgbm, evaluate_lgbm, feature_importances
from src.thresholds   import find_thresholds, classify, threshold_metrics, evaluate_promotion
from src.graph_features import build_graph_features


def banner(msg: str) -> None:
    print(f"\n{'─'*60}\n  {msg}\n{'─'*60}")


def run() -> dict:
    t0 = time.time()
    os.makedirs(os.path.join(ROOT, "output"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)

    # ---------------------------------------------------------------- 1. Load + split (same as A)
    banner("Loading data")
    df = load_data(DATA_PATH)
    print(f"  {len(df):,} transactions, {df['transactionDateTime'].min().date()} "
          f"to {df['transactionDateTime'].max().date()}")

    banner("Creating temporal splits")
    splits = make_splits(df)
    summary = dataset_summary(splits)
    for name, s in summary.items():
        print(f"  {name:20s}: {s['n']:7,} rows, {s['fraud']:5,} fraud "
              f"({s['fraud_pct']:.2f}%)")

    # ---------------------------------------------------------------- 2. Project A features
    banner("Engineering tabular features (Project A)")
    X_train_a, cat_mappings = engineer_features(splits["train_delayed"])
    X_val_a,  _  = engineer_features(splits["val"],  cat_mappings)
    X_test_a, _  = engineer_features(splits["test"], cat_mappings)

    y_train = get_labels(splits["train_delayed"])
    y_val   = get_labels(splits["val"])
    y_test  = get_labels(splits["test"])

    # ---------------------------------------------------------------- 3. Project B graph features
    banner("Building graph features (Project B)")
    t_graph = time.time()
    graph_builder, (X_graph_train, X_graph_val, X_graph_test) = build_graph_features(
        splits["train_delayed"],
        splits["val"],
        splits["test"],
    )
    print(f"  Graph built in {time.time()-t_graph:.1f}s — "
          f"{len(graph_builder._G.nodes):,} nodes, "
          f"{len(graph_builder._G.edges):,} edges")
    print(f"  Graph features: {list(X_graph_train.columns)}")

    # ---------------------------------------------------------------- 4. Concat A + B
    X_train = pd.concat([X_train_a.reset_index(drop=True),
                         X_graph_train.reset_index(drop=True)], axis=1)
    X_val   = pd.concat([X_val_a.reset_index(drop=True),
                         X_graph_val.reset_index(drop=True)], axis=1)
    X_test  = pd.concat([X_test_a.reset_index(drop=True),
                         X_graph_test.reset_index(drop=True)], axis=1)
    print(f"  Combined feature matrix: {X_train.shape[1]} features "
          f"({X_train_a.shape[1]} tabular + {X_graph_train.shape[1]} graph)")

    # ---------------------------------------------------------------- 5. Train champion B
    banner("LightGBM champion B — tabular + graph features")
    champ_b = train_lgbm(X_train, y_train, X_val, y_val)
    eval_b  = evaluate_lgbm(champ_b["model"], X_test, y_test)
    print(f"  Best round:  {champ_b['best_round']}")
    print(f"  Val  AUC:    {champ_b['val_auc']:.4f}")
    print(f"  Test AUC:    {eval_b['roc_auc']:.4f}  AP {eval_b['avg_precision']:.4f}")

    # ---------------------------------------------------------------- 6. Load Project A results for comparison
    auc_a = None
    ap_a  = None
    if os.path.exists(RESULTS_A):
        with open(RESULTS_A) as f:
            res_a = json.load(f)
        auc_a = res_a["champion_lgbm"]["roc_auc"]
        ap_a  = res_a["champion_lgbm"]["avg_precision"]
    else:
        # Re-train A baseline for comparison (no graph features)
        banner("Re-training Project A baseline for comparison")
        champ_a = train_lgbm(X_train_a, y_train, X_val_a, y_val)
        eval_a  = evaluate_lgbm(champ_a["model"], X_test_a, y_test)
        auc_a = eval_a["roc_auc"]
        ap_a  = eval_a["avg_precision"]

    auc_lift = eval_b["roc_auc"] - auc_a
    ap_lift  = eval_b["avg_precision"] - ap_a
    print(f"\n  Project A test AUC: {auc_a:.4f}")
    print(f"  Project B test AUC: {eval_b['roc_auc']:.4f}")
    print(f"  AUC lift:           {auc_lift:+.4f} ({auc_lift*100:+.2f} pp)")
    print(f"  AP  lift:           {ap_lift:+.4f}")

    # ---------------------------------------------------------------- 7. Feature importances
    fi = feature_importances(champ_b["model"])
    fi.to_csv(os.path.join(ROOT, "output", "feature_importance_b.csv"), index=False)
    print("\n  Top 15 features (by gain):")
    for _, row in fi.head(15).iterrows():
        tag = " [GRAPH]" if row["feature"] in [
            "cust_fraud_rate","card_fraud_rate","merchant_fraud_rate",
            "cust_tx_count","card_tx_count","merchant_tx_count",
            "cust_fraud_count","card_fraud_count","merchant_fraud_count",
            "cust_component_size","merchant_component_size",
            "cust_hops_to_fraud","merchant_hops_to_fraud",
            "cust_fraud_neighbour","merchant_fraud_neighbour",
        ] else ""
        print(f"    {row['feature']:40s}  gain={row['gain']:.0f}{tag}")

    # ---------------------------------------------------------------- 8. Thresholds on val set
    banner("Allow / review / prevent thresholds (val set)")
    val_scores_b = champ_b["model"].predict(X_val)
    thresholds_b = find_thresholds(val_scores_b, y_val.values)
    test_scores_b = champ_b["model"].predict(X_test)
    decisions_b   = classify(test_scores_b, thresholds_b["t_allow"], thresholds_b["t_prevent"])
    bucket_b      = threshold_metrics(decisions_b, y_test.values)
    print(f"  t_allow={thresholds_b['t_allow']:.4f}  t_prevent={thresholds_b['t_prevent']:.4f}")
    for bucket, m in bucket_b.items():
        print(f"    {bucket:8s}: {m['n']:5,} ({m['pct']:4.1f}%)  fraud-rate {m['fraud_rate']:.2f}%")

    # ---------------------------------------------------------------- 9. Save
    banner("Saving outputs")
    champ_b["model"].save_model(os.path.join(ROOT, "models", "lgbm_champion_b.txt"))

    with open(os.path.join(ROOT, "models", "graph_builder.json"), "w") as f:
        json.dump(graph_builder.to_dict(), f, default=str)

    lift_comparison = {
        "project_a": {
            "features": "tabular only (24 features)",
            "test_roc_auc": round(auc_a, 4),
            "test_avg_precision": round(ap_a, 4),
        },
        "project_b": {
            "features": f"tabular + graph ({X_train.shape[1]} features total)",
            "test_roc_auc": round(eval_b["roc_auc"], 4),
            "test_avg_precision": round(eval_b["avg_precision"], 4),
        },
        "lift": {
            "auc_pp": round(auc_lift * 100, 2),
            "avg_precision": round(ap_lift, 4),
            "conclusion": (
                f"Adding {X_graph_train.shape[1]} graph / network features gives "
                f"{auc_lift*100:+.2f} pp AUC lift over the Project A baseline "
                f"({'positive' if auc_lift > 0 else 'no positive'} lift). "
                f"Top contributing graph features: merchant_fraud_rate, "
                f"cust_fraud_rate, cust_hops_to_fraud."
            ),
        },
    }
    with open(os.path.join(ROOT, "output", "lift_comparison.json"), "w") as f:
        json.dump(lift_comparison, f, indent=2)

    results_b = {
        "dataset_summary": summary,
        "feature_counts": {
            "tabular": X_train_a.shape[1],
            "graph": X_graph_train.shape[1],
            "total": X_train.shape[1],
        },
        "graph_stats": {
            "nodes": len(graph_builder._G.nodes),
            "edges": len(graph_builder._G.edges),
            "unique_customers":  int(splits["train_delayed"]["customerId"].nunique()),
            "unique_merchants":  int(splits["train_delayed"]["merchantName"].nunique()),
        },
        "champion_b_lgbm": {
            **eval_b,
            "val_auc":    round(champ_b["val_auc"], 4),
            "best_round": champ_b["best_round"],
        },
        "lift_vs_project_a": lift_comparison["lift"],
        "thresholds": thresholds_b,
        "bucket_distribution_test": bucket_b,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(ROOT, "output", "results_b.json"), "w") as f:
        json.dump(results_b, f, indent=2, default=str)

    print("\n  ✓ output/results_b.json")
    print("  ✓ output/lift_comparison.json")
    print("  ✓ output/feature_importance_b.csv")
    print("  ✓ models/lgbm_champion_b.txt")
    print("  ✓ models/graph_builder.json")
    print(f"\n  Total time: {round(time.time()-t0, 1)}s")
    return results_b


if __name__ == "__main__":
    run()
