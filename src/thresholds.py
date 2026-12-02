"""
thresholds.py — allow / review / prevent score thresholds and champion/challenger.

Ravelin describes three decision buckets:
  ALLOW    — high-confidence genuine; pass through without friction
  REVIEW   — uncertain; flag for manual or automated review
  PREVENT  — high-confidence fraud; block

We set two score thresholds on the *validation set* precision-recall curve:
  t_prevent : minimum score above which precision ≥ PRECISION_TARGET_PREVENT
  t_allow   : maximum score below which fraud rate ≤ FPR_TARGET_ALLOW

Everything between the two thresholds is REVIEW.

Champion/challenger promotion rule (pre-registered before training)
--------------------------------------------------------------------
The LightGBM model trained on the delayed-label split is the champion.
The PyTorch MLP is the challenger.

Promotion condition (must hold on the held-out test set):
  1. Challenger ROC-AUC > Champion ROC-AUC + MIN_AUC_IMPROVEMENT
  2. At the same REVIEW_RATE, challenger precision ≥ champion precision
  3. Neither condition may be evaluated before the champion thresholds are fixed.

If condition 1 AND 2 both hold → PROMOTED.
Otherwise → NOT_PROMOTED (champion stays in production).
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_auc_score, average_precision_score

# ---------------------------------------------------------------- targets

PRECISION_TARGET_PREVENT = 0.60   # above t_prevent: at least 60% are real fraud
FPR_TARGET_ALLOW         = 0.005  # below t_allow:   miss rate < 0.5% of fraud
REVIEW_RATE_TARGET       = 0.10   # target ~10% of transactions go to review

MIN_AUC_IMPROVEMENT      = 0.002  # challenger must beat champion by at least 0.2 pp AUC


# -------------------------------------------------------------- threshold logic

def find_thresholds(
    scores: np.ndarray,
    labels: np.ndarray,
    precision_target: float = PRECISION_TARGET_PREVENT,
    fpr_target: float       = FPR_TARGET_ALLOW,
) -> Dict[str, float]:
    """
    Compute t_prevent and t_allow from the validation-set scores.

    Returns
    -------
    dict with keys: t_prevent, t_allow,
                    precision_at_prevent, recall_at_prevent,
                    fraud_rate_below_allow, pct_allowed
    """
    prec, rec, thresh = precision_recall_curve(labels, scores)
    # thresh has len = len(prec) - 1 (sklearn appends 1.0 at the end)
    # We want the lowest threshold where precision >= precision_target
    t_prevent = None
    for p, r, t in zip(prec[:-1], rec[:-1], thresh):
        if p >= precision_target:
            t_prevent = t
            prec_at_prev = p
            rec_at_prev  = r
            break

    if t_prevent is None:
        # Fallback: use the threshold at peak precision
        idx = np.argmax(prec[:-1])
        t_prevent    = float(thresh[idx])
        prec_at_prev = float(prec[idx])
        rec_at_prev  = float(rec[idx])

    # t_allow: highest threshold where fraud-rate-below ≤ fpr_target
    # fraud_rate_below(t) = P(fraud | score < t)
    sorted_scores = np.sort(scores)
    t_allow_candidates = sorted_scores[sorted_scores < t_prevent]
    best_allow = 0.0
    if len(t_allow_candidates) > 0:
        for t in t_allow_candidates[::-1]:   # start from highest
            below_mask = scores < t
            if below_mask.sum() == 0:
                continue
            fraud_rate = labels[below_mask].mean()
            if fraud_rate <= fpr_target:
                best_allow = float(t)
                break

    allowed_mask      = scores < best_allow
    pct_allowed       = float(allowed_mask.mean())
    fraud_rate_below  = float(labels[allowed_mask].mean()) if allowed_mask.sum() > 0 else 0.0

    return {
        "t_prevent":          float(t_prevent),
        "t_allow":            float(best_allow),
        "precision_at_prevent": float(prec_at_prev),
        "recall_at_prevent":    float(rec_at_prev),
        "fraud_rate_below_allow": fraud_rate_below,
        "pct_allowed":          pct_allowed,
    }


def classify(scores: np.ndarray, t_allow: float, t_prevent: float) -> np.ndarray:
    """Return array of 'ALLOW', 'REVIEW', 'PREVENT' strings."""
    out = np.full(len(scores), "REVIEW", dtype=object)
    out[scores <  t_allow]   = "ALLOW"
    out[scores >= t_prevent] = "PREVENT"
    return out


def threshold_metrics(
    decisions: np.ndarray,
    labels: np.ndarray,
) -> Dict[str, float | int]:
    """Confusion metrics per bucket."""
    total   = len(labels)
    results = {}
    for bucket in ("ALLOW", "REVIEW", "PREVENT"):
        mask    = decisions == bucket
        n       = int(mask.sum())
        fraud   = int(labels[mask].sum())
        genuine = n - fraud
        results[bucket] = {
            "n": n,
            "pct": round(100 * n / total, 1),
            "fraud": fraud,
            "genuine": genuine,
            "fraud_rate": round(100 * fraud / n, 2) if n else 0,
        }
    return results


# -------------------------------------------------- champion/challenger rule

def evaluate_promotion(
    champion_scores: np.ndarray,
    challenger_scores: np.ndarray,
    labels: np.ndarray,
    champion_thresholds: dict,
    review_rate: float = REVIEW_RATE_TARGET,
) -> Dict[str, object]:
    """
    Apply the pre-registered promotion rule on the TEST set.

    Rule is evaluated AFTER the champion thresholds are fixed and BEFORE
    any challenger hyperparameter tuning.

    Returns decision dict with keys:
      promoted, reason, champion_auc, challenger_auc, auc_delta,
      champion_precision_at_review_rate, challenger_precision_at_review_rate
    """
    champ_auc  = roc_auc_score(labels, champion_scores)
    chall_auc  = roc_auc_score(labels, challenger_scores)
    auc_delta  = chall_auc - champ_auc
    cond1_met  = auc_delta > MIN_AUC_IMPROVEMENT

    def precision_at_review_rate(scores, rv):
        t = np.quantile(scores, 1 - rv)
        reviewed_fraud = labels[scores >= t].sum()
        reviewed_total = (scores >= t).sum()
        return float(reviewed_fraud / reviewed_total) if reviewed_total > 0 else 0.0

    champ_prec = precision_at_review_rate(champion_scores,  review_rate)
    chall_prec = precision_at_review_rate(challenger_scores, review_rate)
    cond2_met  = chall_prec >= champ_prec

    promoted = bool(cond1_met and cond2_met)

    if promoted:
        reason = (
            f"Challenger ROC-AUC {chall_auc:.4f} beats champion {champ_auc:.4f} "
            f"by {auc_delta:.4f} (>{MIN_AUC_IMPROVEMENT}); "
            f"challenger precision at {100*review_rate:.0f}% review rate "
            f"{chall_prec:.3f} ≥ champion {champ_prec:.3f}."
        )
    elif not cond1_met:
        reason = (
            f"AUC delta {auc_delta:.4f} does not exceed threshold {MIN_AUC_IMPROVEMENT}. "
            "Champion retained."
        )
    else:
        reason = (
            f"AUC condition met (delta {auc_delta:.4f}) but challenger precision "
            f"{chall_prec:.3f} < champion precision {champ_prec:.3f} at "
            f"{100*review_rate:.0f}% review rate. Champion retained."
        )

    return {
        "promoted":                           promoted,
        "reason":                             reason,
        "champion_auc":                       round(champ_auc,  4),
        "challenger_auc":                     round(chall_auc,  4),
        "auc_delta":                          round(auc_delta,  4),
        "champion_precision_at_review_rate":  round(champ_prec, 4),
        "challenger_precision_at_review_rate": round(chall_prec, 4),
        "review_rate_used":                   review_rate,
        "condition_1_auc_improvement":        cond1_met,
        "condition_2_precision_at_review":    cond2_met,
    }
