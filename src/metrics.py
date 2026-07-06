"""
Phase 4 - Metrics framed around the review team's actual constraint.

The review team can only inspect the top 25% of claims by score. That makes
"how many true denials fall inside the top 25%?" (capture rate / recall@k)
the metric that matters, not overall accuracy or a 0.5-threshold F1. ROC-AUC
is reported for completeness but treated as secondary: it's insensitive to
where in the ranking the errors happen, and this problem only cares about the
top of the ranking.

Cost asymmetry: a denial that lands outside the reviewable top 25% (false
negative at the capacity threshold) ships unreviewed and becomes real rework.
A clean claim that lands inside the top 25% (false positive) just costs one
reviewer a look. Given fixed review capacity, false negatives are the
expensive error - so recall within the capacity budget is prioritized over
precision, though both are reported.
"""

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score


def recall_at_k(y_true, y_score, k_fraction: float) -> float:
    """Of all true positives, what fraction fall in the top k_fraction of scores?"""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    n_top = max(1, int(np.ceil(len(y_score) * k_fraction)))
    top_idx = np.argsort(-y_score)[:n_top]
    total_positives = y_true.sum()
    if total_positives == 0:
        return float("nan")
    captured = y_true[top_idx].sum()
    return float(captured / total_positives)


def precision_at_k(y_true, y_score, k_fraction: float) -> float:
    """Of the claims in the top k_fraction of scores, what fraction are truly denied?"""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    n_top = max(1, int(np.ceil(len(y_score) * k_fraction)))
    top_idx = np.argsort(-y_score)[:n_top]
    return float(y_true[top_idx].mean())


def capture_rate_table(y_true, y_score, fractions=(0.10, 0.25, 0.50)) -> dict:
    return {
        f"top_{int(f * 100)}pct": {
            "recall": recall_at_k(y_true, y_score, f),
            "precision": precision_at_k(y_true, y_score, f),
        }
        for f in fractions
    }


def threshold_for_capacity(y_score, k_fraction: float) -> float:
    """Probability cutoff that puts exactly the top k_fraction of scored claims
    above it. Claims scoring at/above this threshold are what the review team
    would actually see under their capacity limit."""
    y_score = np.asarray(y_score)
    return float(np.quantile(y_score, 1 - k_fraction))


def full_report(y_true, y_score, capacity_fraction: float) -> dict:
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    threshold = threshold_for_capacity(y_score, capacity_fraction)
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    return {
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "capacity_fraction": capacity_fraction,
        "capacity_threshold": threshold,
        f"recall_at_top_{int(capacity_fraction * 100)}pct": recall_at_k(
            y_true, y_score, capacity_fraction
        ),
        f"precision_at_top_{int(capacity_fraction * 100)}pct": precision_at_k(
            y_true, y_score, capacity_fraction
        ),
        "confusion_matrix_at_capacity_threshold": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
        "capture_table": capture_rate_table(y_true, y_score),
    }


def calibration_table(y_true, y_score, n_bins: int = 10) -> list:
    """Predicted probability vs. actual denial rate by score decile - a quick
    sanity check that 'high risk' scores really do correspond to higher
    observed denial rates."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    bins = np.quantile(y_score, np.linspace(0, 1, n_bins + 1))
    bins[-1] += 1e-9  # include max in the last bin
    bin_idx = np.digitize(y_score, bins[1:-1], right=True)

    rows = []
    for b in range(n_bins):
        mask = bin_idx == b
        if mask.sum() == 0:
            continue
        rows.append(
            {
                "bin": b,
                "n": int(mask.sum()),
                "mean_predicted_prob": float(y_score[mask].mean()),
                "actual_denial_rate": float(y_true[mask].mean()),
            }
        )
    return rows
