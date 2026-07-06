"""
Phase 7 - Threshold & risk tiers, derived from the validation split only.

Two things get decided here, both from validation scores (never test, never
current_claims - freezing them elsewhere would let information leak back into
the numbers Phase 8 is supposed to report honestly):

1. predicted_denial threshold: the probability cutoff matching the review
   team's top-25% capacity. Not 0.5 - 0.5 is meaningless here since the
   operating constraint is a fixed reviewable fraction, not a balanced-error
   assumption.
2. risk_tier bands: High = top 25% (what the team can actually review),
   Medium = next 25% (25-50th percentile, worth a second look if capacity
   frees up), Low = bottom 50%. Same percentile logic as the capacity
   threshold, just carried one step further for the tier column the
   deliverable spec asks for.

Run directly: python threshold.py (expects train_model.py to have already run)
"""

import json

import joblib
import numpy as np
import pandas as pd

import config
from features import FeatureBuilder, build_xy

MEDIUM_FRACTION = 0.50  # everything above the 50th percentile is at least Medium


def compute_thresholds(val_scores: np.ndarray) -> dict:
    high_cutoff = float(np.quantile(val_scores, 1 - config.CAPACITY_FRACTION))
    medium_cutoff = float(np.quantile(val_scores, 1 - MEDIUM_FRACTION))
    return {
        "predicted_denial_threshold": high_cutoff,
        "risk_tier_cutoffs": {
            "high_at_or_above": high_cutoff,
            "medium_at_or_above": medium_cutoff,
            "low_below": medium_cutoff,
        },
        "derived_from": "validation split, matching top-25% review capacity",
    }


def assign_tier(score: float, cutoffs: dict) -> str:
    if score >= cutoffs["risk_tier_cutoffs"]["high_at_or_above"]:
        return "High"
    if score >= cutoffs["risk_tier_cutoffs"]["medium_at_or_above"]:
        return "Medium"
    return "Low"


def main():
    history = pd.read_csv(config.HISTORY_CSV)
    val_df = history[history[config.SPLIT_COL] == "validation"]

    builder = FeatureBuilder.load()
    model = joblib.load(config.MODEL_PATH)

    X_val, _ = build_xy(val_df, builder)
    val_scores = model.predict_proba(X_val)[:, 1]

    thresholds = compute_thresholds(val_scores)

    with open(config.THRESHOLDS_PATH, "w") as f:
        json.dump(thresholds, f, indent=2)

    print(f"Thresholds written to {config.THRESHOLDS_PATH}")
    print(json.dumps(thresholds, indent=2))

    tier_counts = pd.Series(
        [assign_tier(s, thresholds) for s in val_scores]
    ).value_counts()
    print("\nValidation tier distribution (sanity check - High should be ~25%):")
    print(tier_counts)


if __name__ == "__main__":
    main()
