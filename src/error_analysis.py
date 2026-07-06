"""
Phase 10 - Error analysis using denial_reason (test split only).

denial_reason is never a model input - it only exists after a denial has
already happened. It's used here purely for post-hoc analysis, exactly as
the assessment permits: which denial categories does the model actually
catch (rank inside the top 25%) versus structurally miss (rank outside it)?

The expected finding: categories tied to fields the model can see (missing
documentation, prior auth, eligibility) should be caught well; a category
like "payer policy or medical necessity issue" has no corresponding input
field, so the model has no way to see it coming. That gap is the write-up's
honest limitation, backed by numbers instead of asserted.

Run directly: python error_analysis.py (expects the full pipeline through
evaluate.py to have already run)
"""

import json

import joblib
import pandas as pd

import config
import metrics
from features import FeatureBuilder, build_xy


def main():
    history = pd.read_csv(config.HISTORY_CSV)
    test_df = history[history[config.SPLIT_COL] == "test"].reset_index(drop=True)

    builder = FeatureBuilder.load()
    model = joblib.load(config.MODEL_PATH)

    with open(config.THRESHOLDS_PATH) as f:
        thresholds = json.load(f)

    X_test, y_test = build_xy(test_df, builder)
    scores = model.predict_proba(X_test)[:, 1]

    threshold = thresholds["predicted_denial_threshold"]
    captured_in_top_25pct = scores >= threshold

    denied_mask = test_df[config.TARGET_COL] == 1
    denied = test_df[denied_mask].copy()
    denied["captured_in_top_25pct"] = captured_in_top_25pct[denied_mask.values]
    denied["denial_probability"] = scores[denied_mask.values]

    capture_by_reason = (
        denied.groupby("denial_reason")
        .agg(
            n=("captured_in_top_25pct", "size"),
            capture_rate=("captured_in_top_25pct", "mean"),
            mean_predicted_prob=("denial_probability", "mean"),
        )
        .sort_values("capture_rate")
    )

    missed = denied[~denied["captured_in_top_25pct"]]
    missed_reason_share = missed["denial_reason"].value_counts(normalize=True)

    report = {
        "capture_rate_by_denial_reason": capture_by_reason.to_dict("index"),
        "share_of_missed_denials_by_reason": missed_reason_share.to_dict(),
        "n_denied_in_test": int(denied_mask.sum()),
        "n_missed_outside_top_25pct": int((~captured_in_top_25pct[denied_mask.values]).sum()),
    }

    out_path = config.OUTPUT_DIR / "error_analysis.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2, default=str)

    print(f"Error analysis written to {out_path}\n")
    print("Capture rate by denial reason (lowest first = model's blind spots):")
    print(capture_by_reason)
    print("\nOf the denials the model missed, share by reason:")
    print(missed_reason_share)


if __name__ == "__main__":
    main()
