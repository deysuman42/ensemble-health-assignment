"""
Phase 8 - Test set evaluation.

The test split is scored exactly once, here, using the model and thresholds
already frozen in Phases 6-7. Reports ROC-AUC, PR-AUC, recall/precision at the
25% capacity threshold, a confusion matrix, and a calibration table (predicted
probability vs. actual denial rate by decile) as a sanity check that "high
risk" scores really do correspond to higher observed denial rates.

These are the numbers that go in the write-up's "test set metrics and denial
capture at top 25%" section.

Run directly: python evaluate.py (expects train_model.py and threshold.py to
have already run)
"""

import json

import joblib
import pandas as pd

import config
import metrics
from features import FeatureBuilder, build_xy


def main():
    history = pd.read_csv(config.HISTORY_CSV)
    test_df = history[history[config.SPLIT_COL] == "test"]

    builder = FeatureBuilder.load()
    model = joblib.load(config.MODEL_PATH)

    with open(config.THRESHOLDS_PATH) as f:
        thresholds = json.load(f)

    X_test, y_test = build_xy(test_df, builder)
    test_scores = model.predict_proba(X_test)[:, 1]

    report = metrics.full_report(y_test, test_scores, config.CAPACITY_FRACTION)
    report["calibration"] = metrics.calibration_table(y_test, test_scores)
    report["fixed_predicted_denial_threshold_from_validation"] = thresholds[
        "predicted_denial_threshold"
    ]

    out_path = config.OUTPUT_DIR / "test_metrics.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2, default=str)

    k = int(config.CAPACITY_FRACTION * 100)
    print(f"Test metrics written to {out_path}\n")
    print(f"ROC-AUC:              {report['roc_auc']:.3f}")
    print(f"PR-AUC:               {report['pr_auc']:.3f}")
    print(f"Recall@top{k}%:        {report[f'recall_at_top_{k}pct']:.3f}")
    print(f"Precision@top{k}%:     {report[f'precision_at_top_{k}pct']:.3f}")
    print(f"Confusion matrix @ capacity threshold:")
    print(json.dumps(report["confusion_matrix_at_capacity_threshold"], indent=2))
    print("\nCalibration (predicted prob vs. actual denial rate, by decile):")
    for row in report["calibration"]:
        print(
            f"  bin {row['bin']:2d} | n={row['n']:4d} | "
            f"predicted={row['mean_predicted_prob']:.3f} | actual={row['actual_denial_rate']:.3f}"
        )


if __name__ == "__main__":
    main()
