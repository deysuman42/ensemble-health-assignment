"""
Phase 6 - Candidate model selection.

Two model families are swept against the validation split and the winner is
frozen: logistic regression (scaled numeric features, small C grid) and
gradient-boosted trees (scikit-learn's HistGradientBoostingClassifier, kept
in place of XGBoost/LightGBM so requirements.txt needs nothing extra).

Gradient boosting was the original assumption - the signal looked
interaction-heavy enough (e.g. "prior auth required AND missing" mattering
more than either flag alone) that trees seemed like the natural fit. In
practice, across two rounds of feature engineering, logistic regression beat
it on every validation metric (ROC-AUC, PR-AUC, and Recall/Precision@25%) -
consistent with a small training set (2,122 rows) where the strongest
signals are already hand-engineered into near-linear flags, leaving little
nonlinear structure for trees to exploit. Selection is automatic and
re-evaluated here rather than hard-coded, so this stays honest if the
feature set changes again.

Selection metric is Recall@top-25% (this project's stated primary metric -
see metrics.py), with PR-AUC as a tiebreaker. The test split stays untouched
until Phase 8's final evaluation either way.

Both candidates use class_weight="balanced" / weighted sampling to handle the
~20% denial rate, which is good for ranking but distorts the raw probability
output (a claim scored 0.6 doesn't actually deny 60% of the time - see the
calibration table evaluate.py produces). After the winning family+params are
selected on uncalibrated scores, CalibratedClassifierCV (Platt/sigmoid
scaling, 5-fold internal CV on the training split) is fit on top of it before
freezing. Calibration is a monotonic transform of the score, so it doesn't
change the ranking - Recall/Precision@25% and PR-AUC are unaffected - it only
corrects denial_probability to reflect real-world rates.

Run directly: python train_model.py
"""

import itertools
import json

import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config
import metrics
from features import FeatureBuilder, build_xy

GBM_PARAM_GRID = {
    "max_depth": [3, 4, 6],
    "learning_rate": [0.05, 0.1],
    "max_iter": [150, 300],
}
LOGREG_C_GRID = [0.01, 0.1, 1.0, 10.0]


def class_weight_sample_weights(y_train):
    """HistGradientBoostingClassifier has no class_weight param; approximate
    'balanced' via sample weights, since denials are the minority class."""
    pos_rate = y_train.mean()
    weight_pos = 0.5 / pos_rate
    weight_neg = 0.5 / (1 - pos_rate)
    return [weight_pos if y == 1 else weight_neg for y in y_train]


def _score(model, X_val, y_val, k_fraction):
    val_scores = model.predict_proba(X_val)[:, 1]
    return {
        "recall_at_k": metrics.recall_at_k(y_val, val_scores, k_fraction),
        "pr_auc": metrics.full_report(y_val, val_scores, k_fraction)["pr_auc"],
    }


def _better(candidate, current):
    """Primary: Recall@25% (this project's stated priority metric).
    Tiebreaker: PR-AUC."""
    if candidate["recall_at_k"] != current["recall_at_k"]:
        return candidate["recall_at_k"] > current["recall_at_k"]
    return candidate["pr_auc"] > current["pr_auc"]


def sweep_gbm(X_train, y_train, X_val, y_val):
    best = None
    keys = list(GBM_PARAM_GRID.keys())
    sample_weight = class_weight_sample_weights(y_train)

    for values in itertools.product(*GBM_PARAM_GRID.values()):
        params = dict(zip(keys, values))
        model = HistGradientBoostingClassifier(random_state=config.RANDOM_SEED, **params)
        model.fit(X_train, y_train, sample_weight=sample_weight)
        scored = _score(model, X_val, y_val, config.CAPACITY_FRACTION)

        if best is None or _better(scored, best):
            best = {**scored, "family": "gradient_boosting", "params": params, "model": model}

    return best


def sweep_logreg(X_train, y_train, X_val, y_val):
    best = None

    for c in LOGREG_C_GRID:
        model = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "logreg",
                    LogisticRegression(
                        C=c,
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=config.RANDOM_SEED,
                    ),
                ),
            ]
        )
        model.fit(X_train, y_train)
        scored = _score(model, X_val, y_val, config.CAPACITY_FRACTION)

        if best is None or _better(scored, best):
            best = {**scored, "family": "logistic_regression", "params": {"C": c}, "model": model}

    return best


def select_best_model(X_train, y_train, X_val, y_val):
    gbm_best = sweep_gbm(X_train, y_train, X_val, y_val)
    logreg_best = sweep_logreg(X_train, y_train, X_val, y_val)

    winner = gbm_best if _better(gbm_best, logreg_best) else logreg_best
    return winner, {"gradient_boosting": gbm_best, "logistic_regression": logreg_best}


def _build_fresh_estimator(family: str, params: dict):
    """A brand-new, unfitted estimator with the winning hyperparameters -
    CalibratedClassifierCV needs to fit its own internal folds, so it can't
    reuse the already-fitted model from selection."""
    if family == "gradient_boosting":
        return HistGradientBoostingClassifier(random_state=config.RANDOM_SEED, **params)
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "logreg",
                LogisticRegression(
                    C=params["C"],
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=config.RANDOM_SEED,
                ),
            ),
        ]
    )


def calibrate_winner(winner: dict, X_train, y_train) -> CalibratedClassifierCV:
    fresh_estimator = _build_fresh_estimator(winner["family"], winner["params"])
    calibrated = CalibratedClassifierCV(estimator=fresh_estimator, method="sigmoid", cv=5)

    if winner["family"] == "gradient_boosting":
        calibrated.fit(X_train, y_train, sample_weight=class_weight_sample_weights(y_train))
    else:
        calibrated.fit(X_train, y_train)

    return calibrated


def main():
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    history = pd.read_csv(config.HISTORY_CSV)

    train_df = history[history[config.SPLIT_COL] == "train"]
    val_df = history[history[config.SPLIT_COL] == "validation"]

    builder = FeatureBuilder().fit(train_df)
    X_train, y_train = build_xy(train_df, builder)
    X_val, y_val = build_xy(val_df, builder)

    winner, candidates = select_best_model(X_train, y_train, X_val, y_val)
    calibrated_model = calibrate_winner(winner, X_train, y_train)

    builder.save()
    import joblib

    joblib.dump(calibrated_model, config.MODEL_PATH)

    val_scores = calibrated_model.predict_proba(X_val)[:, 1]
    val_report = metrics.full_report(y_val, val_scores, config.CAPACITY_FRACTION)

    summary = {
        "winning_family": winner["family"],
        "winning_params": winner["params"],
        "calibration": "CalibratedClassifierCV (sigmoid, cv=5) fit on the training split",
        "val_report": val_report,
        "feature_names": builder.feature_names_,
        "candidate_comparison": {
            name: {"family": c["family"], "params": c["params"], "recall_at_k": c["recall_at_k"], "pr_auc": c["pr_auc"]}
            for name, c in candidates.items()
        },
    }
    out_path = config.OUTPUT_DIR / "train_summary.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)

    k = int(config.CAPACITY_FRACTION * 100)
    print("Candidate comparison (validation, pre-calibration):")
    for name, c in candidates.items():
        print(f"  {name:22s} | Recall@{k}% {c['recall_at_k']:.3f} | PR-AUC {c['pr_auc']:.3f} | {c['params']}")
    print(f"\nWinner: {winner['family']} ({winner['params']}) - now wrapped in sigmoid calibration")
    print(f"Validation ROC-AUC (post-calibration): {val_report['roc_auc']:.3f}")
    print(f"Validation PR-AUC (post-calibration): {val_report['pr_auc']:.3f}")
    print(f"Validation Recall@{k}% (post-calibration): {val_report[f'recall_at_top_{k}pct']:.3f}")
    print(f"Validation Precision@{k}% (post-calibration): {val_report[f'precision_at_top_{k}pct']:.3f}")
    print(f"Calibrated model saved to {config.MODEL_PATH}")
    print(f"Feature builder saved to {config.FEATURE_BUILDER_PATH}")


if __name__ == "__main__":
    main()
