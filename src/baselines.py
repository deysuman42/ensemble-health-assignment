"""
Phase 5 - Baselines the candidate model has to beat.

1. Majority-class: always predict "not denied" - the floor. Useless as a
   ranking (constant score), included only so recall/precision@25% has a
   trivial reference point.
2. Rule-based heuristic: a plain point count over the mismatch flags an
   analyst would already informally use (missing docs, auth gap, referral
   gap, out-of-network, eligibility not verified). No fitting at all.
3. Logistic regression: the first real, interpretable model, trained on the
   same engineered features the candidate model will use.

These are evaluated on the validation split, using the same capacity-based
metrics as the final model, so the write-up's baseline comparison is measuring
the same thing throughout.

Run directly: python baselines.py
"""

import json

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import config
import metrics
from features import FeatureBuilder, build_xy


def majority_class_score(df: pd.DataFrame) -> pd.Series:
    """Constant score for every row - included as the evaluation floor."""
    return pd.Series(0.0, index=df.index)


def rule_based_score(df: pd.DataFrame) -> pd.Series:
    """Simple point count: one point per red flag present on the claim."""
    auth_gap = (df["prior_auth_required"] == 1) & (df["has_prior_auth"] == 0)
    referral_gap = (df["referral_required"] == 1) & (df["referral_present"] == 0)
    points = (
        df["missing_documentation_flag"].astype(int)
        + auth_gap.astype(int)
        + referral_gap.astype(int)
        + (1 - df["is_in_network"]).astype(int)
        + (1 - df["eligibility_verified"]).astype(int)
    )
    return points / 5.0  # normalize to [0, 1] so it's comparable to a probability


def train_logistic_regression(X_train, y_train) -> tuple[StandardScaler, LogisticRegression]:
    """Numeric columns (billed amount, etc.) and 0/1 flags are on very
    different scales, which stalls lbfgs before it converges - scaling first
    fixes that instead of just cranking max_iter."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=config.RANDOM_SEED,
    )
    model.fit(X_train_scaled, y_train)
    return scaler, model


def evaluate_baselines(history: pd.DataFrame) -> dict:
    train_df = history[history[config.SPLIT_COL] == "train"]
    val_df = history[history[config.SPLIT_COL] == "validation"]

    builder = FeatureBuilder().fit(train_df)
    X_train, y_train = build_xy(train_df, builder)
    X_val, y_val = build_xy(val_df, builder)

    results = {}

    results["majority_class"] = metrics.full_report(
        y_val, majority_class_score(val_df).values, config.CAPACITY_FRACTION
    )

    results["rule_based"] = metrics.full_report(
        y_val, rule_based_score(val_df).values, config.CAPACITY_FRACTION
    )

    scaler, logreg = train_logistic_regression(X_train, y_train)
    logreg_scores = logreg.predict_proba(scaler.transform(X_val))[:, 1]
    results["logistic_regression"] = metrics.full_report(
        y_val, logreg_scores, config.CAPACITY_FRACTION
    )

    return results


def main():
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    history = pd.read_csv(config.HISTORY_CSV)

    results = evaluate_baselines(history)

    out_path = config.OUTPUT_DIR / "baseline_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)

    print(f"Baseline results written to {out_path}\n")
    k = int(config.CAPACITY_FRACTION * 100)
    for name, r in results.items():
        print(
            f"{name:22s} | ROC-AUC {r['roc_auc']:.3f} | PR-AUC {r['pr_auc']:.3f} | "
            f"Recall@{k}% {r[f'recall_at_top_{k}pct']:.3f} | "
            f"Precision@{k}% {r[f'precision_at_top_{k}pct']:.3f}"
        )


if __name__ == "__main__":
    main()
