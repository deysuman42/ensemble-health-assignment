"""
Phase 9 - Score current_claims.csv.

Applies the frozen model (Phase 6) and validation-derived thresholds
(Phase 7) to all 500 current claims and writes predictions_current_claims.csv
at the project root, sorted by denial_probability descending, with columns:
claim_id, denial_probability, predicted_denial, risk_tier, top_risk_factors,
explanation (left blank here - Phase 11 fills it in for the top 10 rows only).

top_risk_factors is computed with an occlusion method rather than SHAP (kept
out of requirements.txt to avoid an extra dependency): for each candidate
feature group, replace its value with a "typical" baseline (training median
for numeric fields, the training denial rate for the payer encoding, the
most common category for one-hot groups) directly in the already-transformed
feature matrix, re-score, and measure how much each row's probability drops.
A feature that drops a claim's score a lot when neutralized was doing a lot
of work pushing that score up - that's what gets reported as a top risk
factor.

Perturbation happens on the transformed matrix (post feature-engineering),
not the raw dataframe: engineered columns like auth_gap are recomputed from
the raw fields every time add_engineered_columns runs, so setting them on the
raw dataframe before re-transforming would just get silently overwritten.
Related columns that encode the same underlying fact (e.g. total_billed and
its log1p transform, or auth_gap and its interaction terms) are neutralized
together as one group so a perturbation never leaves the row in an
internally inconsistent state (e.g. auth_gap=0 but auth_gap_and_missing_doc=1).

This only ever runs after the model is already frozen against test-set
metrics (Phase 8), so it can't influence model selection.

Run directly: python score_current_claims.py (expects train_model.py and
threshold.py to have already run)
"""

import json

import joblib
import pandas as pd

import config
from features import FeatureBuilder

# Each label maps to the transformed feature-matrix column(s) that encode the
# same underlying fact - grouped so occlusion always perturbs a coherent set
# together.
FEATURE_GROUPS = {
    "total_billed": ["total_billed", "log1p_total_billed"],
    "expected_payment": ["expected_payment", "log1p_expected_payment"],
    "num_procedures": ["num_procedures"],
    "num_diagnoses": ["num_diagnoses"],
    "days_to_submit": ["days_to_submit"],
    "prior_auth_required": ["prior_auth_required"],
    "has_prior_auth": ["has_prior_auth"],
    "is_in_network": ["is_in_network"],
    "missing_documentation_flag": ["missing_documentation_flag"],
    "eligibility_verified": ["eligibility_verified"],
    "referral_required": ["referral_required"],
    "referral_present": ["referral_present"],
    "auth_gap": ["auth_gap", "auth_gap_and_missing_doc", "auth_gap_and_oon"],
    "referral_gap": ["referral_gap"],
    "payment_ratio": ["payment_ratio"],
    "payer": ["payer_denial_rate"],
}

READABLE_LABELS = {
    "total_billed": "high total billed amount",
    "expected_payment": "expected payment amount",
    "num_procedures": "number of procedures",
    "num_diagnoses": "number of diagnoses",
    "days_to_submit": "days to submit",
    "prior_auth_required": "prior authorization required",
    "has_prior_auth": "prior authorization on file",
    "is_in_network": "in-network status",
    "missing_documentation_flag": "missing documentation",
    "eligibility_verified": "eligibility verification",
    "referral_required": "referral required",
    "referral_present": "referral on file",
    "auth_gap": "prior auth required but not on file",
    "referral_gap": "referral required but not on file",
    "payment_ratio": "low expected-payment-to-billed ratio",
    "payer": "payer's historical denial rate",
    "payer_type": "payer type",
    "visit_type": "visit type",
}


def _onehot_group_cols(builder: FeatureBuilder, raw_col: str) -> list:
    prefix = raw_col + "_"
    return [c for c in builder.feature_names_ if c.startswith(prefix)]


def compute_baselines(builder: FeatureBuilder, X_train: pd.DataFrame) -> tuple:
    """Numeric baselines: training-median (or the fitted global denial rate
    for the payer encoding). Categorical baselines: the most common category
    in training, expressed as a one-hot vector over that group's columns."""
    numeric_baselines = {}
    for cols in FEATURE_GROUPS.values():
        for col in cols:
            if col == "payer_denial_rate":
                numeric_baselines[col] = builder.global_denial_rate_
            else:
                numeric_baselines[col] = float(X_train[col].median())

    onehot_baselines = {}
    for raw_col in builder.categorical_cols:  # payer_type, visit_type
        group_cols = _onehot_group_cols(builder, raw_col)
        mode_col = X_train[group_cols].mean().idxmax()
        onehot_baselines[raw_col] = {
            "cols": group_cols,
            "baseline": {c: (1.0 if c == mode_col else 0.0) for c in group_cols},
        }

    return numeric_baselines, onehot_baselines


def compute_top_risk_factors(
    model,
    builder: FeatureBuilder,
    raw_df: pd.DataFrame,
    numeric_baselines: dict,
    onehot_baselines: dict,
    top_n: int = 3,
) -> tuple:
    base_X = builder.transform(raw_df)
    base_scores = model.predict_proba(base_X)[:, 1]

    contributions = {}  # label -> array of (base_score - perturbed_score) per row

    for label, cols in FEATURE_GROUPS.items():
        perturbed_X = base_X.copy()
        for col in cols:
            perturbed_X[col] = numeric_baselines[col]
        perturbed_scores = model.predict_proba(perturbed_X)[:, 1]
        contributions[label] = base_scores - perturbed_scores

    for raw_col, info in onehot_baselines.items():
        perturbed_X = base_X.copy()
        for col in info["cols"]:
            perturbed_X[col] = info["baseline"][col]
        perturbed_scores = model.predict_proba(perturbed_X)[:, 1]
        contributions[raw_col] = base_scores - perturbed_scores

    all_labels = list(FEATURE_GROUPS.keys()) + list(onehot_baselines.keys())
    results = []
    for i in range(len(raw_df)):
        row_contrib = [(label, contributions[label][i]) for label in all_labels]
        row_contrib.sort(key=lambda x: x[1], reverse=True)
        top = [c for c in row_contrib if c[1] > 0][:top_n]
        if not top:  # fall back to the single largest contributor even if <=0
            top = row_contrib[:1]
        labels = [READABLE_LABELS.get(c[0], c[0]) for c in top]
        results.append(labels)

    return results, base_scores


def assign_tier(score: float, cutoffs: dict) -> str:
    if score >= cutoffs["risk_tier_cutoffs"]["high_at_or_above"]:
        return "High"
    if score >= cutoffs["risk_tier_cutoffs"]["medium_at_or_above"]:
        return "Medium"
    return "Low"


def main():
    history = pd.read_csv(config.HISTORY_CSV)
    train_df = history[history[config.SPLIT_COL] == "train"]
    current_df = pd.read_csv(config.CURRENT_CSV)

    builder = FeatureBuilder.load()
    model = joblib.load(config.MODEL_PATH)

    with open(config.THRESHOLDS_PATH) as f:
        thresholds = json.load(f)

    X_train = builder.transform(train_df)
    numeric_baselines, onehot_baselines = compute_baselines(builder, X_train)
    top_risk_factors, scores = compute_top_risk_factors(
        model, builder, current_df, numeric_baselines, onehot_baselines
    )

    predicted_denial = (scores >= thresholds["predicted_denial_threshold"]).astype(int)
    risk_tier = [assign_tier(s, thresholds) for s in scores]

    out_df = pd.DataFrame(
        {
            "claim_id": current_df[config.ID_COL],
            "denial_probability": scores,
            "predicted_denial": predicted_denial,
            "risk_tier": risk_tier,
            "top_risk_factors": ["; ".join(f) for f in top_risk_factors],
            "explanation": "",  # filled in for the top 10 rows by llm_explanations.py
        }
    ).sort_values("denial_probability", ascending=False)

    out_df.to_csv(config.PREDICTIONS_CSV, index=False)

    print(f"Scored {len(out_df)} current claims.")
    print(f"Predictions written to {config.PREDICTIONS_CSV}")
    print(f"\nTier distribution:\n{out_df['risk_tier'].value_counts()}")
    print(f"\nTop 10 highest-risk claims:")
    print(out_df.head(10)[["claim_id", "denial_probability", "risk_tier", "top_risk_factors"]])


if __name__ == "__main__":
    main()
