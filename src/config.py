"""Shared paths, constants, and column definitions for the denial-prediction pipeline."""

from pathlib import Path

# --- Paths -------------------------------------------------------------
CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent

DATA_DIR = PROJECT_DIR / "data"
HISTORY_CSV = DATA_DIR / "claims_history.csv"
CURRENT_CSV = DATA_DIR / "current_claims.csv"

OUTPUT_DIR = PROJECT_DIR / "outputs"
MODEL_PATH = OUTPUT_DIR / "model.joblib"
THRESHOLDS_PATH = OUTPUT_DIR / "thresholds.json"
FEATURE_BUILDER_PATH = OUTPUT_DIR / "feature_builder.joblib"

# Final deliverable goes at the project root, next to the source CSVs.
PREDICTIONS_CSV = PROJECT_DIR / "predictions_current_claims.csv"

# --- Reproducibility -----------------------------------------------------
RANDOM_SEED = 42

# --- Review capacity constraint -------------------------------------------
# Only the top 25% of claims by risk score can be manually reviewed.
# This drives threshold selection and the primary evaluation metric.
CAPACITY_FRACTION = 0.25

# --- Columns ---------------------------------------------------------------
ID_COL = "claim_id"
TARGET_COL = "is_denied"
LEAKAGE_COLS = [TARGET_COL, "denial_reason"]  # never used as model inputs
SPLIT_COL = "split"

CATEGORICAL_COLS = ["payer_id", "payer_type", "visit_type"]

# payer_id has 12 sparse categories (~210-330 rows each) with a large denial-rate
# spread (11%-37% in EDA) - a smoothed target encoding generalizes better than
# one-hot here. payer_type/visit_type have few, well-populated categories, so
# one-hot stays fine for those.
ONEHOT_CATEGORICAL_COLS = ["payer_type", "visit_type"]
TARGET_ENCODED_COLS = ["payer_id"]
PAYER_ENCODING_SMOOTHING_K = 20

NUMERIC_COLS = [
    "total_billed",
    "expected_payment",
    "num_procedures",
    "num_diagnoses",
    "days_to_submit",
]

BINARY_COLS = [
    "prior_auth_required",
    "has_prior_auth",
    "is_in_network",
    "missing_documentation_flag",
    "eligibility_verified",
    "referral_required",
    "referral_present",
]

# service_month is handled separately (Phase 2 decides whether/how to use it)
MONTH_COL = "service_month"

# Columns present in claims_history.csv but not in current_claims.csv
HISTORY_ONLY_COLS = [SPLIT_COL, TARGET_COL, "denial_reason"]

RAW_FEATURE_COLS = CATEGORICAL_COLS + NUMERIC_COLS + BINARY_COLS + [MONTH_COL]
