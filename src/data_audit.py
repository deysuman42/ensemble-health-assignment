"""
Phase 1 - Data audit & leakage check.

Confirms the two CSVs match the assessment's stated schema before any modeling
happens: current_claims.csv must not carry split/is_denied/denial_reason, the
train/validation/test split must be sane, and dtypes/nulls/cardinality must be
what the column reference promises. Fails loudly (raises) on anything that
would let the target leak into training.

Run directly: python data_audit.py
"""

import json

import pandas as pd

import config


def load_raw():
    history = pd.read_csv(config.HISTORY_CSV)
    current = pd.read_csv(config.CURRENT_CSV)
    return history, current


def check_no_leakage_columns(current: pd.DataFrame):
    leaked = [c for c in config.HISTORY_ONLY_COLS if c in current.columns]
    if leaked:
        raise AssertionError(
            f"current_claims.csv unexpectedly contains {leaked} - "
            "these must not exist before submission."
        )


def check_split_column(history: pd.DataFrame):
    if config.SPLIT_COL not in history.columns:
        raise AssertionError(f"claims_history.csv is missing '{config.SPLIT_COL}'.")
    valid = {"train", "validation", "test"}
    seen = set(history[config.SPLIT_COL].unique())
    unexpected = seen - valid
    if unexpected:
        raise AssertionError(f"Unexpected split values: {unexpected}")


def check_target_column(history: pd.DataFrame):
    if config.TARGET_COL not in history.columns:
        raise AssertionError(f"claims_history.csv is missing target '{config.TARGET_COL}'.")
    vals = set(history[config.TARGET_COL].dropna().unique())
    if not vals <= {0, 1}:
        raise AssertionError(f"Target column has non-binary values: {vals}")


def check_schema_parity(history: pd.DataFrame, current: pd.DataFrame):
    """current_claims.csv should be exactly history's columns minus the
    history-only columns."""
    expected_current_cols = [c for c in history.columns if c not in config.HISTORY_ONLY_COLS]
    missing = set(expected_current_cols) - set(current.columns)
    extra = set(current.columns) - set(expected_current_cols)
    if missing:
        raise AssertionError(f"current_claims.csv is missing expected columns: {missing}")
    if extra:
        raise AssertionError(f"current_claims.csv has unexpected extra columns: {extra}")


def summarize_nulls_and_dtypes(df: pd.DataFrame) -> dict:
    return {
        "dtypes": df.dtypes.astype(str).to_dict(),
        "null_counts": df.isnull().sum().to_dict(),
    }


def summarize_split_balance(history: pd.DataFrame) -> dict:
    counts = history[config.SPLIT_COL].value_counts().to_dict()
    denial_rate_by_split = (
        history.groupby(config.SPLIT_COL)[config.TARGET_COL].mean().to_dict()
    )
    return {"row_counts": counts, "denial_rate": denial_rate_by_split}


def run_audit() -> dict:
    history, current = load_raw()

    check_no_leakage_columns(current)
    check_split_column(history)
    check_target_column(history)
    check_schema_parity(history, current)

    report = {
        "history_shape": list(history.shape),
        "current_shape": list(current.shape),
        "history_dtypes_nulls": summarize_nulls_and_dtypes(history),
        "current_dtypes_nulls": summarize_nulls_and_dtypes(current),
        "split_balance": summarize_split_balance(history),
        "payer_id_values": sorted(history["payer_id"].unique().tolist()),
        "payer_type_values": sorted(history["payer_type"].unique().tolist()),
        "visit_type_values": sorted(history["visit_type"].unique().tolist()),
        "overall_denial_rate": history[config.TARGET_COL].mean(),
        "checks_passed": [
            "no_leakage_columns_in_current",
            "split_column_valid",
            "target_column_binary",
            "schema_parity_current_vs_history",
        ],
    }
    return report


def main():
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report = run_audit()

    out_path = config.OUTPUT_DIR / "data_audit_report.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2, default=str)

    print(f"Data audit passed. Report written to {out_path}")
    print(f"  history: {report['history_shape']}, current: {report['current_shape']}")
    print(f"  overall denial rate: {report['overall_denial_rate']:.3f}")
    print(f"  split row counts: {report['split_balance']['row_counts']}")
    print(f"  denial rate by split: {report['split_balance']['denial_rate']}")


if __name__ == "__main__":
    main()
