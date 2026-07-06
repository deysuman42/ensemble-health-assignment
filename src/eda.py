"""
Phase 2 - Exploratory data analysis.

Surfaces the signal the write-up needs: denial rate by categorical/binary
fields, numeric distributions split by outcome, and a service_month drift
check. Only ever touches claims_history.csv (current_claims.csv has no
target to analyze against).

Run directly: python eda.py
"""

import json

import pandas as pd

import config


def denial_rate_by(history: pd.DataFrame, col: str) -> pd.DataFrame:
    return (
        history.groupby(col)[config.TARGET_COL]
        .agg(denial_rate="mean", n="count")
        .sort_values("denial_rate", ascending=False)
    )


def denial_rate_by_binary_flags(history: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in config.BINARY_COLS:
        rate_by_value = history.groupby(col)[config.TARGET_COL].mean()
        rows.append(
            {
                "flag": col,
                "denial_rate_when_0": rate_by_value.get(0, float("nan")),
                "denial_rate_when_1": rate_by_value.get(1, float("nan")),
                "n_at_1": int((history[col] == 1).sum()),
            }
        )
    return pd.DataFrame(rows).sort_values(
        by=["denial_rate_when_1"], ascending=False
    )


def auth_and_referral_gap_rates(history: pd.DataFrame) -> dict:
    auth_gap = (history["prior_auth_required"] == 1) & (history["has_prior_auth"] == 0)
    referral_gap = (history["referral_required"] == 1) & (history["referral_present"] == 0)
    return {
        "auth_gap_rate_overall": float(auth_gap.mean()),
        "denial_rate_when_auth_gap": float(history.loc[auth_gap, config.TARGET_COL].mean())
        if auth_gap.any()
        else None,
        "denial_rate_when_no_auth_gap": float(
            history.loc[~auth_gap, config.TARGET_COL].mean()
        ),
        "referral_gap_rate_overall": float(referral_gap.mean()),
        "denial_rate_when_referral_gap": float(
            history.loc[referral_gap, config.TARGET_COL].mean()
        )
        if referral_gap.any()
        else None,
        "denial_rate_when_no_referral_gap": float(
            history.loc[~referral_gap, config.TARGET_COL].mean()
        ),
    }


def numeric_summary_by_outcome(history: pd.DataFrame) -> pd.DataFrame:
    return history.groupby(config.TARGET_COL)[config.NUMERIC_COLS].median().T.rename(
        columns={0: "median_not_denied", 1: "median_denied"}
    )


def payment_ratio_by_outcome(history: pd.DataFrame) -> dict:
    ratio = history["expected_payment"] / history["total_billed"]
    return {
        "median_ratio_not_denied": float(ratio[history[config.TARGET_COL] == 0].median()),
        "median_ratio_denied": float(ratio[history[config.TARGET_COL] == 1].median()),
    }


def service_month_drift(history: pd.DataFrame) -> pd.DataFrame:
    return (
        history.groupby(config.MONTH_COL)[config.TARGET_COL]
        .agg(denial_rate="mean", n="count")
        .sort_index()
    )


def denial_reason_breakdown(history: pd.DataFrame) -> pd.DataFrame:
    denied = history[history[config.TARGET_COL] == 1]
    return (
        denied["denial_reason"]
        .value_counts(normalize=True)
        .rename("share_of_denials")
        .to_frame()
    )


def run_eda(history: pd.DataFrame) -> dict:
    findings = {
        "denial_rate_by_payer_type": denial_rate_by(history, "payer_type").to_dict("index"),
        "denial_rate_by_visit_type": denial_rate_by(history, "visit_type").to_dict("index"),
        "denial_rate_by_payer_id": denial_rate_by(history, "payer_id").to_dict("index"),
        "denial_rate_by_binary_flag": denial_rate_by_binary_flags(history).to_dict("records"),
        "auth_and_referral_gaps": auth_and_referral_gap_rates(history),
        "numeric_medians_by_outcome": numeric_summary_by_outcome(history).to_dict("index"),
        "payment_ratio_by_outcome": payment_ratio_by_outcome(history),
        "service_month_drift": service_month_drift(history).to_dict("index"),
        "denial_reason_breakdown": denial_reason_breakdown(history).to_dict("index"),
    }
    return findings


def main():
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    history = pd.read_csv(config.HISTORY_CSV)

    findings = run_eda(history)

    out_path = config.OUTPUT_DIR / "eda_findings.json"
    with open(out_path, "w") as f:
        json.dump(findings, f, indent=2, default=str)

    print(f"EDA complete. Findings written to {out_path}")
    print("\nDenial rate by payer_type:")
    print(denial_rate_by(history, "payer_type"))
    print("\nAuth/referral gap effect:")
    print(json.dumps(findings["auth_and_referral_gaps"], indent=2))
    print("\nService month drift (denial rate over time):")
    print(service_month_drift(history))


if __name__ == "__main__":
    main()
