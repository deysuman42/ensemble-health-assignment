"""
Phase 3 - Feature engineering.

Builds the model-ready feature matrix from the raw claim fields. This module
is imported by every stage that needs features (baselines, training,
evaluation, scoring current claims) so the exact same transformation is
applied everywhere - the most common way a model degrades silently is train
and scoring code drifting apart.

Design choices:
- auth_gap / referral_gap: encode the *mismatch* between required and present
  directly, since EDA (Phase 2) showed that's where the signal is (auth_gap:
  46.5% denial rate vs. 18.9% without it - far stronger than either raw flag
  alone).
- auth_gap_and_missing_doc / auth_gap_and_oon: explicit interaction terms.
  A tree can already discover "two red flags at once is worse" on its own;
  logistic regression can't unless it's handed the product term directly, so
  these exist mainly to give the linear baseline a fair comparison.
- log1p_total_billed / log1p_expected_payment: both are right-skewed dollar
  amounts; logistic regression fits skewed continuous features better on a
  log scale. Kept alongside the raw amounts (harmless for the tree model,
  and L2-regularized logistic regression handles the added collinearity
  fine).
- payment_ratio: expected_payment / total_billed, a proxy for how aggressively
  a payer's contract discounts a claim.
- service_month: current_claims.csv covers months after claims_history.csv's
  range, so a one-hot on the raw "YYYY-MM" string would hit unseen categories
  at scoring time. Instead we extract calendar month as a cyclical (sin/cos)
  feature, which generalizes across years.
- payer_id: EDA showed an 11%-37% denial-rate spread across payers, each with
  only ~210-330 rows - one-hot encoding forces every model to learn a
  separate coefficient/split per payer from that little data. Instead we use
  a smoothed target encoding (mean denial rate per payer, shrunk toward the
  training-set overall rate for low-volume payers), fit on the training split
  only. payer_type / visit_type have few, well-populated categories, so
  one-hot stays fine for those.
"""

import math

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

import config


def add_engineered_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["auth_gap"] = (
        (df["prior_auth_required"] == 1) & (df["has_prior_auth"] == 0)
    ).astype(int)
    df["referral_gap"] = (
        (df["referral_required"] == 1) & (df["referral_present"] == 0)
    ).astype(int)
    df["payment_ratio"] = df["expected_payment"] / df["total_billed"].replace(0, np.nan)
    df["payment_ratio"] = df["payment_ratio"].fillna(df["payment_ratio"].median())

    df["log1p_total_billed"] = np.log1p(df["total_billed"])
    df["log1p_expected_payment"] = np.log1p(df["expected_payment"])

    df["auth_gap_and_missing_doc"] = df["auth_gap"] * df["missing_documentation_flag"]
    df["auth_gap_and_oon"] = df["auth_gap"] * (1 - df["is_in_network"])

    month_num = df[config.MONTH_COL].str.slice(5, 7).astype(int)
    df["month_sin"] = month_num.apply(lambda m: math.sin(2 * math.pi * m / 12))
    df["month_cos"] = month_num.apply(lambda m: math.cos(2 * math.pi * m / 12))

    return df


ENGINEERED_NUMERIC_COLS = [
    "auth_gap",
    "referral_gap",
    "payment_ratio",
    "log1p_total_billed",
    "log1p_expected_payment",
    "auth_gap_and_missing_doc",
    "auth_gap_and_oon",
    "month_sin",
    "month_cos",
]


class FeatureBuilder:
    """Fit on training data, transform any split/current claims consistently."""

    def __init__(self):
        self.encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.numeric_cols = (
            config.NUMERIC_COLS
            + config.BINARY_COLS
            + ENGINEERED_NUMERIC_COLS
            + ["payer_denial_rate"]
        )
        self.categorical_cols = config.ONEHOT_CATEGORICAL_COLS
        self.feature_names_ = None
        self.payer_rate_map_ = None
        self.global_denial_rate_ = None

    def _fit_payer_encoding(self, df: pd.DataFrame):
        if config.TARGET_COL not in df.columns:
            raise ValueError(
                "FeatureBuilder.fit requires the target column present "
                "(fit only on a labeled split, e.g. the training split)."
            )
        self.global_denial_rate_ = float(df[config.TARGET_COL].mean())
        stats = df.groupby("payer_id")[config.TARGET_COL].agg(["mean", "count"])
        k = config.PAYER_ENCODING_SMOOTHING_K
        smoothed = (stats["count"] * stats["mean"] + k * self.global_denial_rate_) / (
            stats["count"] + k
        )
        self.payer_rate_map_ = smoothed.to_dict()

    def _payer_denial_rate(self, df: pd.DataFrame) -> pd.Series:
        return (
            df["payer_id"]
            .map(self.payer_rate_map_)
            .fillna(self.global_denial_rate_)
            .rename("payer_denial_rate")
        )

    def fit(self, df: pd.DataFrame) -> "FeatureBuilder":
        df = add_engineered_columns(df)
        self._fit_payer_encoding(df)
        self.encoder.fit(df[self.categorical_cols])
        cat_names = self.encoder.get_feature_names_out(self.categorical_cols).tolist()
        self.feature_names_ = self.numeric_cols + cat_names
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.feature_names_ is None:
            raise RuntimeError("FeatureBuilder must be fit before transform.")
        df = add_engineered_columns(df)
        payer_rate = self._payer_denial_rate(df).reset_index(drop=True)
        numeric_part = pd.concat(
            [df[config.NUMERIC_COLS + config.BINARY_COLS + ENGINEERED_NUMERIC_COLS].reset_index(drop=True), payer_rate],
            axis=1,
        )
        cat_encoded = self.encoder.transform(df[self.categorical_cols])
        cat_names = self.encoder.get_feature_names_out(self.categorical_cols).tolist()
        cat_part = pd.DataFrame(cat_encoded, columns=cat_names)
        features = pd.concat([numeric_part, cat_part], axis=1)
        return features[self.feature_names_]

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

    def save(self, path=config.FEATURE_BUILDER_PATH):
        joblib.dump(self, path)

    @staticmethod
    def load(path=config.FEATURE_BUILDER_PATH) -> "FeatureBuilder":
        return joblib.load(path)


def build_xy(df: pd.DataFrame, builder: FeatureBuilder):
    """Convenience: returns (X, y) for a labeled split. y is None if no target col."""
    X = builder.transform(df)
    y = df[config.TARGET_COL].values if config.TARGET_COL in df.columns else None
    return X, y
