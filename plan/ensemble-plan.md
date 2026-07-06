# Plan — Ensemble Health Denial Prediction Take-Home

Goal: build a denial classifier under a real operating constraint (review team can
only inspect the top 25% of claims by risk score), score `current_claims.csv`, and
generate grounded LLM explanations for the top 10 highest-risk claims. This file is
the plan only — no code has been written yet.

## Phase 0 — Repo & Project Scaffolding
**What:** Set up folder structure (`data/`, `src/` or `notebooks/`, `outputs/`),
pin dependencies (`requirements.txt`), stub the README.
**Why:** The submission is a GitHub link. A structured repo signals the work is
reproducible, not a one-off notebook that only ran once on my machine.

## Phase 1 — Data Audit & Leakage Check
**What:** Load both CSVs, confirm `current_claims.csv` genuinely lacks `split`,
`is_denied`, `denial_reason`; check the `split` column's row counts and denial-rate
balance across train/validation/test; check dtypes, nulls, and `payer_id`
cardinality (P001–P010).
**Why:** The brief calls out leakage explicitly as the trap most likely to make a
model "look great in training, fail on real data." Confirming the schema and split
integrity before anything else is the cheapest possible insurance against that.

## Phase 2 — Exploratory Data Analysis
**What:** Denial rate overall and by `payer_type`, `visit_type`, and each binary
flag (`missing_documentation_flag`, prior-auth gap, referral gap,
`eligibility_verified`, `is_in_network`); distribution of `total_billed`,
`expected_payment`, `days_to_submit`; check `service_month` for drift/seasonality.
**Why:** This is where the 2–3 "findings for a non-technical manager" the write-up
asks for actually come from, and it tells me up front which engineered features
are likely to carry signal before I commit to a modeling approach.

## Phase 3 — Feature Engineering
**What:** Build explicit mismatch features — `auth_gap` (required but not on
file), `referral_gap` (required but not on file) — plus `payment_ratio =
expected_payment / total_billed`; one-hot encode `payer_type`, `visit_type`,
`payer_id` (low cardinality, no leakage risk); decide how (or whether) to use
`service_month`; drop `claim_id`, `is_denied`, `denial_reason` from the feature
matrix.
**Why:** The raw required/present pairs are individually weak signals — the real
predictive power is likely in the *gap between* them. Encoding that interaction
explicitly gives a plain logistic regression a fair shot and gives a tree model
cleaner splits.

## Phase 4 — Metric Framing (before touching a model)
**What:** Define the primary metric as **Recall@Top-25%** ("denial capture rate")
and **Precision@Top-25%**, with PR-AUC (average precision) as the
threshold-independent secondary metric. Treat ROC-AUC as supporting-only. Write
down the cost asymmetry explicitly: a denial that ships unreviewed (false
negative) costs more than a clean claim the team reviews and clears (false
positive), because review capacity — not analyst time — is the binding
constraint.
**Why:** The brief states the 25% capacity constraint "should drive metric
choices." Deciding this before modeling prevents optimizing for a misleading
number like raw accuracy under class imbalance, and ties threshold selection to
business capacity instead of a default 0.5 cutoff.

## Phase 5 — Baselines
**What:** (a) Majority-class baseline (always predict "not denied") as a floor;
(b) a rule-based heuristic — a point count over the obvious mismatch flags
(missing documentation, auth gap, referral gap, out-of-network, eligibility not
verified); (c) logistic regression on the engineered features as the first real,
interpretable model.
**Why:** These set an honest bar. If a hand-written rule already catches most
denials in the top 25%, that's a finding worth reporting, and it means the final
model has to beat something real rather than just "better than random."

## Phase 6 — Candidate Model
**What:** Gradient-boosted trees (XGBoost/LightGBM, or
`HistGradientBoostingClassifier` if I want zero extra dependencies), tuned on the
**validation** split only (small sweep over depth, learning rate, n_estimators,
class weighting for imbalance).
**Why:** Tree ensembles capture the nonlinear interactions between
required/present flags and continuous fields (billed amount, days to submit)
without manual feature crossing, and expose native feature importance / SHAP —
which Phase 7's `top_risk_factors` column needs.

## Phase 7 — Threshold & Risk Tiers
**What:** Use the validation set to pick the probability cutoff that matches the
top 25% capacity constraint for `predicted_denial`; define `risk_tier` bands
(High/Medium/Low) from the validation score distribution; document exact cutoffs
in the README.
**Why:** The deliverable spec requires both a binary flag and a documented tier
scheme. Deriving both from validation — never from test — keeps the final test
metrics honest.

## Phase 8 — Test Set Evaluation
**What:** Score the held-out test split once. Report ROC-AUC, PR-AUC,
Recall@25%, Precision@25%, a confusion matrix at the capacity threshold, and a
calibration check (predicted probability vs. actual denial rate by bucket).
**Why:** Produces the exact numbers the write-up requires ("test set metrics and
denial capture at top 25%") and confirms the validation-tuned threshold actually
generalizes.

## Phase 9 — Score Current Claims
**What:** Apply the frozen final model to all 500 rows of `current_claims.csv`;
compute `denial_probability`, `predicted_denial`, `risk_tier`, and
`top_risk_factors` (per-row SHAP or importance-based top 2–3 drivers); sort
descending by `denial_probability`; write `predictions_current_claims.csv`.
**Why:** This is the literal Part 1 deliverable. Doing it only after the model is
frozen against test-set-validated logic avoids quietly re-tuning against the
scoring file.

## Phase 10 — Error Analysis Using `denial_reason`
**What:** On the test split only, cross-tabulate `denial_reason` against the
model's top risk factors and its false negatives/positives — which denial
categories does the model catch well (auth, documentation, eligibility) vs.
structurally miss (e.g. "payer policy or medical necessity issue," which has no
corresponding input field)?
**Why:** The brief explicitly permits this ("analyze errors after the fact") and
it's the natural, honest source for the write-up's required limitation — a model
built only from structural fields will never see denials driven by clinical
judgment it has no signal for.

## Phase 11 — LLM Explanations for the Top 10
**What:** Prompt template fed only a claim's real field values,
`denial_probability`, `risk_tier`, and `top_risk_factors`. Instructions: ground
strictly in the provided fields, plain language, exactly one concrete
recommended action, an explicit "this is a risk estimate, not a certainty"
caveat, 2–3 sentences, low temperature, structured (JSON) output so it drops
straight into the CSV's `explanation` column. Run it on the 10 highest-risk
current claims, then run the identical prompt on one low-risk claim as a sanity
check that it doesn't invent risk language when there isn't any.
**Why:** This is Part 2's actual grading surface — the brief says explicitly it's
evaluating prompt design, not just API plumbing. The low-risk sanity check is
requested by name because it's the fastest way to catch a prompt that overclaims.

## Phase 12 — Write-Up & README
**What:** Draft the 2–3 page PDF (problem framing and error-cost tradeoff, 2–3
data findings, model/baselines/threshold, test metrics, LLM prompt + one example
+ one honest limitation, next steps) and a README (repo structure, how to
reproduce, risk-tier thresholds, how to rerun scoring).
**Why:** Both are explicit deliverables, and the brief states directly that
"focused, well-explained work is more valuable than complex work" — so the
write-up gets treated as a first-class deliverable, not a summary bolted on at
the end.

## Open Questions / Assumptions
- Assuming I have LLM API access for Phase 11; if not, falling back to
  hand-drafted prompt + 2–3 manually written example outputs per the brief's
  explicit fallback allowance.
- Will confirm the actual class balance and split proportions in Phase 1 before
  finalizing the imbalance-handling strategy (class weights vs. resampling).
- `payer_id` will be tried both included and excluded from the feature set —
  10 categories is low-risk for overfitting, but worth checking it isn't acting
  as a proxy for something the model shouldn't lean on.
