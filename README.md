# Denial Prediction Pipeline

Ensemble Health Partners, AI/ML Take-Home Assessment. Predicts whether a submitted
insurance claim will be denied, ranks `current_claims.csv` by risk under a fixed
25% review-capacity constraint, and generates plain-English explanations for the
10 highest-risk claims.

- **Full write-up (2-3 pages):** [`report/Ensemble Health - Denial Prediction Write-Up.pdf`](report/Ensemble%20Health%20-%20Denial%20Prediction%20Write-Up.pdf)
- **Interactive report** (every phase's reasoning + real output): [`report/ensemble-health-report.html`](report/ensemble-health-report.html)
- **Planning notes:** [`plan/ensemble-plan.md`](plan/ensemble-plan.md)
- **Deliverable:** [`predictions_current_claims.csv`](predictions_current_claims.csv)

## Results at a glance

| | ROC-AUC | PR-AUC | Recall@25% | Precision@25% |
|---|---|---|---|---|
| Majority class (floor) | 0.500 | 0.191 | 24.3% | 18.5% |
| Rule-based heuristic | 0.626 | 0.301 | 43.7% | 33.3% |
| Gradient boosting | 0.696 | 0.399 | 48.5% | 34.8% |
| **Logistic regression (final, test set)** | **0.694** | **0.513** | **47.1%** | **48.9%** |

Final model: calibrated logistic regression. It beat gradient boosting on every
validation metric, in every feature-engineering iteration tried, consistent with a
small training set (2,122 rows) where the strongest signal is already close to
linear once the engineered mismatch features are in place. See the report for the
full reasoning, baselines, and calibration details.

## Repo structure

```
.
├── data/                    claims_history.csv, current_claims.csv (not committed, see below)
├── src/                     pipeline source, one file per phase (see below)
├── outputs/                 generated JSON/model artifacts from running the pipeline
├── predictions_current_claims.csv   the scored deliverable, sorted by risk
├── report/                  PDF write-up + interactive HTML report
├── plan/                    phase-by-phase planning doc, written before implementation
└── requirements.txt
```

`data/` is gitignored and not part of this repo. To run the pipeline, place
`claims_history.csv` and `current_claims.csv` in a `data/` folder at the repo root.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Optional: live LLM explanations

By default, the LLM explanation phase has no API key configured and falls back to
writing out the constructed prompts plus hand-drafted example outputs (see
`FALLBACK_EXAMPLES` in `src/llm_explanations.py`), per the assessment's own stated
fallback for candidates without API access. To use a live model instead:

```bash
pip install anthropic        # or: pip install openai
export ANTHROPIC_API_KEY=sk-...   # or: export OPENAI_API_KEY=sk-...
```

`anthropic` / `openai` are intentionally **not** in `requirements.txt`, the rest of
the pipeline has no dependency on either.

## Running the pipeline

From the repo root, with the virtual environment activated:

```bash
cd src
python main.py
```

Run a single phase (each file is also independently runnable):

```bash
cd src
python data_audit.py
python eda.py
python baselines.py
python train_model.py
python threshold.py
python evaluate.py
python score_current_claims.py
python error_analysis.py
python llm_explanations.py
```

Resume from a given phase, or run just one, via `main.py`:

```bash
python main.py --from threshold
python main.py --only eda
```

## File map (phase &rarr; file)

| Phase | File | Produces |
|---|---|---|
| 1. Data audit & leakage check | `data_audit.py` | `outputs/data_audit_report.json` |
| 2. Exploratory data analysis | `eda.py` | `outputs/eda_findings.json` |
| 3. Feature engineering | `features.py` | shared module, no standalone output |
| 4. Metrics | `metrics.py` | shared module, no standalone output |
| 5. Baselines | `baselines.py` | `outputs/baseline_results.json` |
| 6. Model selection & calibration | `train_model.py` | `outputs/model.joblib`, `outputs/feature_builder.joblib`, `outputs/train_summary.json` |
| 7. Threshold & risk tiers | `threshold.py` | `outputs/thresholds.json` |
| 8. Test set evaluation | `evaluate.py` | `outputs/test_metrics.json` |
| 9. Score current claims | `score_current_claims.py` | `predictions_current_claims.csv` |
| 10. Error analysis | `error_analysis.py` | `outputs/error_analysis.json` |
| 11. LLM explanations | `llm_explanations.py` | `outputs/llm_prompts_top10_plus_lowrisk.json`, fills the `explanation` column in `predictions_current_claims.csv` |
| &mdash; | `main.py` | orchestrates all of the above in order |
| &mdash; | `config.py` | shared paths, constants, column lists |

## Risk tier thresholds

Defined in `threshold.py`, derived from the **validation** split only (never test,
never `current_claims.csv`) to keep test metrics and final scores honest:

- **High**: denial probability at or above the score marking the top 25% of
  validation claims (the review team's actual capacity cutoff).
- **Medium**: at or above the score marking the top 50%, below the High cutoff.
- **Low**: everything else.

Exact cutoff values for this run are in `outputs/thresholds.json`.

## Design notes

- **Leakage**: `is_denied` and `denial_reason` are excluded from every feature
  matrix (`config.LEAKAGE_COLS`). `denial_reason` is only ever read in
  `error_analysis.py`, against the test split, after the model is frozen.
- **Primary metric**: recall/precision at the top-25% capacity threshold, not raw
  accuracy or a default 0.5 cutoff. See `metrics.py`'s module docstring for the
  reasoning, and Section 1 of the write-up for the cost-asymmetry argument.
- **Calibration**: both candidate models use balanced class weighting, which
  helps ranking but inflates raw probabilities. `CalibratedClassifierCV` (sigmoid
  scaling, 5-fold CV on the training split) corrects this without changing the
  ranking. See `train_model.py`.
- **`top_risk_factors`**: computed via occlusion (neutralize one feature group at
  a time to a training-set typical value, measure the score drop) rather than
  SHAP, to avoid an extra dependency. Documented as a limitation in the write-up.
- **Structural limitation**: roughly 30% of denials ("payer policy or medical
  necessity," "coding error") have no corresponding input field anywhere in the
  data. Quantified in `error_analysis.py` and discussed in the write-up.
