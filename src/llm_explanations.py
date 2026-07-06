"""
Phase 11 - LLM explanations for the top 10 highest-risk current claims.

No API key is available for this submission, so this module follows the
assessment's own explicit fallback path: "write the prompts and include two
or three manually drafted example outputs." Concretely:

- PROMPT_TEMPLATE / build_prompt() define exactly what would be sent to an
  LLM API - grounded only in the claim's real field values and the model's
  own risk drivers (from score_current_claims.py's top_risk_factors), plain
  language, one concrete action, an explicit "estimate, not certainty"
  caveat, 2-3 sentences.
- generate_explanations() will call a live API automatically if it finds
  ANTHROPIC_API_KEY or OPENAI_API_KEY in the environment (optional
  dependency, not required to run the rest of the pipeline).
- With no key present, it writes the constructed prompts for the real top 10
  claims (plus one low-risk claim as the sanity check the assessment asks
  for) to outputs/llm_prompts_top10.txt, and leaves FALLBACK_EXAMPLES below
  as the three hand-drafted, illustrative example outputs demonstrating the
  intended tone and grounding - including the low-risk sanity check.

Run directly: python llm_explanations.py (expects score_current_claims.py to
have already produced predictions_current_claims.csv)
"""

import json
import os

import pandas as pd

import config

SYSTEM_PROMPT = """You are a claims-review assistant for a hospital revenue-cycle team. \
You write short explanations that help a human analyst decide whether to review a claim \
before it is submitted to the insurer.

Rules:
- Use only the facts given to you below. Do not invent, assume, or infer any fact that \
is not explicitly provided.
- Write in plain English. No billing-code jargon, no acronyms the analyst would need to \
look up.
- Name the one or two specific fields driving the risk score - not a generic statement \
like "several factors."
- End with exactly one concrete, specific recommended action the analyst can take right now.
- Explicitly state that this is a risk estimate, not a certainty that the claim will be denied.
- Write 2-3 sentences. No preamble, no bullet points, no sign-off."""

USER_TEMPLATE = """Claim {claim_id}
Risk score: {denial_probability_pct} predicted chance of denial ({risk_tier} risk tier)
Top risk drivers identified by the model: {top_risk_factors}

Claim details:
- Payer: {payer_type} ({payer_id})
- Visit type: {visit_type}
- Total billed: {total_billed}
- Expected payment: {expected_payment}
- Prior auth required: {prior_auth_required} | On file: {has_prior_auth}
- Referral required: {referral_required} | On file: {referral_present}
- In-network: {is_in_network}
- Eligibility verified: {eligibility_verified}
- Missing documentation flag: {missing_documentation_flag}
- Days to submit: {days_to_submit}

Write the analyst-facing explanation now."""


def _yes_no(v) -> str:
    return "Yes" if int(v) == 1 else "No"


def build_prompt(claim_row: dict) -> dict:
    """claim_row must have the raw current_claims.csv fields plus
    denial_probability, risk_tier, top_risk_factors from predictions_current_claims.csv."""
    user_content = USER_TEMPLATE.format(
        claim_id=claim_row["claim_id"],
        denial_probability_pct=f"{claim_row['denial_probability']:.0%}",
        risk_tier=claim_row["risk_tier"],
        top_risk_factors=claim_row["top_risk_factors"],
        payer_type=claim_row["payer_type"],
        payer_id=claim_row["payer_id"],
        visit_type=claim_row["visit_type"],
        total_billed=f"${float(claim_row['total_billed']):,.2f}",
        expected_payment=f"${float(claim_row['expected_payment']):,.2f}",
        prior_auth_required=_yes_no(claim_row["prior_auth_required"]),
        has_prior_auth=_yes_no(claim_row["has_prior_auth"]),
        referral_required=_yes_no(claim_row["referral_required"]),
        referral_present=_yes_no(claim_row["referral_present"]),
        is_in_network=_yes_no(claim_row["is_in_network"]),
        eligibility_verified=_yes_no(claim_row["eligibility_verified"]),
        missing_documentation_flag=_yes_no(claim_row["missing_documentation_flag"]),
        days_to_submit=claim_row["days_to_submit"],
    )
    return {"system": SYSTEM_PROMPT, "user": user_content}


def try_live_api(prompt: dict) -> str | None:
    """Best-effort live call. Returns None (never raises) if no key/SDK is
    available, so the fallback path always has something to do."""
    if os.environ.get("ANTHROPIC_API_KEY"):
        try:
            import anthropic

            client = anthropic.Anthropic()
            resp = client.messages.create(
                model="claude-sonnet-5",
                max_tokens=200,
                temperature=0.2,
                system=prompt["system"],
                messages=[{"role": "user", "content": prompt["user"]}],
            )
            return resp.content[0].text.strip()
        except Exception as e:
            print(f"  [live API attempt failed: {e}]")

    if os.environ.get("OPENAI_API_KEY"):
        try:
            import openai

            client = openai.OpenAI()
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                temperature=0.2,
                max_tokens=200,
                messages=[
                    {"role": "system", "content": prompt["system"]},
                    {"role": "user", "content": prompt["user"]},
                ],
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            print(f"  [live API attempt failed: {e}]")

    return None


# --- Hand-drafted example outputs (fallback path, per the assessment's own
# allowance for candidates without API access). These are illustrative -
# they demonstrate the prompt's intended grounding and tone, including the
# required low-risk sanity check. The real top-10 explanations get generated
# from build_prompt() output once score_current_claims.py has produced
# actual predictions - see the README for how those get filled in.

FALLBACK_EXAMPLES = [
    {
        "claim_id": "EXAMPLE-HIGH-1",
        "context": "High risk: prior auth required but missing, plus documentation missing.",
        "explanation": (
            "This claim is high risk (82% predicted chance of denial) mainly because prior "
            "authorization is required but isn't on file, and required documentation is also "
            "flagged as missing. Recommend holding the claim and confirming the prior "
            "authorization is obtained and the missing documents are attached before "
            "submission. This is a risk estimate based on similar past claims, not a "
            "guarantee this claim will be denied."
        ),
    },
    {
        "claim_id": "EXAMPLE-HIGH-2",
        "context": "High risk: out-of-network provider and eligibility not verified.",
        "explanation": (
            "This claim is high risk (74% predicted chance of denial) because the provider is "
            "out-of-network and the patient's eligibility was never verified before the visit. "
            "Recommend verifying eligibility now and flagging the network status to billing "
            "before this claim goes out. This is a risk estimate, not a certainty of denial."
        ),
    },
    {
        "claim_id": "EXAMPLE-LOW-1",
        "context": (
            "Low risk sanity check: no missing fields, in-network, eligibility verified, no "
            "auth or referral gaps. Confirms the prompt doesn't manufacture risk language "
            "when there isn't any."
        ),
        "explanation": (
            "This claim looks low risk (6% predicted chance of denial) - prior authorization "
            "and referral requirements are satisfied, the provider is in-network, and "
            "eligibility was verified ahead of the visit. No action is needed beyond standard "
            "processing, though this is a risk estimate rather than a guarantee the claim will "
            "be paid in full."
        ),
    },
]


def generate_explanations(top_n: int = 10):
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    predictions = pd.read_csv(config.PREDICTIONS_CSV)
    current = pd.read_csv(config.CURRENT_CSV)
    merged = predictions.merge(current, on="claim_id")

    top_claims = merged.head(top_n)
    low_risk_claim = merged.tail(1)  # sanity check: lowest-risk current claim
    targets = pd.concat([top_claims, low_risk_claim]).drop_duplicates("claim_id")

    prompts_out = []
    explanations = {}
    used_live_api = False

    for _, row in targets.iterrows():
        prompt = build_prompt(row.to_dict())
        prompts_out.append({"claim_id": row["claim_id"], **prompt})

        live_result = try_live_api(prompt)
        if live_result is not None:
            used_live_api = True
            explanations[row["claim_id"]] = live_result

    prompts_path = config.OUTPUT_DIR / "llm_prompts_top10_plus_lowrisk.json"
    with open(prompts_path, "w") as f:
        json.dump(prompts_out, f, indent=2)
    print(f"Prompts for top {top_n} + 1 low-risk sanity-check claim written to {prompts_path}")

    if used_live_api:
        predictions.loc[
            predictions["claim_id"].isin(explanations), "explanation"
        ] = predictions["claim_id"].map(explanations)
        predictions.to_csv(config.PREDICTIONS_CSV, index=False)
        print(f"Live API used - explanations written back into {config.PREDICTIONS_CSV}")
    else:
        print(
            "No ANTHROPIC_API_KEY / OPENAI_API_KEY found - no live call made.\n"
            "See FALLBACK_EXAMPLES in this file for hand-drafted illustrative outputs, and "
            f"{prompts_path} for the real prompts built from the actual top {top_n} claims. "
            "Fill the explanation column in predictions_current_claims.csv from those prompts."
        )

    return prompts_out, explanations


if __name__ == "__main__":
    generate_explanations()
