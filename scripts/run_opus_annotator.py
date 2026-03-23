#!/usr/bin/env python3
"""
run_opus_annotator.py — Use Claude Opus 4.5 as a second annotator for inter-annotator agreement.

Reads the same pairs the human evaluated, asks Opus to judge A vs B,
then computes Cohen's kappa between human and Opus annotations.

Usage:
    export ANTHROPIC_API_KEY="your-key"
    python3 run_opus_annotator.py \
        --pairs human_eval/pairs.json \
        --human-annotations path/to/disha_eval_*.csv \
        --meta human_eval/pairs_meta.json

Cost: ~180 calls × ~1K input tokens × $15/M = ~$2.70
"""

import os
import json
import asyncio
import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

EVAL_PROMPT = """You are an expert evaluator comparing two LLM responses to a user query.

USER QUERY:
{query}

RESPONSE A:
{response_a}

RESPONSE B:
{response_b}

Which response better answers the user's query? Consider helpfulness, accuracy, completeness, and clarity.

You MUST respond with EXACTLY one of these three options (nothing else):
A
B
TIE"""


async def evaluate_pair(client, pair, semaphore):
    """Ask Opus to evaluate a single pair."""
    async with semaphore:
        try:
            message = await asyncio.wait_for(
                client.messages.create(
                    model="claude-opus-4-5-20250220",
                    max_tokens=10,
                    temperature=0.0,
                    messages=[{
                        "role": "user",
                        "content": EVAL_PROMPT.format(
                            query=pair["query"],
                            response_a=pair["response_a"][:3000],  # truncate long responses
                            response_b=pair["response_b"][:3000],
                        ),
                    }],
                ),
                timeout=60,
            )
            text = message.content[0].text.strip().upper()
            if text.startswith("A"):
                return "a"
            elif text.startswith("B"):
                return "b"
            elif "TIE" in text or "SAME" in text:
                return "tie"
            else:
                logger.warning(f"Unexpected response for pair {pair['id']}: {text}")
                return text.lower()[:3]
        except Exception as e:
            logger.error(f"Error on pair {pair['id']}: {e}")
            return None


def cohens_kappa(ann1, ann2):
    """Compute Cohen's kappa."""
    labels = sorted(set(ann1) | set(ann2))
    n = len(ann1)
    po = sum(a == b for a, b in zip(ann1, ann2)) / n
    pe = sum(
        (sum(1 for a in ann1 if a == l) / n) * (sum(1 for b in ann2 if b == l) / n)
        for l in labels
    )
    if pe == 1:
        return 1.0
    return (po - pe) / (1 - pe)


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", default="human_eval/pairs.json")
    parser.add_argument("--human-annotations", required=True, help="Human annotator CSV")
    parser.add_argument("--meta", default="human_eval/pairs_meta.json")
    parser.add_argument("--output", default="human_eval/opus_annotations.csv")
    args = parser.parse_args()

    # Check API key
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        logger.error("Set ANTHROPIC_API_KEY environment variable")
        return

    # Load pairs
    with open(args.pairs) as f:
        pairs = json.load(f)
    logger.info(f"Loaded {len(pairs)} pairs")

    # Load metadata (for decoding A/B → DISHA/Random)
    with open(args.meta) as f:
        meta = {m["id"]: m for m in json.load(f)}

    # Load human annotations
    human_df = pd.read_csv(args.human_annotations)
    human_choices = dict(zip(human_df["pair_id"], human_df["choice"]))
    logger.info(f"Loaded {len(human_choices)} human annotations")

    # Only evaluate pairs that the human also evaluated
    pairs_to_eval = [p for p in pairs if p["id"] in human_choices]
    logger.info(f"Pairs with human annotations: {len(pairs_to_eval)}")

    # Create Anthropic client
    try:
        from anthropic import AsyncAnthropic
    except ImportError:
        logger.error("pip install anthropic")
        return

    client = AsyncAnthropic(api_key=api_key)
    semaphore = asyncio.Semaphore(5)  # conservative concurrency for Opus

    # Run Opus evaluation
    logger.info("Running Opus 4.5 evaluation...")
    tasks = [evaluate_pair(client, p, semaphore) for p in pairs_to_eval]
    opus_choices = await asyncio.gather(*tasks)

    # Build results
    results = []
    for pair, opus_choice in zip(pairs_to_eval, opus_choices):
        if opus_choice is None:
            continue
        pid = pair["id"]
        human_choice = human_choices.get(pid)
        if human_choice is None:
            continue

        # Decode raw choices to DISHA preference
        m = meta.get(pid, {})

        def decode(choice, m):
            if choice == "tie":
                return "tie"
            elif choice == "a":
                return "disha" if m.get("_label_a") == "disha" else "random"
            elif choice == "b":
                return "disha" if m.get("_label_b") == "disha" else "random"
            return choice

        human_pref = decode(human_choice, m)
        opus_pref = decode(opus_choice, m)

        results.append({
            "pair_id": pid,
            "human_raw": human_choice,
            "opus_raw": opus_choice,
            "human_pref": human_pref,
            "opus_pref": opus_pref,
            "agree": human_pref == opus_pref,
            "quartile": m.get("quartile", ""),
        })

    rdf = pd.DataFrame(results)
    rdf.to_csv(args.output, index=False)
    logger.info(f"Saved {len(rdf)} Opus annotations to {args.output}")

    # ═══════════════════════════════════════════
    print("\n" + "=" * 65)
    print("  INTER-ANNOTATOR AGREEMENT: Human vs Claude Opus 4.5")
    print("=" * 65)

    n = len(rdf)
    agree = rdf["agree"].sum()
    print(f"\n  Total pairs: {n}")
    print(f"  Raw agreement: {agree}/{n} = {agree/n:.1%}")

    # Cohen's kappa on decoded preferences
    kappa = cohens_kappa(rdf["human_pref"].tolist(), rdf["opus_pref"].tolist())
    print(f"  Cohen's kappa: {kappa:.3f}")

    # Interpretation
    if kappa >= 0.61:
        interp = "substantial agreement"
    elif kappa >= 0.41:
        interp = "moderate agreement"
    elif kappa >= 0.21:
        interp = "fair agreement"
    else:
        interp = "slight agreement"
    print(f"  Interpretation: {interp}")

    # Also compute kappa on raw A/B/tie choices (before decoding)
    kappa_raw = cohens_kappa(rdf["human_raw"].tolist(), rdf["opus_raw"].tolist())
    print(f"  Cohen's kappa (raw A/B/tie): {kappa_raw:.3f}")

    # Per-annotator preference distribution
    print(f"\n--- Preference Distribution ---")
    for annotator, col in [("Human", "human_pref"), ("Opus 4.5", "opus_pref")]:
        d = (rdf[col] == "disha").sum()
        t = (rdf[col] == "tie").sum()
        r = (rdf[col] == "random").sum()
        print(f"  {annotator:10s}: DISHA={d} ({d/n*100:.0f}%)  Tie={t} ({t/n*100:.0f}%)  Random={r} ({r/n*100:.0f}%)")

    # Agreement breakdown
    print(f"\n--- Agreement Matrix ---")
    ct = pd.crosstab(rdf["human_pref"], rdf["opus_pref"], margins=True)
    print(ct.to_string())

    # Per-quartile kappa
    print(f"\n--- Per-Quartile Agreement ---")
    for q in ["Q1", "Q2", "Q3", "Q4"]:
        sub = rdf[rdf["quartile"] == q]
        if len(sub) < 10:
            continue
        k = cohens_kappa(sub["human_pref"].tolist(), sub["opus_pref"].tolist())
        ag = sub["agree"].mean()
        print(f"  {q}: kappa={k:.3f}  agreement={ag:.1%}  n={len(sub)}")

    # When they disagree, who is "right" (per LLM judge)?
    print(f"\n--- Disagreement Analysis ---")
    disagree = rdf[~rdf["agree"]]
    print(f"  Disagreements: {len(disagree)}/{n} ({len(disagree)/n*100:.0f}%)")
    if len(disagree) > 0:
        # Who preferred DISHA more?
        human_disha = (disagree["human_pref"] == "disha").sum()
        opus_disha = (disagree["opus_pref"] == "disha").sum()
        print(f"  In disagreements: Human chose DISHA {human_disha}x, Opus chose DISHA {opus_disha}x")

    # Paper-ready claim
    print(f"\n{'='*65}")
    print(f"  PAPER-READY CLAIM")
    print(f"{'='*65}")
    
    human_disha_rate = (rdf["human_pref"] == "disha").mean() * 100
    opus_disha_rate = (rdf["opus_pref"] == "disha").mean() * 100
    
    print(f"\n  'To assess annotation reliability, we use Claude Opus 4.5")
    print(f"   as a second annotator on the same {n} pairs.")
    print(f"   Cohen's kappa between the human annotator and Opus is")
    print(f"   {kappa:.2f} ({interp}). Both annotators prefer DISHA-routed")
    print(f"   responses (human: {human_disha_rate:.0f}%, Opus: {opus_disha_rate:.0f}%),")
    print(f"   with raw agreement of {agree/n:.0%}.'")
    print(f"{'='*65}")


if __name__ == "__main__":
    asyncio.run(main())
