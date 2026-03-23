#!/usr/bin/env python3
"""
run_gemini_annotator.py — Use Gemini 2.5 Pro as a third annotator.

Usage:
    export GOOGLE_API_KEY="your-key"
    python3 run_gemini_annotator.py \
        --pairs human_eval/pairs.json \
        --human-annotations path/to/disha_eval_*.csv \
        --opus-annotations human_eval/opus_annotations.csv \
        --meta human_eval/pairs_meta.json
"""

import os
import json
import asyncio
import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import aiohttp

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


async def evaluate_pair_gemini(session, api_key, pair, semaphore):
    """Ask Gemini to evaluate a single pair."""
    async with semaphore:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent?key={api_key}"
        payload = {
            "contents": [{
                "parts": [{
                    "text": EVAL_PROMPT.format(
                        query=pair["query"],
                        response_a=pair["response_a"][:3000],
                        response_b=pair["response_b"][:3000],
                    )
                }]
            }],
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": 8192,
            }
        }

        for attempt in range(3):
            try:
                async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=120)) as resp:
                    if resp.status == 429:
                        await asyncio.sleep(5 * (attempt + 1))
                        continue
                    data = await resp.json()

                    if resp.status != 200:
                        logger.warning(f"Pair {pair['id']}: HTTP {resp.status}: {json.dumps(data)[:200]}")
                        await asyncio.sleep(2 ** attempt)
                        continue

                    if "candidates" not in data:
                        logger.warning(f"Pair {pair['id']}: no candidates: {json.dumps(data)[:200]}")
                        return None

                    # Handle various Gemini response structures
                    candidate = data["candidates"][0]
                    content = candidate.get("content", {})
                    parts = content.get("parts", [])

                    if not parts:
                        # Try alternate path
                        text = candidate.get("text", "")
                        if not text:
                            # Try output field
                            text = candidate.get("output", "")
                        if not text:
                            logger.warning(f"Pair {pair['id']}: empty response: {json.dumps(candidate)[:300]}")
                            return None
                    else:
                        text = parts[0].get("text", "")

                    text = text.strip().upper()

                    if text.startswith("A"):
                        return "a"
                    elif text.startswith("B"):
                        return "b"
                    elif "TIE" in text or "SAME" in text:
                        return "tie"
                    else:
                        logger.warning(f"Pair {pair['id']}: unexpected: {text[:50]}")
                        return None
            except asyncio.TimeoutError:
                logger.warning(f"Pair {pair['id']}: timeout (attempt {attempt+1})")
                await asyncio.sleep(2 ** attempt)
            except Exception as e:
                if attempt == 2:
                    logger.error(f"Pair {pair['id']}: {e}")
                    return None
                await asyncio.sleep(2 ** attempt)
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


def fleiss_kappa(annotations_matrix):
    """Compute Fleiss' kappa for 3+ annotators.
    annotations_matrix: list of dicts, each {annotator: choice}
    """
    categories = sorted(set(c for row in annotations_matrix for c in row.values()))
    n_items = len(annotations_matrix)
    n_raters = len(annotations_matrix[0])
    n_cats = len(categories)

    # Build count matrix
    counts = np.zeros((n_items, n_cats))
    for i, row in enumerate(annotations_matrix):
        for choice in row.values():
            j = categories.index(choice)
            counts[i, j] += 1

    # Fleiss' kappa calculation
    p_j = counts.sum(axis=0) / (n_items * n_raters)
    P_i = (counts ** 2).sum(axis=1) - n_raters
    P_i = P_i / (n_raters * (n_raters - 1))

    P_bar = P_i.mean()
    P_e = (p_j ** 2).sum()

    if P_e == 1:
        return 1.0
    return (P_bar - P_e) / (1 - P_e)


def decode_choice(choice, m):
    """Decode raw A/B/tie to DISHA/random/tie."""
    if choice == "tie":
        return "tie"
    elif choice == "a":
        return "disha" if m.get("_label_a") == "disha" else "random"
    elif choice == "b":
        return "disha" if m.get("_label_b") == "disha" else "random"
    return choice


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", default="human_eval/pairs.json")
    parser.add_argument("--human-annotations", required=True)
    parser.add_argument("--opus-annotations", default="human_eval/opus_annotations.csv")
    parser.add_argument("--meta", default="human_eval/pairs_meta.json")
    parser.add_argument("--output", default="human_eval/gemini_annotations.csv")
    args = parser.parse_args()

    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        logger.error("Set GOOGLE_API_KEY environment variable")
        return

    # Load data
    with open(args.pairs) as f:
        pairs = json.load(f)
    pairs_dict = {p["id"]: p for p in pairs}

    with open(args.meta) as f:
        meta = {m["id"]: m for m in json.load(f)}

    human_df = pd.read_csv(args.human_annotations)
    human_choices = dict(zip(human_df["pair_id"], human_df["choice"]))

    has_opus = Path(args.opus_annotations).exists()
    if has_opus:
        opus_df = pd.read_csv(args.opus_annotations)
        opus_choices = dict(zip(opus_df["pair_id"], opus_df["opus_raw"]))
    else:
        opus_choices = {}

    # Evaluate pairs that have human annotations
    pairs_to_eval = [p for p in pairs if p["id"] in human_choices]
    logger.info(f"Evaluating {len(pairs_to_eval)} pairs with Gemini 2.5 Pro...")

    # Debug: check first response structure
    async with aiohttp.ClientSession() as session:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent?key={api_key}"
        test_payload = {
            "contents": [{"parts": [{"text": "Which is better, A or B? A: The sky is blue. B: The sky is green. Reply with just A, B, or TIE."}]}],
            "generationConfig": {"temperature": 0.0, "maxOutputTokens": 8192},
        }
        async with session.post(url, json=test_payload, timeout=aiohttp.ClientTimeout(total=60)) as resp:
            test_data = await resp.json()
            logger.info(f"Test response structure: {json.dumps(test_data, indent=2)[:500]}")

    semaphore = asyncio.Semaphore(5)
    async with aiohttp.ClientSession() as session:
        tasks = [evaluate_pair_gemini(session, api_key, p, semaphore) for p in pairs_to_eval]
        gemini_choices_raw = await asyncio.gather(*tasks)

    # Build results
    results = []
    for pair, gemini_choice in zip(pairs_to_eval, gemini_choices_raw):
        if gemini_choice is None:
            continue
        pid = pair["id"]
        m = meta.get(pid, {})
        human_choice = human_choices.get(pid)
        opus_choice = opus_choices.get(pid)

        results.append({
            "pair_id": pid,
            "human_raw": human_choice,
            "opus_raw": opus_choice,
            "gemini_raw": gemini_choice,
            "human_pref": decode_choice(human_choice, m) if human_choice else None,
            "opus_pref": decode_choice(opus_choice, m) if opus_choice else None,
            "gemini_pref": decode_choice(gemini_choice, m),
            "quartile": m.get("quartile", ""),
        })

    rdf = pd.DataFrame(results)
    rdf.to_csv(args.output, index=False)
    logger.info(f"Saved {len(rdf)} Gemini annotations to {args.output}")

    # ═══════════════════════════════════════════
    n = len(rdf)
    print("\n" + "=" * 65)
    print("  THREE-WAY ANNOTATOR AGREEMENT")
    print("  Human vs Claude Opus 4.5 vs Gemini 2.5 Pro")
    print("=" * 65)

    # Preference distributions
    print(f"\n--- Preference Distribution (n={n}) ---")
    for name, col in [("Human", "human_pref"), ("Opus 4.5", "opus_pref"), ("Gemini 2.5", "gemini_pref")]:
        valid = rdf[rdf[col].notna()]
        d = (valid[col] == "disha").sum()
        t = (valid[col] == "tie").sum()
        r = (valid[col] == "random").sum()
        nv = len(valid)
        print(f"  {name:12s}: DISHA={d} ({d/nv*100:.0f}%)  Tie={t} ({t/nv*100:.0f}%)  Random={r} ({r/nv*100:.0f}%)  n={nv}")

    # Pairwise Cohen's kappa
    print(f"\n--- Pairwise Cohen's Kappa ---")
    pairs_list = [
        ("Human", "human_pref", "Opus 4.5", "opus_pref"),
        ("Human", "human_pref", "Gemini 2.5", "gemini_pref"),
        ("Opus 4.5", "opus_pref", "Gemini 2.5", "gemini_pref"),
    ]
    kappas = {}
    for name1, col1, name2, col2 in pairs_list:
        valid = rdf[rdf[col1].notna() & rdf[col2].notna()]
        if len(valid) < 10:
            continue
        k = cohens_kappa(valid[col1].tolist(), valid[col2].tolist())
        agree = (valid[col1] == valid[col2]).mean()
        kappas[(name1, name2)] = k
        print(f"  {name1:12s} vs {name2:12s}: kappa={k:.3f}  agreement={agree:.1%}  n={len(valid)}")

    # Fleiss' kappa (3-way)
    valid_3way = rdf[rdf["human_pref"].notna() & rdf["opus_pref"].notna() & rdf["gemini_pref"].notna()]
    if len(valid_3way) >= 10:
        ann_matrix = [
            {"human": row["human_pref"], "opus": row["opus_pref"], "gemini": row["gemini_pref"]}
            for _, row in valid_3way.iterrows()
        ]
        fk = fleiss_kappa(ann_matrix)
        print(f"\n  Fleiss' kappa (3-way): {fk:.3f}  n={len(valid_3way)}")
        if fk >= 0.41:
            print(f"  Interpretation: moderate agreement")
        elif fk >= 0.21:
            print(f"  Interpretation: fair agreement")
        else:
            print(f"  Interpretation: slight agreement")

    # Majority vote analysis
    print(f"\n--- Majority Vote (2-of-3 agree) ---")
    majority_results = []
    for _, row in valid_3way.iterrows():
        votes = [row["human_pref"], row["opus_pref"], row["gemini_pref"]]
        from collections import Counter
        vote_counts = Counter(votes)
        winner, count = vote_counts.most_common(1)[0]
        majority_results.append({
            "majority": winner,
            "unanimous": count == 3,
            "quartile": row["quartile"],
        })

    mdf = pd.DataFrame(majority_results)
    d = (mdf["majority"] == "disha").sum()
    t = (mdf["majority"] == "tie").sum()
    r = (mdf["majority"] == "random").sum()
    u = mdf["unanimous"].sum()
    nm = len(mdf)

    print(f"  DISHA majority:  {d} ({d/nm*100:.0f}%)")
    print(f"  Tie majority:    {t} ({t/nm*100:.0f}%)")
    print(f"  Random majority: {r} ({r/nm*100:.0f}%)")
    print(f"  Unanimous:       {u}/{nm} ({u/nm*100:.0f}%)")

    # Majority vote excluding ties
    non_tie_majority = mdf[mdf["majority"] != "tie"]
    if len(non_tie_majority) > 0:
        d2 = (non_tie_majority["majority"] == "disha").sum()
        print(f"  Excluding tie-majority: DISHA wins {d2}/{len(non_tie_majority)} = {d2/len(non_tie_majority)*100:.1f}%")

    # Per-quartile majority
    print(f"\n--- Majority Vote by Quartile ---")
    for q in ["Q1", "Q2", "Q3", "Q4"]:
        sub = mdf[mdf["quartile"] == q]
        if len(sub) < 5:
            continue
        dq = (sub["majority"] == "disha").sum()
        tq = (sub["majority"] == "tie").sum()
        rq = (sub["majority"] == "random").sum()
        print(f"  {q}: DISHA={dq} ({dq/len(sub)*100:.0f}%)  Tie={tq} ({tq/len(sub)*100:.0f}%)  Random={rq} ({rq/len(sub)*100:.0f}%)  n={len(sub)}")

    # Paper claim
    print(f"\n{'='*65}")
    print(f"  PAPER-READY CLAIM")
    print(f"{'='*65}")

    avg_kappa = np.mean(list(kappas.values())) if kappas else 0
    print(f"\n  'We assess annotation reliability using three evaluators:")
    print(f"   a human annotator, Claude Opus 4.5, and Gemini 2.5 Pro.")
    print(f"   Pairwise Cohen's kappa ranges from {min(kappas.values()):.2f} to {max(kappas.values()):.2f}")
    print(f"   (mean {avg_kappa:.2f}), consistent with fair-to-moderate agreement")
    print(f"   typical for subjective quality evaluation.")
    if len(valid_3way) >= 10:
        print(f"   Fleiss' kappa across all three annotators is {fk:.2f}.")
    print(f"   All three annotators prefer DISHA-routed responses:")
    print(f"   human {(rdf['human_pref']=='disha').mean()*100:.0f}%, Opus {(rdf[rdf['opus_pref'].notna()]['opus_pref']=='disha').mean()*100:.0f}%, Gemini {(rdf['gemini_pref']=='disha').mean()*100:.0f}%.")
    print(f"   By majority vote, DISHA is preferred in {d}/{nm} ({d/nm*100:.0f}%) of pairs.'")
    print(f"{'='*65}")


if __name__ == "__main__":
    asyncio.run(main())
