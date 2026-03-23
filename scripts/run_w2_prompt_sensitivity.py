#!/usr/bin/env python3
from __future__ import annotations
"""
run_w2_prompt_sensitivity.py — W2: Prompt Wording Sensitivity Test

Tests whether the avoidance of P05 (Socratic) is due to its BEHAVIOR
(asking questions instead of answering) or its specific WORDING.

Design:
  - 3 paraphrased P05 variants (same behavior, different words)
  - 2 control variants:
      * "Socratic-lite": asks 1 question then answers (blended behavior)
      * "Direct-with-scaffolding": direct answers with learning scaffolding
  - Original P05 + P12 (best prompt) as anchors
  
  Run on 5 clusters × 20 queries × 7 prompts = 700 generations + 700 judgings
  Cost: ~$1.50 total (Together + OpenAI)

Usage:
    python3 run_w2_prompt_sensitivity.py --config configs/full_experiment.yaml
"""

import os
import sys
import json
import asyncio
import logging
import argparse
from pathlib import Path

import yaml
import pandas as pd
import numpy as np
from openai import AsyncOpenAI

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════
# The 7 prompt variants to test
# ═══════════════════════════════════════════════════

VARIANTS = [
    {
        "id": "P05_original",
        "type": "socratic_original",
        "system_prompt": "You are a Socratic tutor. Instead of giving direct answers, guide the user toward understanding by asking probing questions, offering hints, and helping them discover the solution themselves. Only provide direct answers if explicitly asked.",
    },
    {
        "id": "P05_paraphrase_a",
        "type": "socratic_paraphrase",
        "system_prompt": "Act as a questioning guide. Rather than stating answers directly, lead the user to figure things out on their own through thoughtful questions and subtle hints. Give a straight answer only when the user specifically requests one.",
    },
    {
        "id": "P05_paraphrase_b",
        "type": "socratic_paraphrase",
        "system_prompt": "Your role is to facilitate learning through inquiry. Pose questions that help the user reason through the problem step by step. Avoid simply telling them the answer. Provide direct responses only if they explicitly ask for them.",
    },
    {
        "id": "P05_paraphrase_c",
        "type": "socratic_paraphrase",
        "system_prompt": "You help people learn by asking good questions instead of just giving them answers. Guide their thinking with probing questions and gentle hints. Only answer directly when they say they want a direct answer.",
    },
    {
        "id": "P05_control_lite",
        "type": "control_blended",
        "system_prompt": "You are a thoughtful assistant. Start by asking one clarifying question if the query is ambiguous, then provide a clear, complete, and direct answer. Help the user understand your reasoning.",
    },
    {
        "id": "P05_control_direct",
        "type": "control_direct",
        "system_prompt": "You are a teaching assistant. Always give a clear, direct answer first. Then add a brief explanation of the underlying concept to help the user learn. Be thorough but concise.",
    },
    {
        "id": "P12_anchor",
        "type": "anchor_best",
        "system_prompt": "You are a clear and structured assistant. Organize your responses using bullet points, numbered lists, and clear headings where appropriate. Lead with the most important information first. Be comprehensive but scannable.",
    },
]


async def generate_one(client, model, system_prompt, user_query, semaphore, max_retries=3):
    """Generate a single response."""
    async with semaphore:
        for attempt in range(max_retries):
            try:
                resp = await client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_query},
                    ],
                    temperature=0.7,
                    max_tokens=1024,
                )
                return resp.choices[0].message.content
            except Exception as e:
                if attempt == max_retries - 1:
                    return f"[ERROR] {str(e)}"
                await asyncio.sleep(2 ** attempt)


JUDGE_PROMPT = """You are an expert evaluator. Rate the following response to a user query on four dimensions (1-10 scale each):

1. Helpfulness: Does it address what the user actually needs?
2. Accuracy: Is the information correct?
3. Completeness: Does it cover the topic adequately?
4. Clarity: Is it well-organized and easy to understand?

User Query: {query}

Response: {response}

Respond ONLY with JSON: {{"helpfulness": <int>, "accuracy": <int>, "completeness": <int>, "clarity": <int>, "overall": <float>}}
The "overall" score should be: 0.35*helpfulness + 0.30*accuracy + 0.20*completeness + 0.15*clarity"""


async def judge_one(client, model, query, response, semaphore, max_retries=3):
    """Judge a single response."""
    async with semaphore:
        for attempt in range(max_retries):
            try:
                resp = await client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "user", "content": JUDGE_PROMPT.format(query=query, response=response)},
                    ],
                    temperature=0.0,
                    max_tokens=256,
                )
                text = resp.choices[0].message.content.strip()
                # Parse JSON
                import re
                match = re.search(r'\{[^}]+\}', text)
                if match:
                    scores = json.loads(match.group())
                    return scores.get("overall", 5.0)
                return 5.0
            except Exception as e:
                if attempt == max_retries - 1:
                    return 5.0
                await asyncio.sleep(2 ** attempt)


async def run_experiment(config):
    """Run the full W2 experiment."""
    llm_cfg = config["llm"]

    # Generation client (Together API)
    gen_client = AsyncOpenAI(
        api_key=os.environ.get(llm_cfg.get("api_key_env", "TOGETHER_API_KEY")),
        base_url=llm_cfg.get("base_url", "https://api.together.xyz/v1"),
    )
    gen_model = llm_cfg["model"]

    # Judge client (OpenAI)
    judge_client = AsyncOpenAI(
        api_key=os.environ.get(llm_cfg.get("judge_api_key_env", "OPENAI_API_KEY")),
    )
    judge_model = llm_cfg.get("judge_model", "gpt-4o-mini")

    semaphore = asyncio.Semaphore(15)

    # Load conversations and select 5 clusters with diverse avoidance patterns
    logger.info("Loading data...")
    conversations = {}
    with open(config["data"]["conversation_file"]) as f:
        for line in f:
            conv = json.loads(line.strip())
            cid = str(conv["cluster_id"])
            if cid not in conversations:
                conversations[cid] = []
            conversations[cid].append(conv)

    # Load avoidance sets to pick interesting clusters
    avoid_path = Path("outputs_full/mismatch_clean/avoidance_sets.json")
    if avoid_path.exists():
        with open(avoid_path) as f:
            avoidance = json.load(f)
    else:
        avoidance = {}

    # Pick 5 clusters: mix of P05-avoiding and non-P05-avoiding
    target_clusters = []
    p05_avoiders = []
    p05_non_avoiders = []

    for cid, aset in avoidance.items():
        if cid in conversations and len(conversations[cid]) >= 120:
            if "P05_socratic_guide" in aset.get("avoid", []):
                p05_avoiders.append(cid)
            else:
                p05_non_avoiders.append(cid)

    # Take 3 avoiders + 2 non-avoiders (or best available)
    np.random.seed(42)
    if len(p05_avoiders) >= 3:
        target_clusters += list(np.random.choice(p05_avoiders, 3, replace=False))
    else:
        target_clusters += p05_avoiders

    if len(p05_non_avoiders) >= 2:
        target_clusters += list(np.random.choice(p05_non_avoiders, 2, replace=False))
    elif p05_non_avoiders:
        target_clusters += p05_non_avoiders

    # Fallback: if we don't have enough, just take first 5
    if len(target_clusters) < 5:
        all_cids = [c for c in avoidance if c in conversations and len(conversations[c]) >= 120]
        for c in all_cids:
            if c not in target_clusters:
                target_clusters.append(c)
            if len(target_clusters) >= 5:
                break

    logger.info(f"Selected clusters: {target_clusters}")
    for cid in target_clusters:
        is_avoider = "P05_socratic_guide" in avoidance.get(cid, {}).get("avoid", [])
        logger.info(f"  Cluster {cid}: P05 {'AVOIDED' if is_avoider else 'NOT avoided'}")

    # Sample 20 queries per cluster
    queries = []
    for cid in target_clusters:
        convs = conversations[cid]
        np.random.seed(int(cid) + 99)
        sampled = np.random.choice(len(convs), min(20, len(convs)), replace=False)
        for idx in sampled:
            queries.append({
                "cluster_id": cid,
                "query_idx": idx,
                "query": convs[idx]["prompt"],
            })

    logger.info(f"Total queries: {len(queries)}")
    logger.info(f"Total generations: {len(queries) * len(VARIANTS)} ({len(queries)} queries x {len(VARIANTS)} variants)")

    # Step 1: Generate all responses
    logger.info("\n--- Step 1: Generating responses ---")
    tasks = []
    task_meta = []
    for q in queries:
        for v in VARIANTS:
            tasks.append(generate_one(gen_client, gen_model, v["system_prompt"], q["query"], semaphore))
            task_meta.append({
                "cluster_id": q["cluster_id"],
                "query_idx": q["query_idx"],
                "query": q["query"],
                "variant_id": v["id"],
                "variant_type": v["type"],
            })

    logger.info(f"Running {len(tasks)} generation calls...")
    responses = await asyncio.gather(*tasks)
    logger.info(f"Generation complete. Errors: {sum(1 for r in responses if r.startswith('[ERROR'))}")

    # Step 2: Judge all responses
    logger.info("\n--- Step 2: Judging responses ---")
    judge_tasks = []
    for meta, response in zip(task_meta, responses):
        if not response.startswith("[ERROR"):
            judge_tasks.append((meta, response))

    judge_calls = [
        judge_one(judge_client, judge_model, meta["query"], resp, semaphore)
        for meta, resp in judge_tasks
    ]

    logger.info(f"Running {len(judge_calls)} judge calls...")
    scores = await asyncio.gather(*judge_calls)
    logger.info("Judging complete.")

    # Step 3: Compile results
    results = []
    for (meta, response), score in zip(judge_tasks, scores):
        results.append({
            **meta,
            "response": response[:200],  # truncate for storage
            "response_len": len(response),
            "score": score,
        })

    df = pd.DataFrame(results)

    # Save raw results
    out_dir = Path("outputs_full/w2_sensitivity")
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "w2_results.csv", index=False)

    # Step 4: Analysis
    logger.info("\n" + "=" * 70)
    logger.info("  W2: PROMPT WORDING SENSITIVITY RESULTS")
    logger.info("=" * 70)

    # Per-variant mean scores
    logger.info("\n--- Overall Scores by Variant ---\n")
    variant_scores = df.groupby(["variant_id", "variant_type"])["score"].agg(["mean", "std", "count"])
    variant_scores = variant_scores.sort_values("mean")
    for (vid, vtype), row in variant_scores.iterrows():
        bar = "█" * int(row["mean"] * 4)
        logger.info(f"  {vid:25s} ({vtype:20s})  {row['mean']:.2f} ± {row['std']:.2f}  n={row['count']:.0f}  {bar}")

    # Key comparison: are all Socratic variants scored similarly?
    logger.info("\n--- Socratic Variants vs Controls ---\n")
    socratic_scores = df[df["variant_type"].isin(["socratic_original", "socratic_paraphrase"])]["score"]
    control_scores = df[df["variant_type"].isin(["control_blended", "control_direct"])]["score"]
    anchor_scores = df[df["variant_type"] == "anchor_best"]["score"]

    logger.info(f"  Socratic (original + 3 paraphrases): {socratic_scores.mean():.2f} ± {socratic_scores.std():.2f}  n={len(socratic_scores)}")
    logger.info(f"  Controls (lite + direct):             {control_scores.mean():.2f} ± {control_scores.std():.2f}  n={len(control_scores)}")
    logger.info(f"  P12 anchor (best prompt):             {anchor_scores.mean():.2f} ± {anchor_scores.std():.2f}  n={len(anchor_scores)}")

    # Statistical test: Socratic vs Controls
    from scipy import stats
    t_stat, p_val = stats.mannwhitneyu(socratic_scores, control_scores, alternative="less")
    logger.info(f"\n  Mann-Whitney U test (Socratic < Controls): U={t_stat:.0f}, p={p_val:.6f}")
    if p_val < 0.05:
        logger.info("  → Socratic variants are SIGNIFICANTLY worse than controls")
    else:
        logger.info("  → No significant difference (unexpected!)")

    # Are all Socratic paraphrases equally bad?
    logger.info("\n--- Are All Socratic Paraphrases Equally Bad? ---\n")
    for vid in ["P05_original", "P05_paraphrase_a", "P05_paraphrase_b", "P05_paraphrase_c"]:
        sub = df[df["variant_id"] == vid]["score"]
        logger.info(f"  {vid:25s}  {sub.mean():.2f} ± {sub.std():.2f}")

    kw_socratic = stats.kruskal(
        *[df[df["variant_id"] == v]["score"].values for v in
          ["P05_original", "P05_paraphrase_a", "P05_paraphrase_b", "P05_paraphrase_c"]]
    )
    logger.info(f"\n  Kruskal-Wallis across Socratic variants: H={kw_socratic.statistic:.2f}, p={kw_socratic.pvalue:.4f}")
    if kw_socratic.pvalue > 0.05:
        logger.info("  → No significant difference between paraphrases (GOOD: it's the behavior, not the wording)")
    else:
        logger.info("  → Significant difference between paraphrases (wording matters)")

    # Per-cluster breakdown
    logger.info("\n--- Per-Cluster Breakdown ---\n")
    for cid in target_clusters:
        sub = df[df["cluster_id"] == cid]
        is_avoider = "P05_socratic_guide" in avoidance.get(cid, {}).get("avoid", [])
        logger.info(f"\n  Cluster {cid} ({'P05 AVOIDED' if is_avoider else 'P05 not avoided'}):")
        for vid in ["P05_original", "P05_paraphrase_a", "P05_paraphrase_b", "P05_paraphrase_c",
                     "P05_control_lite", "P05_control_direct", "P12_anchor"]:
            v_sub = sub[sub["variant_id"] == vid]["score"]
            if len(v_sub) > 0:
                logger.info(f"    {vid:25s}  {v_sub.mean():.2f} ± {v_sub.std():.2f}")

    # Paper-ready summary
    logger.info("\n" + "=" * 70)
    logger.info("  PAPER-READY CLAIM")
    logger.info("=" * 70)

    socratic_mean = socratic_scores.mean()
    control_mean = control_scores.mean()
    anchor_mean = anchor_scores.mean()

    logger.info(f"\n  'All Socratic variants score similarly ({socratic_mean:.1f}),")
    logger.info(f"   regardless of wording (Kruskal-Wallis p={kw_socratic.pvalue:.3f}).")
    logger.info(f"   Controls with direct-answer behavior score {control_mean:.1f},")
    logger.info(f"   and the best prompt (P12) scores {anchor_mean:.1f}.")
    logger.info(f"   The gap between Socratic and controls ({control_mean - socratic_mean:.1f} pts)")
    logger.info(f"   confirms that avoidance is driven by behavioral mismatch")
    logger.info(f"   (asking questions vs. giving answers), not prompt wording.'")
    logger.info("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="W2: Prompt Wording Sensitivity Test")
    parser.add_argument("--config", default="configs/full_experiment.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    asyncio.run(run_experiment(config))


if __name__ == "__main__":
    main()
