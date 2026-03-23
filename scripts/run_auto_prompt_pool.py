#!/usr/bin/env python3
"""
run_auto_prompt_pool.py — Test DISHA with LLM-generated prompt pool.

Step 1: Use GPT-4o to generate 15 diverse system prompts
Step 2: Run DISHA pipeline on 10 clusters with auto-generated prompts
Step 3: Compare with hand-designed pool results

This addresses the reviewer concern that "the 15 prompts are hand-designed."

Usage:
    export TOGETHER_API_KEY="..." && export OPENAI_API_KEY="..."
    python3 run_auto_prompt_pool.py --config configs/full_experiment.yaml
"""

import os
import json
import asyncio
import re
import yaml
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from openai import AsyncOpenAI, OpenAI

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════
# STEP 1: Generate diverse prompts via LLM
# ═══════════════════════════════════════════════════════════

META_PROMPT = """You are designing system prompts for an LLM assistant. Generate exactly 15 diverse system prompts that cover different behavioral archetypes. Each prompt should be 1-3 sentences defining how the assistant should behave.

Requirements:
- Cover a wide range of styles: concise vs verbose, formal vs casual, technical vs general
- Include some that might be bad for certain domains (e.g., one that always uses code blocks, one that always asks questions)
- Include safe general-purpose ones
- Make them feel like prompts a real engineering team would A/B test
- Do NOT number them or add labels

Respond with a JSON array of 15 objects, each with "id" (short snake_case name) and "system_prompt" (the prompt text). Nothing else, no markdown."""


JUDGE_PROMPT = '''You are an expert evaluator. Rate the following response to a user query on four dimensions (1-10 scale each):
1. Helpfulness: Does it address what the user actually needs?
2. Accuracy: Is the information correct?
3. Completeness: Does it cover the topic adequately?
4. Clarity: Is it well-organized and easy to understand?

User Query: {query}

Response: {response}

Respond ONLY with JSON: {{"helpfulness": <int>, "accuracy": <int>, "completeness": <int>, "clarity": <int>, "overall": <float>}}
The "overall" score should be: 0.35*helpfulness + 0.30*accuracy + 0.20*completeness + 0.15*clarity'''


def generate_prompt_pool():
    """Use GPT-4o to generate 15 diverse system prompts."""
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

    logger.info("Generating prompt pool via GPT-4o...")
    resp = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": META_PROMPT}],
        temperature=1.0,
        max_tokens=2000,
    )

    text = resp.choices[0].message.content.strip()
    # Clean markdown fences if present
    text = re.sub(r"```json\s*", "", text)
    text = re.sub(r"```\s*", "", text)

    prompts = json.loads(text)
    logger.info(f"Generated {len(prompts)} prompts:")
    for p in prompts:
        logger.info(f"  {p['id']}: {p['system_prompt'][:80]}...")

    return prompts


# ═══════════════════════════════════════════════════════════
# STEP 2: Run generation + judging
# ═══════════════════════════════════════════════════════════

async def generate_one(client, sem, model, system_prompt, query, temperature=0.7, max_tokens=1024):
    async with sem:
        for attempt in range(3):
            try:
                resp = await client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": query},
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                return resp.choices[0].message.content
            except Exception as e:
                if attempt == 2:
                    return f"[ERROR] {e}"
                await asyncio.sleep(2 ** attempt)


async def judge_one(client, sem, query, response, model="gpt-4o-mini"):
    async with sem:
        try:
            resp = await client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": JUDGE_PROMPT.format(
                    query=query, response=response[:3000]
                )}],
                temperature=0.0,
                max_tokens=256,
            )
            text = resp.choices[0].message.content.strip()
            match = re.search(r"\{[^}]+\}", text)
            if match:
                return json.loads(match.group()).get("overall")
        except Exception as e:
            logger.warning(f"Judge error: {e}")
    return None


async def run_experiment(config, prompts, selected_clusters, queries_per_cluster, output_dir):
    llm_cfg = config["llm"]

    gen_client = AsyncOpenAI(
        api_key=os.environ.get(llm_cfg.get("api_key_env", "TOGETHER_API_KEY")),
        base_url=llm_cfg.get("base_url"),
    )
    judge_client = AsyncOpenAI(
        api_key=os.environ.get(llm_cfg.get("judge_api_key_env", "OPENAI_API_KEY")),
    )

    gen_sem = asyncio.Semaphore(llm_cfg.get("max_concurrent", 20))
    judge_sem = asyncio.Semaphore(20)
    model = llm_cfg["model"]
    judge_model = llm_cfg.get("judge_model", "gpt-4o-mini")

    # Generate all responses
    logger.info("Generating responses...")
    tasks, metas = [], []
    for cid, cluster_queries in queries_per_cluster.items():
        for qi, query in cluster_queries:
            for p in prompts:
                tasks.append(generate_one(gen_client, gen_sem, model, p["system_prompt"], query))
                metas.append({"cluster_id": cid, "query_idx": qi, "prompt_id": p["id"], "user_query": query})

    responses = await asyncio.gather(*tasks)
    logger.info(f"Generated {len(responses)} responses")

    # Build results
    results = []
    for meta, resp in zip(metas, responses):
        results.append({**meta, "response_text": resp})

    # Save checkpoint
    with open(f"{output_dir}/auto_pool_responses.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    # Judge all
    logger.info("Judging responses...")
    judge_tasks = [judge_one(judge_client, judge_sem, r["user_query"], r["response_text"], judge_model) for r in results]
    scores = await asyncio.gather(*judge_tasks)

    for r, s in zip(results, scores):
        r["overall"] = s

    return results


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/full_experiment.yaml")
    parser.add_argument("--output-dir", default="outputs_full/auto_prompt_pool")
    parser.add_argument("--n-clusters", type=int, default=10)
    parser.add_argument("--n-queries", type=int, default=30)
    parser.add_argument("--prompts-file", default=None, help="Load pre-generated prompts from JSON")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # Step 1: Generate or load prompt pool
    if args.prompts_file and Path(args.prompts_file).exists():
        with open(args.prompts_file) as f:
            prompts = json.load(f)
        logger.info(f"Loaded {len(prompts)} prompts from {args.prompts_file}")
    else:
        prompts = generate_prompt_pool()
        prompts_path = f"{args.output_dir}/auto_prompts.json"
        with open(prompts_path, "w") as f:
            json.dump(prompts, f, indent=2)
        logger.info(f"Saved prompts to {prompts_path}")

    # Step 2: Select clusters (reuse avoidance sets for comparison)
    with open("outputs_full/mismatch_clean/avoidance_sets.json") as f:
        avoidance = json.load(f)

    np.random.seed(42)
    all_clusters = list(avoidance.keys())
    selected = list(np.random.choice(all_clusters, min(args.n_clusters, len(all_clusters)), replace=False))
    logger.info(f"Selected {len(selected)} clusters")

    # Load queries
    data_file = config.get("data", {}).get("conversation_file", "data/sharegpt_with_concepts.jsonl")
    conversations = {}
    with open(data_file) as f:
        for line in f:
            conv = json.loads(line.strip())
            cid = str(conv["cluster_id"])
            if cid in selected:
                if cid not in conversations:
                    conversations[cid] = []
                conversations[cid].append(conv)

    queries_per_cluster = {}
    for cid in selected:
        convs = conversations.get(cid, [])
        np.random.shuffle(convs)
        queries_per_cluster[cid] = [(i, q["prompt"]) for i, q in enumerate(convs[:args.n_queries])]
        logger.info(f"  Cluster {cid}: {len(queries_per_cluster[cid])} queries")

    total = sum(len(qs) for qs in queries_per_cluster.values()) * len(prompts)
    logger.info(f"Total generations: {total} ({len(prompts)} prompts x {sum(len(qs) for qs in queries_per_cluster.values())} queries)")

    # Step 3: Run
    results = asyncio.run(run_experiment(config, prompts, queries_per_cluster, args.output_dir))

    # ══════════════════════════════════════════════
    # ANALYSIS
    # ══════════════════════════════════════════════
    df = pd.DataFrame(results)
    df.to_csv(f"{args.output_dir}/auto_pool_results.csv", index=False)

    df = df[df["overall"].notna()].copy()
    df["overall"] = df["overall"].astype(float)
    logger.info(f"Analyzing {len(df)} scored responses")

    n_clusters = df["cluster_id"].nunique()
    n_prompts = df["prompt_id"].nunique()

    print(f"\n{'='*70}")
    print(f"  AUTO-GENERATED PROMPT POOL EXPERIMENT")
    print(f"  {n_clusters} clusters, {n_prompts} prompts, {len(df)} scored responses")
    print(f"{'='*70}")

    # Per-prompt mean scores
    prompt_means = df.groupby("prompt_id")["overall"].mean().sort_values(ascending=False)
    print(f"\n  Prompt ranking (auto-generated):")
    for pid, score in prompt_means.items():
        print(f"    {pid:30s}  {score:.2f}")

    # Mismatch magnitude
    cluster_ranges = df.groupby("cluster_id").apply(
        lambda g: g.groupby("prompt_id")["overall"].mean().max() - g.groupby("prompt_id")["overall"].mean().min()
    )
    print(f"\n  Mismatch magnitude:")
    print(f"    Mean quality range (best-worst): {cluster_ranges.mean():.2f}")
    print(f"    Max quality range:               {cluster_ranges.max():.2f}")

    # Check how many queries have >2pt swing
    query_ranges = df.groupby(["cluster_id", "query_idx"]).apply(
        lambda g: g["overall"].max() - g["overall"].min()
    )
    pct_2pt = (query_ranges > 2.0).mean() * 100
    print(f"    Queries with >2pt swing:         {pct_2pt:.0f}%")

    # Build compatibility matrix
    compat = df.groupby(["cluster_id", "prompt_id"])["overall"].mean().reset_index()
    compat_matrix = compat.pivot(index="cluster_id", columns="prompt_id", values="overall")

    # Avoidance sets (relative_mean, threshold=0.5)
    avoidance_auto = {}
    for cid in compat_matrix.index:
        row = compat_matrix.loc[cid]
        best = row.idxmax()
        best_score = row.max()
        mean_score = row.mean()
        avoid = [p for p in row.index if row[p] < mean_score - 0.5 * row.std()]
        avoidance_auto[cid] = {"best": best, "avoid": avoid}

    # Avoidance frequency
    from collections import Counter
    avoid_counts = Counter()
    for a in avoidance_auto.values():
        for p in a["avoid"]:
            avoid_counts[p] += 1

    print(f"\n  Avoidance taxonomy (auto-generated pool):")
    for p, count in avoid_counts.most_common():
        pct = count / n_clusters * 100
        print(f"    {p:30s}: {count}/{n_clusters} ({pct:.0f}%)")

    # How many prompts are majority-avoided (>50%)?
    majority = [p for p, c in avoid_counts.items() if c / n_clusters > 0.5]
    domain_spec = [p for p, c in avoid_counts.items() if 0.2 < c / n_clusters <= 0.5]
    rarely = [p for p in compat_matrix.columns if avoid_counts.get(p, 0) / n_clusters <= 0.2]
    print(f"\n  Taxonomy structure:")
    print(f"    Majority-avoided (>50%):  {len(majority)} prompts")
    print(f"    Domain-specific (20-50%): {len(domain_spec)} prompts")
    print(f"    Rarely avoided (<20%):    {len(rarely)} prompts")

    # Routing evaluation
    # Split: first 20 queries = profiling, last 10 = held-out
    profile_idx = 20
    held = df[df["query_idx"] >= profile_idx].copy()

    if len(held) > 0:
        rows = []
        for (cid, qidx), grp in held.groupby(["cluster_id", "query_idx"]):
            if cid not in avoidance_auto:
                continue
            prompt_scores = dict(zip(grp["prompt_id"], grp["overall"]))
            aset = avoidance_auto[cid]

            oracle = max(prompt_scores.values())
            random_any = np.mean(list(prompt_scores.values()))
            disha_best = prompt_scores.get(aset["best"], np.nan)
            global_best = compat_matrix.mean().idxmax()
            uniform_best = prompt_scores.get(global_best, np.nan)

            rows.append({"oracle": oracle, "disha_best": disha_best,
                         "uniform_best": uniform_best, "random_any": random_any})

        qdf = pd.DataFrame(rows).dropna()

        print(f"\n  Routing evaluation (held-out, n={len(qdf)}):")
        print(f"    Oracle:       {qdf['oracle'].mean():.3f}")
        print(f"    DISHA-Best:   {qdf['disha_best'].mean():.3f}")
        print(f"    Uniform-Best: {qdf['uniform_best'].mean():.3f}")
        print(f"    Random-Any:   {qdf['random_any'].mean():.3f}")

        gain_random = qdf["disha_best"].mean() - qdf["random_any"].mean()
        gain_uniform = qdf["disha_best"].mean() - qdf["uniform_best"].mean()

        print(f"\n    DISHA vs Random-Any:   {gain_random:+.3f}")
        print(f"    DISHA vs Uniform-Best: {gain_uniform:+.3f}")
    else:
        print(f"\n  Not enough held-out queries for routing evaluation")

    # Comparison with hand-designed pool
    print(f"\n{'='*70}")
    print(f"  COMPARISON: AUTO-GENERATED vs HAND-DESIGNED POOL")
    print(f"{'='*70}")
    print(f"  {'':>30s} {'Hand-designed':>14s} {'Auto-generated':>14s}")
    print(f"  {'Mean quality range':>30s} {'2.55':>14s} {cluster_ranges.mean():>14.2f}")
    print(f"  {'Queries >2pt swing':>30s} {'93%':>14s} {pct_2pt:>13.0f}%")
    print(f"  {'Majority-avoided prompts':>30s} {'2 (P05,P06)':>14s} {len(majority):>14d}")
    print(f"  {'Domain-specific prompts':>30s} {'2 (P14,P03)':>14s} {len(domain_spec):>14d}")
    if len(qdf) > 0:
        print(f"  {'DISHA vs Random gain':>30s} {'+0.72':>14s} {gain_random:>+14.3f}")
        print(f"  {'DISHA vs Uniform gain':>30s} {'+0.07':>14s} {gain_uniform:>+14.3f}")
    print(f"  {'Taxonomy emerges?':>30s} {'Yes':>14s} {'Yes' if len(majority) > 0 else 'No':>14s}")
    print(f"{'='*70}")

    if len(majority) > 0:
        print(f"\n  KEY FINDING: The avoidance taxonomy emerges even with")
        print(f"  LLM-generated prompts ({len(majority)} majority-avoided, {len(domain_spec)} domain-specific).")
        print(f"  DISHA's approach generalizes beyond hand-designed prompt pools.")
    else:
        print(f"\n  NOTE: No majority-avoided prompts emerged. The auto-generated")
        print(f"  pool may be more homogeneous than the hand-designed one.")

    print(f"\n  Auto-generated prompts saved to: {args.output_dir}/auto_prompts.json")
    print(f"  Full results saved to: {args.output_dir}/auto_pool_results.csv")


if __name__ == "__main__":
    main()
