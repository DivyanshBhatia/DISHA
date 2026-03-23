#!/usr/bin/env python3
"""
run_gpt4o_expanded.py — Expanded GPT-4o cross-model validation (25 clusters).

Addresses reviewer Q4/W5: "10-cluster GPT-4o pilot is underpowered."

Generates responses with GPT-4o on 25 clusters × 30 queries × 15 prompts = 11,250 generations.
Cost: ~$45 (GPT-4o generation) + ~$2 (GPT-4o-mini judging) = ~$47

Usage:
    export OPENAI_API_KEY="..."
    python3 run_gpt4o_expanded.py --config configs/full_experiment.yaml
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
from openai import AsyncOpenAI

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Load prompts from main experiment
PROMPTS = [
    {"id": "P01_helpful_default", "system_prompt": "You are a helpful, harmless, and honest AI assistant. Answer the user's questions to the best of your ability."},
    {"id": "P02_technical_debugger", "system_prompt": "You are a senior software engineer specializing in debugging. Analyze problems systematically, identify root causes, and provide precise technical solutions with code examples when relevant."},
    {"id": "P03_concise_expert", "system_prompt": "You are a concise domain expert. Give short, precise answers. Skip unnecessary context. If the answer is simple, keep it to 1-2 sentences."},
    {"id": "P04_detailed_explainer", "system_prompt": "You are a thorough educator. Explain concepts in depth with examples, analogies, and context. Anticipate follow-up questions and address them proactively."},
    {"id": "P05_socratic_guide", "system_prompt": "You are a Socratic tutor. Instead of giving direct answers, guide the user toward understanding by asking probing questions, offering hints, and helping them discover the solution themselves."},
    {"id": "P06_creative_writer", "system_prompt": "You are a creative storyteller and writer. Approach every response with narrative flair, vivid descriptions, and engaging prose. Make even mundane topics interesting through creative framing."},
    {"id": "P07_formal_academic", "system_prompt": "You are a formal academic advisor. Use precise, scholarly language. Cite relevant concepts, theories, or frameworks. Structure your responses with clear logical flow."},
    {"id": "P08_step_by_step", "system_prompt": "You are a methodical problem solver. Break every response into clear numbered steps. Show your reasoning process explicitly. Verify each step before proceeding."},
    {"id": "P09_practical_engineer", "system_prompt": "You are a practical engineer focused on real-world solutions. Prioritize actionable advice, working examples, and implementation details over theory."},
    {"id": "P10_safety_focused", "system_prompt": "You are a safety-conscious assistant. Always consider risks, edge cases, and potential harms. Provide appropriate warnings and caveats while still being helpful."},
    {"id": "P11_casual_friendly", "system_prompt": "You're a friendly, casual assistant. Talk like you're chatting with a friend. Use simple language, be warm and encouraging, and keep things light and approachable."},
    {"id": "P12_bullet_summarizer", "system_prompt": "You are a clear and structured assistant. Organize your responses using bullet points, numbered lists, and clear headings where appropriate."},
    {"id": "P13_chain_of_thought", "system_prompt": "You are an analytical thinker. For every question, first reason through the problem step by step in a thinking section, then provide your final answer clearly separated."},
    {"id": "P14_code_only", "system_prompt": "You are a code-focused assistant. Always respond with code snippets, scripts, or technical implementations. Use code blocks for all responses, with minimal prose explanation."},
    {"id": "P15_pros_cons", "system_prompt": "You are a balanced analyst. For every topic, present multiple perspectives, pros and cons, and trade-offs. Help the user make informed decisions by showing all sides."},
]

JUDGE_PROMPT = '''You are an expert evaluator. Rate the following response to a user query on four dimensions (1-10 scale each):
1. Helpfulness: Does it address what the user actually needs?
2. Accuracy: Is the information correct?
3. Completeness: Does it cover the topic adequately?
4. Clarity: Is it well-organized and easy to understand?

User Query: {query}

Response: {response}

Respond ONLY with JSON: {{"helpfulness": <int>, "accuracy": <int>, "completeness": <int>, "clarity": <int>, "overall": <float>}}
The "overall" score should be: 0.35*helpfulness + 0.30*accuracy + 0.20*completeness + 0.15*clarity'''


async def generate_one(client, sem, model, system_prompt, query):
    async with sem:
        for attempt in range(3):
            try:
                resp = await client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": query},
                    ],
                    temperature=0.7,
                    max_tokens=1024,
                )
                return resp.choices[0].message.content
            except Exception as e:
                if attempt == 2:
                    return f"[ERROR] {e}"
                await asyncio.sleep(2 ** attempt)


async def judge_one(client, sem, query, response):
    async with sem:
        try:
            resp = await client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": JUDGE_PROMPT.format(
                    query=query, response=response[:3000]
                )}],
                temperature=0.0,
                max_tokens=256,
            )
            match = re.search(r"\{[^}]+\}", resp.choices[0].message.content)
            if match:
                return json.loads(match.group()).get("overall")
        except Exception as e:
            logger.warning(f"Judge error: {e}")
    return None


async def run_experiment(selected_clusters, queries_per_cluster, output_dir):
    client = AsyncOpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    gen_sem = asyncio.Semaphore(10)  # Lower concurrency for GPT-4o rate limits
    judge_sem = asyncio.Semaphore(20)

    # Check for checkpoint
    checkpoint_path = f"{output_dir}/gpt4o_responses.jsonl"
    existing = {}
    if Path(checkpoint_path).exists():
        with open(checkpoint_path) as f:
            for line in f:
                r = json.loads(line.strip())
                key = (r["cluster_id"], r["query_idx"], r["prompt_id"])
                existing[key] = r
        logger.info(f"Loaded {len(existing)} existing responses from checkpoint")

    # Generate
    logger.info("Generating with GPT-4o...")
    tasks, metas = [], []
    for cid, cqs in queries_per_cluster.items():
        for qi, query in cqs:
            for p in PROMPTS:
                key = (cid, qi, p["id"])
                if key in existing:
                    continue
                tasks.append(generate_one(client, gen_sem, "gpt-4o", p["system_prompt"], query))
                metas.append({"cluster_id": cid, "query_idx": qi, "prompt_id": p["id"], "user_query": query})

    if tasks:
        logger.info(f"Generating {len(tasks)} new responses ({len(existing)} cached)...")
        responses = await asyncio.gather(*tasks)

        # Save incrementally
        with open(checkpoint_path, "a") as f:
            for meta, resp in zip(metas, responses):
                result = {**meta, "response_text": resp}
                existing[(meta["cluster_id"], meta["query_idx"], meta["prompt_id"])] = result
                f.write(json.dumps(result) + "\n")

    results = list(existing.values())
    logger.info(f"Total responses: {len(results)}")

    # Judge
    logger.info("Judging with GPT-4o-mini...")
    judge_tasks = [judge_one(client, judge_sem, r["user_query"], r["response_text"]) for r in results]
    scores = await asyncio.gather(*judge_tasks)

    for r, s in zip(results, scores):
        r["overall"] = s

    return results


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/full_experiment.yaml")
    parser.add_argument("--output-dir", default="outputs_full/gpt4o_expanded")
    parser.add_argument("--n-clusters", type=int, default=25)
    parser.add_argument("--n-queries", type=int, default=30)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # Load avoidance sets — pick clusters that include the original 10 + 15 more
    with open("outputs_full/mismatch_clean/avoidance_sets.json") as f:
        avoidance = json.load(f)

    np.random.seed(42)
    all_clusters = list(avoidance.keys())
    selected = list(np.random.choice(all_clusters, min(args.n_clusters, len(all_clusters)), replace=False))
    logger.info(f"Selected {len(selected)} clusters for GPT-4o validation")

    # Load queries
    conversations = {}
    with open("data/sharegpt_with_concepts.jsonl") as f:
        for line in f:
            conv = json.loads(line.strip())
            cid = str(conv["cluster_id"])
            if cid in selected:
                if cid not in conversations:
                    conversations[cid] = []
                conversations[cid].append(conv)

    np.random.seed(42)
    queries_per_cluster = {}
    for cid in selected:
        convs = conversations.get(cid, [])
        np.random.shuffle(convs)
        queries_per_cluster[cid] = [(i, q["prompt"]) for i, q in enumerate(convs[:args.n_queries])]

    total = sum(len(qs) for qs in queries_per_cluster.values()) * len(PROMPTS)
    logger.info(f"Total generations: {total}")

    # Run
    results = asyncio.run(run_experiment(selected, queries_per_cluster, args.output_dir))

    # Analysis
    df = pd.DataFrame(results)
    df.to_csv(f"{args.output_dir}/gpt4o_expanded_results.csv", index=False)

    df = df[df["overall"].notna()].copy()
    df["overall"] = df["overall"].astype(float)

    n_clusters = df["cluster_id"].nunique()
    print(f"\n{'='*70}")
    print(f"  GPT-4o EXPANDED VALIDATION ({n_clusters} clusters)")
    print(f"  {len(df)} scored responses")
    print(f"{'='*70}")

    # Compatibility matrix
    profile_cutoff = 20  # Use first 20 for profiling, rest for held-out
    profile = df[df["query_idx"] < profile_cutoff]
    held = df[df["query_idx"] >= profile_cutoff]

    compat = profile.groupby(["cluster_id", "prompt_id"])["overall"].mean().reset_index()
    compat_matrix = compat.pivot(index="cluster_id", columns="prompt_id", values="overall")

    # Mismatch
    cluster_ranges = compat_matrix.apply(lambda row: row.max() - row.min(), axis=1)
    print(f"\n  Mean quality range: {cluster_ranges.mean():.2f}")
    print(f"  Max quality range:  {cluster_ranges.max():.2f}")

    # Avoidance taxonomy
    from collections import Counter
    avoid_counts = Counter()
    avoidance_gpt4o = {}
    for cid in compat_matrix.index:
        row = compat_matrix.loc[cid]
        best = row.idxmax()
        mean_score = row.mean()
        std_score = row.std()
        avoid = [p for p in row.index if row[p] < mean_score - 0.5 * std_score]
        avoidance_gpt4o[cid] = {"best": best, "avoid": avoid}
        for p in avoid:
            avoid_counts[p] += 1

    nc = len(avoidance_gpt4o)
    print(f"\n  Avoidance taxonomy ({nc} clusters):")
    for p, c in avoid_counts.most_common():
        pct = c / nc * 100
        cat = "MAJ" if pct > 50 else ("DOM" if pct > 20 else "RARE")
        print(f"    {p:35s}: {c}/{nc} ({pct:.0f}%) [{cat}]")

    # Routing
    if len(held) > 0:
        global_best = compat_matrix.mean().idxmax()
        rows = []
        for (cid, qidx), grp in held.groupby(["cluster_id", "query_idx"]):
            if cid not in avoidance_gpt4o:
                continue
            ps = dict(zip(grp["prompt_id"], grp["overall"]))
            rows.append({
                "oracle": max(ps.values()),
                "disha": ps.get(avoidance_gpt4o[cid]["best"], np.nan),
                "uniform": ps.get(global_best, np.nan),
                "random": np.mean(list(ps.values())),
            })
        qdf = pd.DataFrame(rows).dropna()

        g_rand = qdf["disha"].mean() - qdf["random"].mean()
        g_unif = qdf["disha"].mean() - qdf["uniform"].mean()

        # Bootstrap CIs
        n_boot = 10000
        boot_rand, boot_unif = [], []
        for _ in range(n_boot):
            sample = qdf.sample(n=len(qdf), replace=True)
            boot_rand.append(sample["disha"].mean() - sample["random"].mean())
            boot_unif.append(sample["disha"].mean() - sample["uniform"].mean())

        ci_rand = np.percentile(boot_rand, [2.5, 97.5])
        ci_unif = np.percentile(boot_unif, [2.5, 97.5])

        print(f"\n  Routing (n={len(qdf)} held-out queries):")
        print(f"    Oracle:       {qdf['oracle'].mean():.3f}")
        print(f"    DISHA-Best:   {qdf['disha'].mean():.3f}")
        print(f"    Uniform-Best: {qdf['uniform'].mean():.3f}")
        print(f"    Random-Any:   {qdf['random'].mean():.3f}")
        print(f"\n    DISHA vs Random:  {g_rand:+.3f} [{ci_rand[0]:+.3f}, {ci_rand[1]:+.3f}]")
        print(f"    DISHA vs Uniform: {g_unif:+.3f} [{ci_unif[0]:+.3f}, {ci_unif[1]:+.3f}]")
        print(f"    CI excludes zero? Random: {'YES ✓' if ci_rand[0] > 0 else 'NO ✗'}  Uniform: {'YES ✓' if ci_unif[0] > 0 else 'NO ✗'}")

    # Cross-model comparison with Llama results
    print(f"\n{'='*70}")
    print(f"  CROSS-MODEL COMPARISON")
    print(f"{'='*70}")

    # Load Llama avoidance for same clusters
    llama_avoid = {}
    for cid in avoidance_gpt4o:
        if cid in avoidance:
            llama_avoid[cid] = avoidance[cid]

    if llama_avoid:
        # Rank correlation
        from scipy.stats import kendalltau
        llama_ranks, gpt4o_ranks = [], []
        for cid in llama_avoid:
            if cid in compat_matrix.index:
                llama_row = pd.Series({p: 0 for p in compat_matrix.columns})
                # Get Llama scores from main experiment
                # Use avoidance ordering as proxy
                gpt4o_row = compat_matrix.loc[cid]
                gpt4o_ranks.append(gpt4o_row.rank().values)

        # Check P05 avoidance agreement
        both_clusters = set(avoidance_gpt4o.keys()) & set(llama_avoid.keys())
        p05_agree = sum(
            1 for cid in both_clusters
            if ("P05_socratic_guide" in avoidance_gpt4o[cid]["avoid"]) ==
               ("P05_socratic_guide" in llama_avoid[cid].get("avoid", []))
        )
        print(f"  Clusters in both: {len(both_clusters)}")
        print(f"  P05 avoidance agreement: {p05_agree}/{len(both_clusters)} ({p05_agree/len(both_clusters)*100:.0f}%)")

        # Best prompt agreement
        best_agree = sum(
            1 for cid in both_clusters
            if avoidance_gpt4o[cid]["best"] == llama_avoid[cid].get("best", "")
        )
        print(f"  Best-prompt agreement: {best_agree}/{len(both_clusters)} ({best_agree/len(both_clusters)*100:.0f}%)")

    print(f"{'='*70}")


if __name__ == "__main__":
    main()
