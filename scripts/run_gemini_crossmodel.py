#!/usr/bin/env python3
"""
run_gemini_crossmodel.py — Cross-model validation with Gemini 2.5 Flash.

Generates responses with Gemini 2.5 Flash on 51 ShareGPT clusters,
then tests whether DISHA's avoidance taxonomy and routing gains transfer
across model families (Meta Llama → Google Gemini).

Usage:
    export GOOGLE_API_KEY="..."
    export OPENAI_API_KEY="..."   # for judging with GPT-4o-mini
    python3 run_gemini_crossmodel.py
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

GEMINI_MODEL = "gemini-2.5-flash"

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


async def generate_gemini(client, sem, system_prompt, query):
    """Generate with Gemini via Google's OpenAI-compatible endpoint."""
    async with sem:
        for attempt in range(3):
            try:
                resp = await client.chat.completions.create(
                    model=GEMINI_MODEL,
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
                    logger.warning(f"Gemini error: {e}")
                    return f"[ERROR] {e}"
                await asyncio.sleep(2 ** (attempt + 1))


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


async def run_experiment(queries_per_cluster, output_dir):
    google_key = os.environ.get("GOOGLE_API_KEY")
    openai_key = os.environ.get("OPENAI_API_KEY")

    gen_client = AsyncOpenAI(
        api_key=google_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    )
    judge_client = AsyncOpenAI(api_key=openai_key)

    gen_sem = asyncio.Semaphore(15)
    judge_sem = asyncio.Semaphore(20)

    # Check for checkpoint
    checkpoint_path = f"{output_dir}/gemini_responses.jsonl"
    existing = {}
    if Path(checkpoint_path).exists():
        with open(checkpoint_path) as f:
            for line in f:
                r = json.loads(line.strip())
                key = (r["cluster_id"], r["query_idx"], r["prompt_id"])
                existing[key] = r
        logger.info(f"Loaded {len(existing)} existing responses from checkpoint")

    # Build task list
    tasks, metas = [], []
    for cid, cqs in queries_per_cluster.items():
        for qi, query in cqs:
            for p in PROMPTS:
                key = (cid, qi, p["id"])
                if key in existing:
                    continue
                tasks.append(generate_gemini(gen_client, gen_sem, p["system_prompt"], query))
                metas.append({"cluster_id": cid, "query_idx": qi, "prompt_id": p["id"], "user_query": query})

    if tasks:
        logger.info(f"Generating {len(tasks)} new responses ({len(existing)} cached)...")

        # Process in batches for incremental saving
        batch_size = 500
        for i in range(0, len(tasks), batch_size):
            batch_tasks = tasks[i:i + batch_size]
            batch_metas = metas[i:i + batch_size]
            responses = await asyncio.gather(*batch_tasks)

            with open(checkpoint_path, "a") as f:
                for meta, resp in zip(batch_metas, responses):
                    result = {**meta, "response_text": resp}
                    existing[(meta["cluster_id"], meta["query_idx"], meta["prompt_id"])] = result
                    f.write(json.dumps(result) + "\n")

            done = len(existing)
            total = done + len(tasks) - (i + len(batch_tasks))
            logger.info(f"  Batch {i // batch_size + 1}: {done} done, {len(tasks) - i - len(batch_tasks)} remaining")

    results = list(existing.values())
    logger.info(f"Total responses: {len(results)}")

    # Judge
    logger.info("Judging with GPT-4o-mini...")
    judge_tasks = [judge_one(judge_client, judge_sem, r["user_query"], r["response_text"]) for r in results]
    scores = await asyncio.gather(*judge_tasks)
    for r, s in zip(results, scores):
        r["overall"] = s

    return results


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/full_experiment.yaml")
    parser.add_argument("--output-dir", default="outputs_full/gemini_crossmodel")
    parser.add_argument("--n-clusters", type=int, default=51)
    parser.add_argument("--n-queries", type=int, default=50)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # Load ALL clusters from main experiment (use all 51)
    with open("outputs_full/mismatch_clean/avoidance_sets.json") as f:
        avoidance_llama = json.load(f)

    selected = list(avoidance_llama.keys())[:args.n_clusters]
    logger.info(f"Using {len(selected)} clusters")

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

    np.random.seed(99)  # Different seed from main experiment
    queries_per_cluster = {}
    for cid in selected:
        convs = conversations.get(cid, [])
        np.random.shuffle(convs)
        n_avail = min(len(convs), args.n_queries)
        queries_per_cluster[cid] = [(i, q["prompt"]) for i, q in enumerate(convs[:n_avail])]

    total = sum(len(qs) for qs in queries_per_cluster.values()) * len(PROMPTS)
    n_actual_clusters = len(queries_per_cluster)
    logger.info(f"Total generations: {total} ({n_actual_clusters} clusters × {args.n_queries} queries × {len(PROMPTS)} prompts)")

    # Run
    results = asyncio.run(run_experiment(queries_per_cluster, args.output_dir))

    # ══════════════════════════════════════════════
    # Analysis
    # ══════════════════════════════════════════════
    df = pd.DataFrame(results)
    df.to_csv(f"{args.output_dir}/gemini_results.csv", index=False)

    df = df[df["overall"].notna()].copy()
    df["overall"] = df["overall"].astype(float)

    nc = df["cluster_id"].nunique()
    print(f"\n{'='*70}")
    print(f"  GEMINI 2.5 FLASH CROSS-MODEL VALIDATION")
    print(f"  {nc} clusters, {len(df)} scored responses")
    print(f"{'='*70}")

    # Compatibility matrix (35 profile + 15 held-out, matching LMSYS)
    profile = df[df["query_idx"] < 35]
    held = df[df["query_idx"] >= 35]

    compat = profile.groupby(["cluster_id", "prompt_id"])["overall"].mean().reset_index()
    compat_matrix = compat.pivot(index="cluster_id", columns="prompt_id", values="overall")

    # Per-prompt means
    prompt_means = compat_matrix.mean().sort_values(ascending=False)
    print(f"\n  Prompt ranking:")
    for pid, score in prompt_means.items():
        print(f"    {pid:35s}: {score:.2f}")

    # Mismatch
    cluster_ranges = compat_matrix.apply(lambda row: row.max() - row.min(), axis=1)
    print(f"\n  Mean quality range: {cluster_ranges.mean():.2f}")
    print(f"  Max quality range:  {cluster_ranges.max():.2f}")

    # Queries with >2pt swing
    query_ranges = df.groupby(["cluster_id", "query_idx"]).apply(
        lambda g: g["overall"].max() - g["overall"].min(),
        include_groups=False,
    )
    pct_2pt = (query_ranges > 2.0).mean() * 100
    print(f"  Queries with >2pt swing: {pct_2pt:.0f}%")

    # Avoidance taxonomy
    from collections import Counter
    avoid_counts = Counter()
    avoidance_gemini = {}
    for cid in compat_matrix.index:
        row = compat_matrix.loc[cid]
        best = row.idxmax()
        mean_s = row.mean()
        std_s = row.std()
        avoid = [p for p in row.index if row[p] < mean_s - 0.5 * std_s]
        avoidance_gemini[cid] = {"best": best, "avoid": avoid}
        for p in avoid:
            avoid_counts[p] += 1

    ngc = len(avoidance_gemini)
    print(f"\n  Avoidance taxonomy ({ngc} clusters):")
    for p, c in avoid_counts.most_common():
        pct = c / ngc * 100
        cat = "MAJ" if pct > 50 else ("DOM" if pct > 20 else "RARE")
        print(f"    {p:35s}: {c}/{ngc} ({pct:.0f}%) [{cat}]")

    # Classify
    majority = {p for p, c in avoid_counts.items() if c / ngc > 0.5}
    domain = {p for p, c in avoid_counts.items() if 0.2 < c / ngc <= 0.5}
    print(f"\n  Majority-avoided: {majority}")
    print(f"  Domain-specific:  {domain}")

    # Routing evaluation
    if len(held) > 0:
        global_best = compat_matrix.mean().idxmax()
        rows = []
        for (cid, qidx), grp in held.groupby(["cluster_id", "query_idx"]):
            if cid not in avoidance_gemini:
                continue
            ps = dict(zip(grp["prompt_id"], grp["overall"]))
            if not ps:
                continue
            rows.append({
                "oracle": max(ps.values()),
                "disha": ps.get(avoidance_gemini[cid]["best"], np.nan),
                "uniform": ps.get(global_best, np.nan),
                "random": np.mean(list(ps.values())),
            })
        qdf = pd.DataFrame(rows).dropna()

        g_rand = qdf["disha"].mean() - qdf["random"].mean()
        g_unif = qdf["disha"].mean() - qdf["uniform"].mean()

        # Bootstrap CIs
        boot_rand, boot_unif = [], []
        for _ in range(10000):
            s = qdf.sample(n=len(qdf), replace=True)
            boot_rand.append(s["disha"].mean() - s["random"].mean())
            boot_unif.append(s["disha"].mean() - s["uniform"].mean())
        ci_rand = np.percentile(boot_rand, [2.5, 97.5])
        ci_unif = np.percentile(boot_unif, [2.5, 97.5])

        print(f"\n  Routing (n={len(qdf)} held-out):")
        print(f"    Oracle:       {qdf['oracle'].mean():.3f}")
        print(f"    DISHA-Best:   {qdf['disha'].mean():.3f}")
        print(f"    Uniform-Best: {qdf['uniform'].mean():.3f}")
        print(f"    Random-Any:   {qdf['random'].mean():.3f}")
        print(f"\n    DISHA vs Random:  {g_rand:+.3f} [{ci_rand[0]:+.3f}, {ci_rand[1]:+.3f}]")
        print(f"    DISHA vs Uniform: {g_unif:+.3f} [{ci_unif[0]:+.3f}, {ci_unif[1]:+.3f}]")
        print(f"    CI excludes zero? Random: {'YES' if ci_rand[0] > 0 else 'NO'}  Uniform: {'YES' if ci_unif[0] > 0 else 'NO'}")

        # Stratified by quartile
        qdf["q_random"] = pd.qcut(qdf["random"], 4, labels=["Q1", "Q2", "Q3", "Q4"])
        print(f"\n  Stratified gains:")
        for q in ["Q1", "Q2", "Q3", "Q4"]:
            sub = qdf[qdf["q_random"] == q]
            if len(sub) > 0:
                g = sub["disha"].mean() - sub["random"].mean()
                print(f"    {q}: {g:+.3f} (n={len(sub)})")

    # ══════════════════════════════════════════════
    # Cross-model comparison with Llama
    # ══════════════════════════════════════════════
    print(f"\n{'='*70}")
    print(f"  CROSS-MODEL: Llama-3.3-70B vs Gemini 2.5 Flash")
    print(f"{'='*70}")

    both = set(avoidance_gemini.keys()) & set(avoidance_llama.keys())
    if both:
        # Per-prompt avoidance frequency comparison
        all_pids = sorted(set(p["id"] for p in PROMPTS))
        print(f"\n  Avoidance frequency ({len(both)} shared clusters):")
        print(f"  {'Prompt':>35s}  {'Llama':>8s}  {'Gemini':>8s}  {'Diff':>8s}")
        for pid in all_pids:
            llama_pct = sum(1 for c in both if pid in avoidance_llama[c].get("avoid", [])) / len(both) * 100
            gemini_pct = sum(1 for c in both if pid in avoidance_gemini[c].get("avoid", [])) / len(both) * 100
            diff = gemini_pct - llama_pct
            print(f"  {pid:>35s}  {llama_pct:>7.0f}%  {gemini_pct:>7.0f}%  {diff:>+7.0f}%")

        # Rank correlation
        from scipy.stats import kendalltau
        llama_compat = pd.read_csv("outputs_full/mismatch_clean/compatibility_matrix.csv", index_col=0)
        llama_compat.index = llama_compat.index.astype(str)

        taus = []
        for cid in both:
            if cid in llama_compat.index and cid in compat_matrix.index:
                llama_rank = llama_compat.loc[cid].rank()
                gemini_rank = compat_matrix.loc[cid].rank()
                common = sorted(set(llama_rank.index) & set(gemini_rank.index))
                if len(common) >= 5:
                    tau, p = kendalltau(llama_rank[common], gemini_rank[common])
                    taus.append(tau)

        if taus:
            print(f"\n  Kendall's τ (prompt ranking per cluster): {np.mean(taus):.3f} ± {np.std(taus):.3f}")
            print(f"  Positive τ clusters: {sum(1 for t in taus if t > 0)}/{len(taus)} ({sum(1 for t in taus if t > 0)/len(taus)*100:.0f}%)")

        # P05 avoidance agreement
        p05_agree = sum(
            1 for c in both
            if ("P05_socratic_guide" in avoidance_gemini[c]["avoid"]) ==
               ("P05_socratic_guide" in avoidance_llama[c].get("avoid", []))
        )
        p06_agree = sum(
            1 for c in both
            if ("P06_creative_writer" in avoidance_gemini[c]["avoid"]) ==
               ("P06_creative_writer" in avoidance_llama[c].get("avoid", []))
        )
        best_agree = sum(
            1 for c in both
            if avoidance_gemini[c]["best"] == avoidance_llama[c].get("best", "")
        )
        print(f"\n  Per-prompt avoidance agreement:")
        print(f"    P05 (Socratic):   {p05_agree}/{len(both)} ({p05_agree / len(both) * 100:.0f}%)")
        print(f"    P06 (Creative):   {p06_agree}/{len(both)} ({p06_agree / len(both) * 100:.0f}%)")
        print(f"    Best-prompt:      {best_agree}/{len(both)} ({best_agree / len(both) * 100:.0f}%)")

    # Summary table for paper
    print(f"\n{'='*70}")
    print(f"  PAPER TABLE (3-column Table 7):")
    print(f"{'='*70}")
    print(f"  {'Metric':>25s}  {'ShareGPT':>12s}  {'LMSYS':>12s}  {'Gemini':>12s}")
    print(f"  {'':>25s}  {'(Llama)':>12s}  {'(Llama)':>12s}  {'(Gemini)':>12s}")
    print(f"  {'Clusters':>25s}  {'51':>12s}  {'50':>12s}  {ngc:>12d}")
    print(f"  {'Quality range':>25s}  {'2.55':>12s}  {'2.94':>12s}  {cluster_ranges.mean():>12.2f}")
    print(f"  {'Pct >2pt swing':>25s}  {'93%':>12s}  {'---':>12s}  {pct_2pt:>11.0f}%")
    if len(qdf) > 0:
        print(f"  {'DISHA-Best':>25s}  {'8.22':>12s}  {'8.24':>12s}  {qdf['disha'].mean():>12.2f}")
        print(f"  {'Random-Any':>25s}  {'7.50':>12s}  {'7.46':>12s}  {qdf['random'].mean():>12.2f}")
        print(f"  {'Gain [CI]':>25s}  {'+0.72':>12s}  {'+0.78':>12s}  {g_rand:>+12.2f}")
    p05_pct = avoid_counts.get("P05_socratic_guide", 0) / ngc * 100
    p06_pct = avoid_counts.get("P06_creative_writer", 0) / ngc * 100
    p14_pct = avoid_counts.get("P14_code_only", 0) / ngc * 100
    print(f"  {'P05 avoided':>25s}  {'88%':>12s}  {'98%':>12s}  {p05_pct:>11.0f}%")
    print(f"  {'P06 avoided':>25s}  {'80%':>12s}  {'92%':>12s}  {p06_pct:>11.0f}%")
    print(f"  {'P14 avoided':>25s}  {'62%':>12s}  {'84%':>12s}  {p14_pct:>11.0f}%")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
