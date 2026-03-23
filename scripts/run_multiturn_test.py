#!/usr/bin/env python3
"""
run_multiturn_test.py — Test DISHA on multi-turn follow-up queries.

Addresses reviewer W5: "Does cluster assignment degrade gracefully 
for queries that are borderline context-dependent?"

Approach:
1. Take multi-turn queries that were FILTERED in the main experiment
2. Run them through DISHA anyway (concept extraction → cluster match → route)
3. Compare routing quality with standalone queries from the same clusters
4. Measure: how much does DISHA lose on context-dependent queries?

Usage:
    export TOGETHER_API_KEY="..." && export OPENAI_API_KEY="..."
    python3 run_multiturn_test.py --config configs/full_experiment.yaml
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

PROMPTS = [
    {"id": "P01_helpful_default", "system_prompt": "You are a helpful, harmless, and honest AI assistant. Answer the user's questions to the best of your ability."},
    {"id": "P02_technical_debugger", "system_prompt": "You are a senior software engineer specializing in debugging. Analyze problems systematically, identify root causes, and provide precise technical solutions with code examples when relevant."},
    {"id": "P03_concise_expert", "system_prompt": "You are a concise domain expert. Give short, precise answers. Skip unnecessary context. If the answer is simple, keep it to 1-2 sentences."},
    {"id": "P05_socratic_guide", "system_prompt": "You are a Socratic tutor. Instead of giving direct answers, guide the user toward understanding by asking probing questions, offering hints, and helping them discover the solution themselves."},
    {"id": "P06_creative_writer", "system_prompt": "You are a creative storyteller and writer. Approach every response with narrative flair, vivid descriptions, and engaging prose. Make even mundane topics interesting through creative framing."},
    {"id": "P09_practical_engineer", "system_prompt": "You are a practical engineer focused on real-world solutions. Prioritize actionable advice, working examples, and implementation details over theory."},
    {"id": "P12_bullet_summarizer", "system_prompt": "You are a clear and structured assistant. Organize your responses using bullet points, numbered lists, and clear headings where appropriate."},
    {"id": "P14_code_only", "system_prompt": "You are a code-focused assistant. Always respond with code snippets, scripts, or technical implementations. Use code blocks for all responses, with minimal prose explanation."},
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


def is_multiturn(query):
    """Check if a query looks like a multi-turn follow-up."""
    q = query.strip().lower()
    # Short queries starting with pronouns/continuations
    if len(q) < 20 and any(q.startswith(p) for p in 
        ['it ', 'its ', 'that ', 'this ', 'they ', 'he ', 'she ', 'can you ',
         'what about', 'how about', 'and ', 'but ', 'also ', 'ok ', 'yes ',
         'no ', 'thanks', 'thank you', 'great', 'good', 'nice']):
        return True
    # Very short queries
    if len(q) < 10:
        return True
    return False


def is_standalone(query):
    """Check if a query is clearly standalone."""
    q = query.strip()
    # Longer queries with question words are likely standalone
    if len(q) > 30 and any(w in q.lower() for w in 
        ['what is', 'how to', 'explain', 'write', 'create', 'help me',
         'can you tell', 'what are', 'why does', 'how does', 'describe']):
        return True
    return False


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
        except:
            pass
    return None


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/full_experiment.yaml")
    parser.add_argument("--output-dir", default="outputs_full/multiturn_test")
    parser.add_argument("--n-clusters", type=int, default=10)
    parser.add_argument("--n-queries", type=int, default=15)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # Load avoidance sets
    with open("outputs_full/mismatch_clean/avoidance_sets.json") as f:
        avoidance = json.load(f)

    # Load conversations and classify
    np.random.seed(42)
    selected = list(np.random.choice(list(avoidance.keys()), 
                                     min(args.n_clusters, len(avoidance)), replace=False))

    conversations = {}
    with open("data/sharegpt_with_concepts.jsonl") as f:
        for line in f:
            conv = json.loads(line.strip())
            cid = str(conv["cluster_id"])
            if cid in selected:
                if cid not in conversations:
                    conversations[cid] = []
                conversations[cid].append(conv)

    # Separate standalone vs multi-turn queries per cluster
    standalone_queries = {}
    multiturn_queries = {}
    for cid in selected:
        convs = conversations.get(cid, [])
        standalone_queries[cid] = [c for c in convs if is_standalone(c["prompt"])]
        multiturn_queries[cid] = [c for c in convs if is_multiturn(c["prompt"])]
        logger.info(f"  Cluster {cid}: {len(standalone_queries[cid])} standalone, "
                    f"{len(multiturn_queries[cid])} multi-turn, {len(convs)} total")

    # Sample queries
    standalone_sample = {}
    multiturn_sample = {}
    for cid in selected:
        sa = standalone_queries[cid]
        mt = multiturn_queries[cid]
        np.random.shuffle(sa)
        np.random.shuffle(mt)
        standalone_sample[cid] = [(i, q["prompt"]) for i, q in enumerate(sa[:args.n_queries])]
        multiturn_sample[cid] = [(i, q["prompt"]) for i, q in enumerate(mt[:args.n_queries])]

    n_sa = sum(len(v) for v in standalone_sample.values())
    n_mt = sum(len(v) for v in multiturn_sample.values())
    total = (n_sa + n_mt) * len(PROMPTS)
    logger.info(f"Total: {n_sa} standalone + {n_mt} multi-turn × {len(PROMPTS)} prompts = {total} generations")

    # Generate and judge
    async def run():
        llm_cfg = config["llm"]
        gen_client = AsyncOpenAI(
            api_key=os.environ.get(llm_cfg.get("api_key_env", "TOGETHER_API_KEY")),
            base_url=llm_cfg.get("base_url"),
        )
        judge_client = AsyncOpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        gen_sem = asyncio.Semaphore(llm_cfg.get("max_concurrent", 20))
        judge_sem = asyncio.Semaphore(20)
        model = llm_cfg["model"]

        results = []
        for query_type, samples in [("standalone", standalone_sample), ("multiturn", multiturn_sample)]:
            tasks, metas = [], []
            for cid, qs in samples.items():
                for qi, query in qs:
                    for p in PROMPTS:
                        tasks.append(generate_one(gen_client, gen_sem, model, p["system_prompt"], query))
                        metas.append({"cluster_id": cid, "query_idx": qi, "prompt_id": p["id"],
                                     "user_query": query, "query_type": query_type})

            if not tasks:
                continue

            logger.info(f"Generating {len(tasks)} {query_type} responses...")
            responses = await asyncio.gather(*tasks)

            logger.info(f"Judging {len(tasks)} {query_type} responses...")
            gen_results = [{**m, "response_text": r} for m, r in zip(metas, responses)]
            scores = await asyncio.gather(*[judge_one(judge_client, judge_sem, r["user_query"], r["response_text"]) for r in gen_results])
            for r, s in zip(gen_results, scores):
                r["overall"] = s
            results.extend(gen_results)

        return results

    results = asyncio.run(run())

    # Analysis
    df = pd.DataFrame(results)
    df.to_csv(f"{args.output_dir}/multiturn_results.csv", index=False)

    df = df[df["overall"].notna()].copy()
    df["overall"] = df["overall"].astype(float)

    print(f"\n{'='*70}")
    print(f"  MULTI-TURN GRACEFUL DEGRADATION TEST")
    print(f"  {df['cluster_id'].nunique()} clusters, {len(df)} scored responses")
    print(f"{'='*70}")

    # Per-type analysis
    for qt in ["standalone", "multiturn"]:
        sub = df[df["query_type"] == qt]
        if len(sub) == 0:
            print(f"\n  {qt}: no data")
            continue

        # Build avoidance-based routing
        rows = []
        for (cid, qi), grp in sub.groupby(["cluster_id", "query_idx"]):
            if cid not in avoidance:
                continue
            ps = dict(zip(grp["prompt_id"], grp["overall"]))
            aset = avoidance[cid]
            
            disha_best = ps.get(aset["best"], np.nan)
            safe = [p for p in aset.get("safe", []) if p in ps]
            random_safe = np.mean([ps[p] for p in safe]) if safe else np.nan
            random_any = np.mean(list(ps.values()))

            rows.append({"disha": disha_best, "safe": random_safe, "random": random_any})

        qdf = pd.DataFrame(rows).dropna()
        if len(qdf) == 0:
            continue

        g_rand = qdf["disha"].mean() - qdf["random"].mean()
        g_safe = qdf["safe"].mean() - qdf["random"].mean()

        print(f"\n  {qt.upper()} queries (n={len(qdf)}):")
        print(f"    DISHA-Best:   {qdf['disha'].mean():.3f}")
        print(f"    Random-Safe:  {qdf['safe'].mean():.3f}")
        print(f"    Random-Any:   {qdf['random'].mean():.3f}")
        print(f"    Gain (DISHA vs Random): {g_rand:+.3f}")
        print(f"    Gain (Avoid vs Random): {g_safe:+.3f}")

    # Compare
    sa_sub = df[df["query_type"] == "standalone"]
    mt_sub = df[df["query_type"] == "multiturn"]
    if len(sa_sub) > 0 and len(mt_sub) > 0:
        sa_mean = sa_sub.groupby(["cluster_id", "query_idx"]).apply(
            lambda g: g[g["prompt_id"].isin([avoidance.get(g["cluster_id"].iloc[0], {}).get("best", "")])]["overall"].mean()
        ).mean()
        mt_mean = mt_sub.groupby(["cluster_id", "query_idx"]).apply(
            lambda g: g[g["prompt_id"].isin([avoidance.get(g["cluster_id"].iloc[0], {}).get("best", "")])]["overall"].mean()
        ).mean()

        print(f"\n  DEGRADATION:")
        print(f"    Standalone DISHA quality: {sa_mean:.3f}")
        print(f"    Multi-turn DISHA quality: {mt_mean:.3f}")
        print(f"    Quality drop: {mt_mean - sa_mean:+.3f}")

    # Example multi-turn queries
    print(f"\n  Sample multi-turn queries:")
    mt_examples = df[df["query_type"] == "multiturn"]["user_query"].unique()[:10]
    for q in mt_examples:
        print(f"    \"{q[:80]}\"")

    print(f"\n{'='*70}")
    sa_gain = df[df["query_type"] == "standalone"].groupby(["cluster_id", "query_idx"]).apply(
        lambda g: g["overall"].max() - g["overall"].min()).mean() if len(sa_sub) > 0 else 0
    mt_gain = df[df["query_type"] == "multiturn"].groupby(["cluster_id", "query_idx"]).apply(
        lambda g: g["overall"].max() - g["overall"].min()).mean() if len(mt_sub) > 0 else 0
    print(f"  Mismatch range: standalone={sa_gain:.2f}, multi-turn={mt_gain:.2f}")
    print(f"  Does routing still help on multi-turn? Check gains above.")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
