#!/usr/bin/env python3
"""
run_w4_p14_sensitivity.py — Paraphrasing experiment for P14 (Code-Only).

Tests whether P14's avoidance is behavioral (code-formatting behavior)
or lexical (specific wording).

Usage:
    export TOGETHER_API_KEY="..." && export OPENAI_API_KEY="..."
    python3 run_w4_p14_sensitivity.py --config configs/full_experiment.yaml
"""

import os
import sys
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

# ═══════════════════════════════════════════════════════════
# PROMPT VARIANTS
# ═══════════════════════════════════════════════════════════

TEMPLATES = [
    # P14 original + 3 paraphrased variants (all enforce code-formatting behavior)
    {"id": "P14_original",        "system_prompt": "You are a code-focused assistant. Always respond with code snippets, scripts, or technical implementations. Use code blocks for all responses, with minimal prose explanation.", "group": "CODE"},
    {"id": "P14a_codeblock",      "system_prompt": "Format every response as executable code. Wrap all output in code blocks. Minimize natural language — let the code speak for itself.", "group": "CODE"},
    {"id": "P14b_technical",      "system_prompt": "You are a programming assistant that communicates through code. Structure your responses as code examples with inline comments rather than prose explanations.", "group": "CODE"},
    {"id": "P14c_implementation", "system_prompt": "Respond exclusively with working code implementations. Use appropriate programming languages and format everything as code blocks. Avoid conversational text.", "group": "CODE"},
    # Controls: structured answers WITHOUT code blocks
    {"id": "Control_structured",  "system_prompt": "Provide clear, well-organized answers using numbered steps and bullet points. Use technical language where appropriate but always explain in natural language, not code.", "group": "CTRL"},
    {"id": "Control_practical",   "system_prompt": "Give practical, step-by-step guidance. When discussing technical topics, explain concepts clearly in plain language. Use examples but not code blocks.", "group": "CTRL"},
    # P12 anchor
    {"id": "P12_anchor",          "system_prompt": "You are a clear and structured assistant. Organize your responses using bullet points, numbered lists, and clear headings where appropriate.", "group": "ANCHOR"},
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


async def generate_one(client, sem, model, template, query, temperature=0.7, max_tokens=1024):
    async with sem:
        for attempt in range(3):
            try:
                resp = await client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": template["system_prompt"]},
                        {"role": "user", "content": query},
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                return resp.choices[0].message.content
            except Exception as e:
                if attempt == 2:
                    logger.warning(f"Gen error: {e}")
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


async def run_experiment(config, selected, selected_avoid, tasks_per_cluster, output_dir):
    llm_cfg = config["llm"]

    # Generation client
    gen_client = AsyncOpenAI(
        api_key=os.environ.get(llm_cfg.get("api_key_env", "TOGETHER_API_KEY")),
        base_url=llm_cfg.get("base_url", "https://api.together.xyz/v1"),
    )
    gen_sem = asyncio.Semaphore(llm_cfg.get("max_concurrent", 20))

    # Judge client
    judge_client = AsyncOpenAI(
        api_key=os.environ.get(llm_cfg.get("judge_api_key_env", "OPENAI_API_KEY")),
    )
    judge_sem = asyncio.Semaphore(20)

    model = llm_cfg["model"]
    judge_model = llm_cfg.get("judge_model", "gpt-4o-mini")
    temperature = llm_cfg.get("temperature", 0.7)
    max_tokens = llm_cfg.get("max_tokens", 1024)

    # Step 1: Generate
    logger.info("Step 1: Generating responses...")
    gen_tasks = []
    gen_meta = []
    for cid in selected:
        for qi, query_text in tasks_per_cluster[cid]:
            for template in TEMPLATES:
                gen_tasks.append(generate_one(gen_client, gen_sem, model, template, query_text, temperature, max_tokens))
                gen_meta.append({"cluster_id": cid, "query_idx": qi, "prompt_id": template["id"],
                                 "group": template["group"], "user_query": query_text,
                                 "is_p14_avoiding": cid in selected_avoid})

    responses_text = await asyncio.gather(*gen_tasks)
    logger.info(f"Generated {len(responses_text)} responses")

    # Build results
    results = []
    for meta, resp in zip(gen_meta, responses_text):
        results.append({**meta, "response_text": resp})

    # Save checkpoint
    with open(f"{output_dir}/w4_p14_responses.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    # Step 2: Judge
    logger.info("Step 2: Judging responses...")
    judge_tasks = [judge_one(judge_client, judge_sem, r["user_query"], r["response_text"], judge_model) for r in results]
    scores = await asyncio.gather(*judge_tasks)

    for r, s in zip(results, scores):
        r["overall"] = s

    return results


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/full_experiment.yaml")
    parser.add_argument("--output-dir", default="outputs_full/w4_p14_sensitivity")
    parser.add_argument("--n-queries", type=int, default=20)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # Load avoidance sets to pick clusters
    with open("outputs_full/mismatch_clean/avoidance_sets.json") as f:
        avoidance = json.load(f)

    # Select clusters: 3 that avoid P14, 2 that don't
    avoid_p14 = [cid for cid, a in avoidance.items()
                 if "P14_code_only" in a.get("avoid", [])]
    safe_p14 = [cid for cid, a in avoidance.items()
                if "P14_code_only" not in a.get("avoid", [])]

    np.random.seed(42)
    selected_avoid = list(np.random.choice(avoid_p14, min(3, len(avoid_p14)), replace=False))
    selected_safe = list(np.random.choice(safe_p14, min(2, len(safe_p14)), replace=False))
    selected = selected_avoid + selected_safe
    logger.info(f"Selected clusters: avoid_P14={selected_avoid}, safe_P14={selected_safe}")

    # Load queries
    conversations = {}
    data_file = config.get("data", {}).get("conversation_file", "data/sharegpt_with_concepts.jsonl")
    logger.info(f"Loading from {data_file}")
    with open(data_file) as f:
        for line in f:
            conv = json.loads(line.strip())
            cid = str(conv["cluster_id"])
            if cid in selected:
                if cid not in conversations:
                    conversations[cid] = []
                conversations[cid].append(conv)

    # Sample queries per cluster
    tasks_per_cluster = {}
    for cid in selected:
        convs = conversations.get(cid, [])
        np.random.shuffle(convs)
        queries = convs[:args.n_queries]
        tasks_per_cluster[cid] = [(i, q["prompt"]) for i, q in enumerate(queries)]
        logger.info(f"  Cluster {cid}: {len(queries)} queries")

    total = sum(len(qs) for qs in tasks_per_cluster.values()) * len(TEMPLATES)
    logger.info(f"Total generations: {total}")

    # Run
    results = asyncio.run(run_experiment(config, selected, selected_avoid, tasks_per_cluster, args.output_dir))

    # ══════════════════════════════════════════════
    # Analysis
    # ══════════════════════════════════════════════
    df = pd.DataFrame(results)
    df.to_csv(f"{args.output_dir}/w4_p14_results.csv", index=False)
    logger.info(f"Saved {len(df)} results")

    df = df[df["overall"].notna()].copy()
    df["overall"] = df["overall"].astype(float)

    code_ids = [t["id"] for t in TEMPLATES if t["group"] == "CODE"]
    ctrl_ids = [t["id"] for t in TEMPLATES if t["group"] == "CTRL"]
    anchor_ids = [t["id"] for t in TEMPLATES if t["group"] == "ANCHOR"]

    code_scores = df[df["prompt_id"].isin(code_ids)]["overall"]
    ctrl_scores = df[df["prompt_id"].isin(ctrl_ids)]["overall"]
    anchor_scores = df[df["prompt_id"].isin(anchor_ids)]["overall"]

    print(f"\n{'='*65}")
    print(f"  W4: P14 (CODE-ONLY) PARAPHRASING EXPERIMENT")
    print(f"  {len(df)} scored, {df['cluster_id'].nunique()} clusters")
    print(f"{'='*65}")
    print(f"\n  Code-formatting variants: {code_scores.mean():.2f} ± {code_scores.std():.2f}")
    print(f"  Structured controls:      {ctrl_scores.mean():.2f} ± {ctrl_scores.std():.2f}")
    print(f"  P12 anchor:               {anchor_scores.mean():.2f} ± {anchor_scores.std():.2f}")

    from scipy.stats import mannwhitneyu, kruskal

    stat, p = mannwhitneyu(code_scores, ctrl_scores, alternative="less")
    print(f"\n  Mann-Whitney (Code < Controls): U={stat:.0f}, p={p:.6f}")

    print(f"\n  Per-variant scores:")
    for t in TEMPLATES:
        sub = df[df["prompt_id"] == t["id"]]["overall"]
        print(f"    {t['id']:25s} [{t['group']:6s}]: {sub.mean():.2f} ± {sub.std():.2f}  n={len(sub)}")

    behavioral_gap = ctrl_scores.mean() - code_scores.mean()
    code_per = df[df["prompt_id"].isin(code_ids)].groupby("prompt_id")["overall"].mean()
    wording_effect = code_per.max() - code_per.min()

    code_groups = [df[df["prompt_id"] == pid]["overall"].values for pid in code_ids]
    h_stat, h_p = kruskal(*code_groups)

    print(f"\n  Behavioral gap (controls - code): {behavioral_gap:+.2f}")
    print(f"  Wording effect (best - worst):    {wording_effect:.2f}")
    print(f"  Kruskal-Wallis across variants:   H={h_stat:.1f}, p={h_p:.4f}")
    print(f"  Behavioral > Wording? {'YES' if behavioral_gap > wording_effect else 'NO'}")

    print(f"\n  Per-cluster-type:")
    for label, cids in [("P14-avoiding", selected_avoid), ("P14-safe", selected_safe)]:
        sub = df[df["cluster_id"].isin(cids)]
        cm = sub[sub["prompt_id"].isin(code_ids)]["overall"].mean()
        ctm = sub[sub["prompt_id"].isin(ctrl_ids)]["overall"].mean()
        am = sub[sub["prompt_id"].isin(anchor_ids)]["overall"].mean()
        print(f"    {label:15s}: Code={cm:.2f}  Ctrl={ctm:.2f}  Anchor={am:.2f}  gap={ctm-cm:+.2f}")

    print(f"\n{'='*65}")
    if behavioral_gap > wording_effect:
        print(f"  RESULT: P14 avoidance IS behavioral (code-formatting).")
        print(f"  Combined with P05 (§4.6), avoidance is behavioral for")
        print(f"  both majority-avoided AND domain-specific prompts.")
    else:
        print(f"  RESULT: P14 behavioral gap ({behavioral_gap:.2f}) does NOT exceed")
        print(f"  wording effect ({wording_effect:.2f}). Keep claim scoped to P05.")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()
