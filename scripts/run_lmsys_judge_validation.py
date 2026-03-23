#!/usr/bin/env python3
"""
run_lmsys_judge_validation.py — Judge self-consistency test on LMSYS data.

Re-scores 100 random LMSYS responses and compares with original scores.
Cost: ~$0.05 (GPT-4o-mini, 100 calls)

Usage:
    export OPENAI_API_KEY="..."
    python3 run_lmsys_judge_validation.py
"""

import os
import json
import asyncio
import re
import numpy as np
import pandas as pd
from openai import AsyncOpenAI

JUDGE_PROMPT = '''You are an expert evaluator. Rate the following response to a user query on four dimensions (1-10 scale each):
1. Helpfulness: Does it address what the user actually needs?
2. Accuracy: Is the information correct?
3. Completeness: Does it cover the topic adequately?
4. Clarity: Is it well-organized and easy to understand?

User Query: {query}

Response: {response}

Respond ONLY with JSON: {{"helpfulness": <int>, "accuracy": <int>, "completeness": <int>, "clarity": <int>, "overall": <float>}}
The "overall" score should be: 0.35*helpfulness + 0.30*accuracy + 0.20*completeness + 0.15*clarity'''


async def judge_one(client, sem, query, response):
    async with sem:
        try:
            resp = await client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": JUDGE_PROMPT.format(query=query, response=response)}],
                temperature=0.0,
                max_tokens=256,
            )
            text = resp.choices[0].message.content.strip()
            match = re.search(r"\{[^}]+\}", text)
            if match:
                return json.loads(match.group()).get("overall", None)
        except Exception as e:
            print(f"Error: {e}")
    return None


async def main():
    client = AsyncOpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    sem = asyncio.Semaphore(20)

    # Load LMSYS scores and responses
    df = pd.read_csv("outputs_lmsys/judge_scores.csv", low_memory=False)
    df = df[df["judge_error"].isna()]

    # Load response texts
    responses = {}
    with open("outputs_lmsys/checkpoint_responses.jsonl") as f:
        for line in f:
            r = json.loads(line.strip())
            key = (str(r["cluster_id"]), r["query_idx"], r["prompt_id"])
            responses[key] = r

    # Sample 100
    np.random.seed(42)
    sample = df.sample(n=100, random_state=42)

    tasks = []
    valid_indices = []
    for idx, row in sample.iterrows():
        key = (str(row["cluster_id"]), row["query_idx"], row["prompt_id"])
        if key in responses:
            r = responses[key]
            tasks.append(judge_one(client, sem, r["user_query"], r["response_text"]))
            valid_indices.append(idx)

    print(f"Re-judging {len(tasks)} LMSYS responses...")
    results = await asyncio.gather(*tasks)

    original = []
    rescored = []
    for idx, score in zip(valid_indices, results):
        if score is not None:
            original.append(sample.loc[idx, "overall"])
            rescored.append(score)

    original = np.array(original)
    rescored = np.array(rescored)

    from scipy.stats import pearsonr, spearmanr
    r_pearson, p_pearson = pearsonr(original, rescored)
    r_spearman, p_spearman = spearmanr(original, rescored)
    mae = np.mean(np.abs(original - rescored))

    print(f"\n{'='*60}")
    print(f"  LMSYS JUDGE SELF-CONSISTENCY (n={len(original)})")
    print(f"{'='*60}")
    print(f"  Pearson r:     {r_pearson:.3f} (p={p_pearson:.2e})")
    print(f"  Spearman rho:  {r_spearman:.3f} (p={p_spearman:.2e})")
    print(f"  MAE:           {mae:.2f}")
    print(f"  Mean original: {original.mean():.2f}")
    print(f"  Mean rescored: {rescored.mean():.2f}")
    print(f"  Diff:          {rescored.mean() - original.mean():+.2f}")
    print(f"\n  Comparison with ShareGPT judge validation:")
    print(f"  {'':>20s} {'ShareGPT':>10s} {'LMSYS':>10s}")
    print(f"  {'Pearson r':>20s} {'0.805':>10s} {r_pearson:>10.3f}")
    print(f"  {'Spearman rho':>20s} {'0.840':>10s} {r_spearman:>10.3f}")
    print(f"  {'MAE':>20s} {'0.78':>10s} {mae:>10.2f}")
    print(f"{'='*60}")


if __name__ == "__main__":
    asyncio.run(main())
