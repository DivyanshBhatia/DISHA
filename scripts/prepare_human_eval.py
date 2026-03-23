#!/usr/bin/env python3
"""
prepare_human_eval.py — Sample 200 paired comparisons for human evaluation.

For each pair:
  - Query (from held-out set)
  - Response A: DISHA-routed (best prompt per cluster)
  - Response B: Random prompt response
  - A/B order randomized

Stratified by difficulty quartile:
  Q1 (worst): 80 pairs
  Q2: 60 pairs
  Q3: 40 pairs
  Q4: 20 pairs

Output: human_eval/pairs.json (consumed by the evaluation UI)

Usage:
    python3 prepare_human_eval.py \
        --responses outputs_full/checkpoint_responses.jsonl \
        --judge-scores outputs_full/judge_scores_clean.csv \
        --avoidance outputs_full/mismatch_clean/avoidance_sets.json \
        --compat outputs_full/mismatch_clean/compatibility_matrix.csv \
        --output human_eval/pairs.json
"""

import json
import argparse
import os
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--responses", default="outputs_full/checkpoint_responses.jsonl")
    parser.add_argument("--judge-scores", default="outputs_full/judge_scores_clean.csv")
    parser.add_argument("--avoidance", default="outputs_full/mismatch_clean/avoidance_sets.json")
    parser.add_argument("--compat", default="outputs_full/mismatch_clean/compatibility_matrix.csv")
    parser.add_argument("--output", default="human_eval/pairs.json")
    parser.add_argument("--n-pairs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    np.random.seed(args.seed)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    # Load data
    print("Loading data...")

    with open(args.avoidance) as f:
        avoidance = json.load(f)

    compat = pd.read_csv(args.compat, index_col=0)
    compat.index = compat.index.astype(str)

    judge_df = pd.read_csv(args.judge_scores, low_memory=False)
    judge_df["cluster_id"] = judge_df["cluster_id"].astype(str)

    # Load full response texts from checkpoint
    print("Loading response texts...")
    response_lookup = {}
    with open(args.responses) as f:
        for line in f:
            r = json.loads(line.strip())
            cid = str(r["cluster_id"])
            qidx = r["query_idx"]
            pid = r["prompt_id"]
            key = (cid, qidx, pid)
            response_lookup[key] = {
                "text": r["response_text"],
                "query": r["user_query"],
            }
    print(f"  Loaded {len(response_lookup)} responses")

    # Filter to held-out queries (query_idx >= 80)
    held = judge_df[judge_df["query_idx"] >= 80].copy()
    print(f"  Held-out scores: {len(held)}")

    # Compute per-query Random-Any score (mean across all prompts)
    query_mean = held.groupby(["cluster_id", "query_idx"])["overall"].mean().reset_index()
    query_mean.columns = ["cluster_id", "query_idx", "random_any_score"]

    # Assign quartiles
    query_mean["quartile"] = pd.qcut(
        query_mean["random_any_score"], 4,
        labels=["Q1", "Q2", "Q3", "Q4"]
    )

    print(f"  Quartile distribution:")
    for q in ["Q1", "Q2", "Q3", "Q4"]:
        print(f"    {q}: {(query_mean['quartile'] == q).sum()} queries")

    # Stratified sampling
    quota = {"Q1": 80, "Q2": 60, "Q3": 40, "Q4": 20}
    sampled_queries = []
    for q, n in quota.items():
        pool = query_mean[query_mean["quartile"] == q]
        if len(pool) < n:
            print(f"  Warning: only {len(pool)} queries in {q}, using all")
            n = len(pool)
        chosen = pool.sample(n=n, random_state=args.seed)
        sampled_queries.append(chosen)

    sampled = pd.concat(sampled_queries).reset_index(drop=True)
    print(f"\n  Sampled {len(sampled)} query positions")

    # Build pairs
    print("\nBuilding pairs...")
    pairs = []
    skipped = 0

    for _, row in sampled.iterrows():
        cid = str(row["cluster_id"])
        qidx = int(row["query_idx"])

        if cid not in avoidance:
            skipped += 1
            continue

        aset = avoidance[cid]
        best_prompt = aset.get("best", compat.mean().idxmax())
        avoid_list = aset.get("avoid", [])

        # Get all prompt scores for this query
        q_scores = held[
            (held["cluster_id"] == cid) & (held["query_idx"] == qidx)
        ]

        if len(q_scores) == 0:
            skipped += 1
            continue

        # DISHA response: best prompt for this cluster
        disha_key = (cid, qidx, best_prompt)
        if disha_key not in response_lookup:
            skipped += 1
            continue

        disha_data = response_lookup[disha_key]
        disha_score_row = q_scores[q_scores["prompt_id"] == best_prompt]
        disha_score = float(disha_score_row["overall"].values[0]) if len(disha_score_row) > 0 else None

        # Random-Any response: pick a random prompt (including bad ones)
        all_prompts = q_scores["prompt_id"].tolist()
        # Exclude the DISHA-best prompt to ensure responses differ
        other_prompts = [p for p in all_prompts if p != best_prompt]
        if not other_prompts:
            skipped += 1
            continue

        random_prompt = np.random.choice(other_prompts)
        random_key = (cid, qidx, random_prompt)

        if random_key not in response_lookup:
            skipped += 1
            continue

        random_data = response_lookup[random_key]
        random_score_row = q_scores[q_scores["prompt_id"] == random_prompt]
        random_score = float(random_score_row["overall"].values[0]) if len(random_score_row) > 0 else None

        # Skip if responses are identical
        if disha_data["text"] == random_data["text"]:
            skipped += 1
            continue

        # Skip error responses
        if disha_data["text"].startswith("[ERROR") or random_data["text"].startswith("[ERROR"):
            skipped += 1
            continue

        # Randomize A/B order
        if np.random.random() < 0.5:
            resp_a, resp_b = disha_data["text"], random_data["text"]
            prompt_a, prompt_b = best_prompt, random_prompt
            label_a, label_b = "disha", "random"
            score_a, score_b = disha_score, random_score
        else:
            resp_a, resp_b = random_data["text"], disha_data["text"]
            prompt_a, prompt_b = random_prompt, best_prompt
            label_a, label_b = "random", "disha"
            score_a, score_b = random_score, disha_score

        pairs.append({
            "id": len(pairs),
            "query": disha_data["query"],
            "cluster_id": cid,
            "query_idx": qidx,
            "quartile": row["quartile"],
            "response_a": resp_a,
            "response_b": resp_b,
            # Hidden metadata (not shown to annotators, used for analysis)
            "_prompt_a": prompt_a,
            "_prompt_b": prompt_b,
            "_label_a": label_a,
            "_label_b": label_b,
            "_score_a": score_a,
            "_score_b": score_b,
            "_random_any_score": float(row["random_any_score"]),
        })

    print(f"  Built {len(pairs)} pairs (skipped {skipped})")
    print(f"  Quartile breakdown:")
    from collections import Counter
    q_counts = Counter(p["quartile"] for p in pairs)
    for q in ["Q1", "Q2", "Q3", "Q4"]:
        print(f"    {q}: {q_counts.get(q, 0)} pairs")

    # Save
    with open(args.output, "w") as f:
        json.dump(pairs, f, indent=2)
    print(f"\nSaved to {args.output}")

    # Also save the hidden key for analysis
    meta_path = args.output.replace(".json", "_meta.json")
    with open(meta_path, "w") as f:
        json.dump(
            [
                {
                    "id": p["id"],
                    "_prompt_a": p["_prompt_a"],
                    "_prompt_b": p["_prompt_b"],
                    "_label_a": p["_label_a"],
                    "_label_b": p["_label_b"],
                    "_score_a": p["_score_a"],
                    "_score_b": p["_score_b"],
                    "_random_any_score": p["_random_any_score"],
                    "quartile": p["quartile"],
                    "cluster_id": p["cluster_id"],
                }
                for p in pairs
            ],
            f,
            indent=2,
        )
    print(f"Saved metadata to {meta_path}")

    # Create the public version (no hidden fields)
    public_pairs = []
    for p in pairs:
        public_pairs.append({
            "id": p["id"],
            "query": p["query"],
            "response_a": p["response_a"],
            "response_b": p["response_b"],
        })

    public_path = args.output.replace(".json", "_public.json")
    with open(public_path, "w") as f:
        json.dump(public_pairs, f, indent=2)
    print(f"Saved public pairs (no metadata) to {public_path}")
    print(f"\nDeploy human_eval/ folder to GitHub Pages")


if __name__ == "__main__":
    main()
