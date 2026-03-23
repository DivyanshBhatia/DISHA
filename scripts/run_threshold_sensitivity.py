#!/usr/bin/env python3
"""
run_threshold_sensitivity.py — Test avoidance taxonomy stability across cluster thresholds.

Addresses reviewer W2: "Do avoidance taxonomy findings hold when threshold is lowered to ≥80?"

Uses EXISTING scored data from the main experiment — just re-computes avoidance sets
using clusters at different size thresholds. $0 cost, ~1 minute.

Usage:
    python3 run_threshold_sensitivity.py
"""

import json
import numpy as np
import pandas as pd
from collections import Counter

def main():
    # Load the concept-kNN cluster data to get cluster sizes
    print("Loading cluster data...")
    cluster_sizes = Counter()
    cluster_concepts = {}
    with open("data/sharegpt_with_concepts.jsonl") as f:
        for line in f:
            conv = json.loads(line.strip())
            cid = str(conv["cluster_id"])
            cluster_sizes[cid] += 1

    print(f"Total clusters: {len(cluster_sizes)}")
    print(f"Total conversations: {sum(cluster_sizes.values())}")

    # Load scored data from main experiment
    df = pd.read_csv("outputs_full/judge_scores_clean.csv", low_memory=False)
    df["cluster_id"] = df["cluster_id"].astype(str)
    scored_clusters = set(df["cluster_id"].unique())
    print(f"Scored clusters: {len(scored_clusters)}")

    # Load existing avoidance sets (≥120 threshold)
    with open("outputs_full/mismatch_clean/avoidance_sets.json") as f:
        avoidance_120 = json.load(f)

    # Build compatibility matrix from ALL scored data (profiling queries only)
    profile = df[df["query_idx"] < 80]
    compat = profile.groupby(["cluster_id", "prompt_id"])["overall"].mean().reset_index()
    compat_matrix = compat.pivot(index="cluster_id", columns="prompt_id", values="overall")

    # Compute avoidance sets for each cluster
    def compute_avoidance(row, threshold_method="relative_mean", tau=0.5):
        best = row.idxmax()
        mean_score = row.mean()
        std_score = row.std()
        avoid = [p for p in row.index if row[p] < mean_score - tau * std_score]
        return {"best": best, "avoid": avoid, "mean": mean_score, "range": row.max() - row.min()}

    # Test across thresholds
    thresholds = [60, 80, 100, 120, 160]

    print(f"\n{'='*80}")
    print(f"  AVOIDANCE TAXONOMY STABILITY ACROSS CLUSTER THRESHOLDS")
    print(f"{'='*80}")

    results = {}
    for thresh in thresholds:
        eligible = {cid for cid, sz in cluster_sizes.items() if sz >= thresh}
        eligible_scored = eligible & scored_clusters

        if len(eligible_scored) < 5:
            print(f"\n  Threshold ≥{thresh}: Only {len(eligible_scored)} scored clusters, skipping")
            continue

        # Compute avoidance for each eligible scored cluster
        avoid_counts = Counter()
        cluster_avoidance = {}
        ranges = []

        for cid in eligible_scored:
            if cid not in compat_matrix.index:
                continue
            row = compat_matrix.loc[cid]
            result = compute_avoidance(row)
            cluster_avoidance[cid] = result
            for p in result["avoid"]:
                avoid_counts[p] += 1
            ranges.append(result["range"])

        nc = len(cluster_avoidance)
        if nc == 0:
            continue

        # Classify prompts
        majority = {p: c for p, c in avoid_counts.items() if c / nc > 0.5}
        domain = {p: c for p, c in avoid_counts.items() if 0.2 < c / nc <= 0.5}
        rare = {p: c for p, c in avoid_counts.items() if c / nc <= 0.2}

        results[thresh] = {
            "eligible_total": len(eligible),
            "eligible_scored": nc,
            "mean_range": np.mean(ranges),
            "majority": majority,
            "domain": domain,
            "avoid_counts": dict(avoid_counts),
        }

        print(f"\n  Threshold ≥{thresh}: {len(eligible)} eligible, {nc} scored")
        print(f"    Mean quality range: {np.mean(ranges):.2f}")
        print(f"    Majority-avoided (>50%):")
        for p, c in sorted(majority.items(), key=lambda x: -x[1]):
            print(f"      {p:30s}: {c}/{nc} ({c/nc*100:.0f}%)")
        print(f"    Domain-specific (20-50%):")
        for p, c in sorted(domain.items(), key=lambda x: -x[1]):
            print(f"      {p:30s}: {c}/{nc} ({c/nc*100:.0f}%)")
        if not majority:
            print(f"      (none)")

    # Stability analysis
    print(f"\n{'='*80}")
    print(f"  STABILITY ANALYSIS")
    print(f"{'='*80}")

    # Check if P05 and P06 are majority-avoided across all thresholds
    print(f"\n  {'Threshold':>10s}", end="")
    all_prompts_seen = set()
    for thresh in thresholds:
        if thresh in results:
            all_prompts_seen.update(results[thresh]["avoid_counts"].keys())
            print(f"  {'≥'+str(thresh):>8s}", end="")
    print()

    for prompt in sorted(all_prompts_seen):
        print(f"  {prompt:>30s}", end="")
        for thresh in thresholds:
            if thresh in results:
                nc = results[thresh]["eligible_scored"]
                count = results[thresh]["avoid_counts"].get(prompt, 0)
                pct = count / nc * 100
                print(f"  {pct:>7.0f}%", end="")
        print()

    # Key finding
    print(f"\n{'='*80}")
    p05_stable = all(
        "P05_socratic_guide" in results[t].get("majority", {})
        for t in thresholds if t in results
    )
    p06_stable = all(
        "P06_creative_writer" in results[t].get("majority", {})
        for t in thresholds if t in results
    )
    print(f"  P05 majority-avoided at ALL thresholds? {'YES ✓' if p05_stable else 'NO ✗'}")
    print(f"  P06 majority-avoided at ALL thresholds? {'YES ✓' if p06_stable else 'NO ✗'}")
    print(f"  Mean quality range stable? ", end="")
    ranges_vals = [results[t]["mean_range"] for t in thresholds if t in results]
    print(f"{'YES ✓' if max(ranges_vals) - min(ranges_vals) < 0.5 else 'NO ✗'} ({min(ranges_vals):.2f}-{max(ranges_vals):.2f})")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
