#!/usr/bin/env python3
"""
run_lmsys_threshold_alignment.py — Compare avoidance taxonomy at same threshold for both datasets.

Addresses reviewer Q5: "Hold threshold constant at ≥60 for both datasets."

Uses EXISTING scored data — just re-computes avoidance. $0 cost, ~1 minute.

Usage:
    python3 run_lmsys_threshold_alignment.py
"""

import json
import numpy as np
import pandas as pd
from collections import Counter


def compute_taxonomy(df, cluster_sizes, threshold, dataset_name, profile_cutoff):
    """Compute avoidance taxonomy for a dataset at a given threshold."""
    eligible = {cid for cid, sz in cluster_sizes.items() if sz >= threshold}
    scored_clusters = set(df["cluster_id"].unique())
    eligible_scored = eligible & scored_clusters

    profile = df[(df["cluster_id"].isin(eligible_scored)) & (df["query_idx"] < profile_cutoff)]
    compat = profile.groupby(["cluster_id", "prompt_id"])["overall"].mean().reset_index()
    compat_matrix = compat.pivot(index="cluster_id", columns="prompt_id", values="overall")

    avoid_counts = Counter()
    ranges = []

    for cid in compat_matrix.index:
        row = compat_matrix.loc[cid]
        mean_score = row.mean()
        std_score = row.std()
        avoid = [p for p in row.index if row[p] < mean_score - 0.5 * std_score]
        for p in avoid:
            avoid_counts[p] += 1
        ranges.append(row.max() - row.min())

    nc = len(compat_matrix)
    return {
        "dataset": dataset_name,
        "threshold": threshold,
        "eligible_total": len(eligible),
        "eligible_scored": nc,
        "mean_range": np.mean(ranges) if ranges else 0,
        "avoid_counts": dict(avoid_counts),
        "n_clusters": nc,
    }


def main():
    # Load ShareGPT
    print("Loading ShareGPT data...")
    sg_sizes = Counter()
    with open("data/sharegpt_with_concepts.jsonl") as f:
        for line in f:
            conv = json.loads(line.strip())
            sg_sizes[str(conv["cluster_id"])] += 1

    sg_df = pd.read_csv("outputs_full/judge_scores_clean.csv", low_memory=False)
    sg_df["cluster_id"] = sg_df["cluster_id"].astype(str)

    # Load LMSYS
    print("Loading LMSYS data...")
    lmsys_sizes = Counter()
    with open("data/lmsys_with_concepts.jsonl") as f:
        for line in f:
            conv = json.loads(line.strip())
            lmsys_sizes[str(conv["cluster_id"])] += 1

    lmsys_df = pd.read_csv("outputs_lmsys/judge_scores_clean.csv", low_memory=False)
    lmsys_df["cluster_id"] = lmsys_df["cluster_id"].astype(str)

    print(f"ShareGPT: {len(sg_sizes)} clusters, {sum(sg_sizes.values())} conversations")
    print(f"LMSYS:    {len(lmsys_sizes)} clusters, {sum(lmsys_sizes.values())} conversations")

    # Test at aligned thresholds
    for threshold in [60, 80, 120]:
        print(f"\n{'='*80}")
        print(f"  THRESHOLD ≥{threshold}")
        print(f"{'='*80}")

        sg_result = compute_taxonomy(sg_df, sg_sizes, threshold, "ShareGPT", profile_cutoff=80)
        lmsys_result = compute_taxonomy(lmsys_df, lmsys_sizes, threshold, "LMSYS", profile_cutoff=35)

        for r in [sg_result, lmsys_result]:
            nc = r["n_clusters"]
            print(f"\n  {r['dataset']:>10s}: {r['eligible_total']} eligible, {nc} scored, range={r['mean_range']:.2f}")

            majority = {p: c for p, c in r["avoid_counts"].items() if c / nc > 0.5}
            domain = {p: c for p, c in r["avoid_counts"].items() if 0.2 < c / nc <= 0.5}

            print(f"    Majority-avoided:")
            for p, c in sorted(majority.items(), key=lambda x: -x[1]):
                print(f"      {p:30s}: {c}/{nc} ({c/nc*100:.0f}%)")
            if not majority:
                print(f"      (none)")

            print(f"    Domain-specific:")
            for p, c in sorted(domain.items(), key=lambda x: -x[1]):
                print(f"      {p:30s}: {c}/{nc} ({c/nc*100:.0f}%)")
            if not domain:
                print(f"      (none)")

    # Cross-dataset alignment at ≥60
    print(f"\n{'='*80}")
    print(f"  CROSS-DATASET ALIGNMENT AT ≥60")
    print(f"{'='*80}")

    sg_60 = compute_taxonomy(sg_df, sg_sizes, 60, "ShareGPT", 80)
    lmsys_60 = compute_taxonomy(lmsys_df, lmsys_sizes, 60, "LMSYS", 35)

    all_prompts = sorted(set(sg_60["avoid_counts"].keys()) | set(lmsys_60["avoid_counts"].keys()))

    print(f"\n  {'Prompt':>30s}  {'ShareGPT':>12s}  {'LMSYS':>12s}  {'Match':>6s}")
    for p in all_prompts:
        sg_pct = sg_60["avoid_counts"].get(p, 0) / sg_60["n_clusters"] * 100
        lmsys_pct = lmsys_60["avoid_counts"].get(p, 0) / lmsys_60["n_clusters"] * 100
        sg_cat = "MAJ" if sg_pct > 50 else ("DOM" if sg_pct > 20 else "RARE")
        lmsys_cat = "MAJ" if lmsys_pct > 50 else ("DOM" if lmsys_pct > 20 else "RARE")
        match = "✓" if sg_cat == lmsys_cat else "✗"
        print(f"  {p:>30s}  {sg_pct:>5.0f}% ({sg_cat:>4s})  {lmsys_pct:>5.0f}% ({lmsys_cat:>4s})  {match:>6s}")

    # Summary
    sg_maj = {p for p, c in sg_60["avoid_counts"].items() if c / sg_60["n_clusters"] > 0.5}
    lmsys_maj = {p for p, c in lmsys_60["avoid_counts"].items() if c / lmsys_60["n_clusters"] > 0.5}
    overlap = sg_maj & lmsys_maj

    print(f"\n  ShareGPT majority-avoided: {sg_maj}")
    print(f"  LMSYS majority-avoided:    {lmsys_maj}")
    print(f"  Overlap:                   {overlap}")
    print(f"  Taxonomy aligned? {'YES ✓' if overlap == sg_maj == lmsys_maj else 'PARTIAL' if overlap else 'NO ✗'}")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
