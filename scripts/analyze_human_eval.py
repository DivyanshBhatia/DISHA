#!/usr/bin/env python3
"""
analyze_human_eval.py — Compute paper metrics from human evaluation exports.

Takes CSV exports from annotators and the metadata file, computes:
  - Win rate (DISHA vs Random)
  - Cohen's kappa (inter-annotator agreement)
  - Correlation with LLM-judge scores
  - Stratified win rates by quartile

Usage:
    python3 analyze_human_eval.py \
        --annotations eval_annotator1.csv eval_annotator2.csv \
        --meta human_eval/pairs_meta.json
"""

import json
import argparse
from collections import Counter

import numpy as np
import pandas as pd


def load_annotations(csv_files):
    """Load and combine annotation CSVs."""
    dfs = []
    for f in csv_files:
        df = pd.read_csv(f)
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)


def cohens_kappa(ann1, ann2):
    """Compute Cohen's kappa for two annotators."""
    labels = sorted(set(ann1) | set(ann2))
    n = len(ann1)
    # Observed agreement
    po = sum(a == b for a, b in zip(ann1, ann2)) / n
    # Expected agreement
    pe = sum(
        (sum(1 for a in ann1 if a == l) / n) * (sum(1 for b in ann2 if b == l) / n)
        for l in labels
    )
    if pe == 1:
        return 1.0
    return (po - pe) / (1 - pe)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", nargs="+", required=True, help="CSV files from annotators")
    parser.add_argument("--meta", default="human_eval/pairs_meta.json", help="Metadata with hidden labels")
    args = parser.parse_args()

    # Load metadata
    with open(args.meta) as f:
        meta = {m["id"]: m for m in json.load(f)}

    # Load annotations
    ann_df = load_annotations(args.annotations)
    print(f"Loaded {len(ann_df)} annotations from {ann_df['annotator_id'].nunique()} annotators")

    # Map choices to DISHA preference
    # choice='a' means annotator picked A; we need to check if A was DISHA or Random
    results = []
    for _, row in ann_df.iterrows():
        pid = row["pair_id"]
        if pid not in meta:
            continue
        m = meta[pid]
        choice = row["choice"]

        if choice == "tie":
            disha_pref = "tie"
        elif choice == "a":
            disha_pref = "disha" if m["_label_a"] == "disha" else "random"
        elif choice == "b":
            disha_pref = "disha" if m["_label_b"] == "disha" else "random"
        else:
            continue

        results.append({
            "pair_id": pid,
            "annotator_id": row["annotator_id"],
            "raw_choice": choice,
            "disha_pref": disha_pref,
            "time_ms": row.get("time_ms", None),
            "quartile": m["quartile"],
            "cluster_id": m["cluster_id"],
            "llm_score_disha": m["_score_a"] if m["_label_a"] == "disha" else m["_score_b"],
            "llm_score_random": m["_score_a"] if m["_label_a"] == "random" else m["_score_b"],
        })

    rdf = pd.DataFrame(results)
    print(f"Resolved {len(rdf)} annotations\n")

    # ═══════════════════════════════════════════
    print("=" * 60)
    print("  HUMAN EVALUATION RESULTS")
    print("=" * 60)

    # Overall win rate
    total = len(rdf)
    disha_wins = (rdf["disha_pref"] == "disha").sum()
    ties = (rdf["disha_pref"] == "tie").sum()
    random_wins = (rdf["disha_pref"] == "random").sum()

    print(f"\n--- Overall Win Rate ---")
    print(f"  DISHA preferred:   {disha_wins:>4d} ({disha_wins/total*100:.1f}%)")
    print(f"  Tie:               {ties:>4d} ({ties/total*100:.1f}%)")
    print(f"  Random preferred:  {random_wins:>4d} ({random_wins/total*100:.1f}%)")
    print(f"  Total:             {total:>4d}")

    # Win rate excluding ties
    non_tie = disha_wins + random_wins
    if non_tie > 0:
        print(f"\n  Excluding ties: DISHA wins {disha_wins}/{non_tie} = {disha_wins/non_tie*100:.1f}%")

    # Stratified by quartile
    print(f"\n--- Win Rate by Quartile ---")
    for q in ["Q1", "Q2", "Q3", "Q4"]:
        sub = rdf[rdf["quartile"] == q]
        if len(sub) == 0:
            continue
        d = (sub["disha_pref"] == "disha").sum()
        t = (sub["disha_pref"] == "tie").sum()
        r = (sub["disha_pref"] == "random").sum()
        n = len(sub)
        print(f"  {q}: DISHA={d} ({d/n*100:.0f}%)  Tie={t} ({t/n*100:.0f}%)  Random={r} ({r/n*100:.0f}%)  n={n}")

    # Inter-annotator agreement (Cohen's kappa)
    annotators = sorted(rdf["annotator_id"].unique())
    if len(annotators) >= 2:
        print(f"\n--- Inter-Annotator Agreement ---")
        for i in range(len(annotators)):
            for j in range(i+1, len(annotators)):
                a1_id, a2_id = annotators[i], annotators[j]
                a1 = rdf[rdf["annotator_id"] == a1_id].set_index("pair_id")["disha_pref"]
                a2 = rdf[rdf["annotator_id"] == a2_id].set_index("pair_id")["disha_pref"]
                common = sorted(set(a1.index) & set(a2.index))
                if len(common) < 10:
                    print(f"  {a1_id} vs {a2_id}: too few overlapping pairs ({len(common)})")
                    continue
                kappa = cohens_kappa(
                    [a1.loc[p] for p in common],
                    [a2.loc[p] for p in common],
                )
                agreement = sum(a1.loc[p] == a2.loc[p] for p in common) / len(common)
                print(f"  {a1_id} vs {a2_id}: kappa={kappa:.3f}  agreement={agreement:.1%}  n={len(common)}")

    # Correlation with LLM judge
    print(f"\n--- Correlation with LLM Judge ---")
    rdf["llm_diff"] = rdf["llm_score_disha"] - rdf["llm_score_random"]
    rdf["human_score"] = rdf["disha_pref"].map({"disha": 1, "tie": 0, "random": -1})

    corr = rdf[["llm_diff", "human_score"]].corr().iloc[0, 1]
    print(f"  Pearson correlation (LLM diff vs human pref): {corr:.3f}")

    # When LLM says DISHA is much better (diff > 1), do humans agree?
    big_diff = rdf[rdf["llm_diff"] > 1.0]
    if len(big_diff) > 0:
        agree = (big_diff["disha_pref"] == "disha").mean()
        print(f"  When LLM diff > 1.0: humans agree {agree:.1%} (n={len(big_diff)})")

    small_diff = rdf[rdf["llm_diff"].abs() < 0.5]
    if len(small_diff) > 0:
        tie_rate = (small_diff["disha_pref"] == "tie").mean()
        print(f"  When LLM diff < 0.5: tie rate {tie_rate:.1%} (n={len(small_diff)})")

    # Timing
    if "time_ms" in rdf.columns and rdf["time_ms"].notna().any():
        times = rdf["time_ms"].dropna() / 1000
        print(f"\n--- Timing ---")
        print(f"  Mean time per pair: {times.mean():.1f}s")
        print(f"  Median: {times.median():.1f}s")
        print(f"  Total time: {times.sum()/60:.0f} minutes")

    # Paper-ready summary
    print(f"\n{'='*60}")
    print(f"  PAPER-READY CLAIM")
    print(f"{'='*60}")
    print(f"\n  'In human evaluation ({total} paired comparisons,")
    if len(annotators) >= 2:
        print(f"   {len(annotators)} annotators, kappa={kappa:.2f}),")
    print(f"   DISHA-routed responses were preferred {disha_wins/total*100:.0f}% of the time")
    print(f"   vs {random_wins/total*100:.0f}% for random prompting ({ties/total*100:.0f}% ties).")
    if non_tie > 0:
        print(f"   Excluding ties, DISHA wins {disha_wins/non_tie*100:.0f}% of head-to-head comparisons.")
    print(f"   Human preferences correlate with LLM-judge scores (r={corr:.2f}).'")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
