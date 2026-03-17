#!/usr/bin/env python3
from __future__ import annotations
"""
run_mismatch_analysis.py — Run DISHA v2 mismatch avoidance analysis.

Works on existing pilot data OR scaled-up data.

Usage:
    # Run on existing pilot data (no new API calls!)
    python run_mismatch_analysis.py

    # Specify paths
    python run_mismatch_analysis.py \
        --judge-scores outputs/judge_scores.csv \
        --output-dir outputs/mismatch

    # Try different avoidance thresholds
    python run_mismatch_analysis.py --threshold 1.5 --method relative_best
    python run_mismatch_analysis.py --threshold 7.0 --method fixed
    python run_mismatch_analysis.py --threshold 1.0 --method relative_mean

    # Run threshold sweep (tests multiple thresholds)
    python run_mismatch_analysis.py --sweep
"""

import sys
import json
import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from src.mismatch_analysis import run_full_mismatch_analysis, build_compatibility_matrix, build_avoidance_sets, evaluate_routing_strategies

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def run_threshold_sweep(judge_df, output_dir):
    """Sweep over avoidance thresholds to find optimal."""
    compat = build_compatibility_matrix(judge_df)
    
    configs = [
        ("relative_best", 1.0), ("relative_best", 1.5), ("relative_best", 2.0),
        ("relative_best", 2.5), ("relative_best", 3.0),
        ("fixed", 6.0), ("fixed", 6.5), ("fixed", 7.0), ("fixed", 7.5),
        ("relative_mean", 0.5), ("relative_mean", 1.0), ("relative_mean", 1.5),
    ]

    results = []
    for method, thresh in configs:
        avoidance = build_avoidance_sets(compat, method=method, threshold=thresh)
        routing = evaluate_routing_strategies(judge_df, avoidance, compat)

        avg_avoid = np.mean([a["n_avoid"] for a in avoidance.values()])
        disha_mean = routing["disha_best"].mean()
        random_mean = routing["random_any"].mean()
        safe_mean = routing["random_safe"].mean()

        results.append({
            "method": method,
            "threshold": thresh,
            "avg_prompts_avoided": round(avg_avoid, 1),
            "disha_best_mean": round(disha_mean, 3),
            "random_any_mean": round(random_mean, 3),
            "random_safe_mean": round(safe_mean, 3),
            "disha_gain_vs_random": round(disha_mean - random_mean, 3),
            "avoidance_gain": round(safe_mean - random_mean, 3),
        })

    sweep_df = pd.DataFrame(results)
    sweep_df = sweep_df.sort_values("disha_gain_vs_random", ascending=False)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    sweep_df.to_csv(out / "threshold_sweep.csv", index=False)

    logger.info("\n" + "=" * 70)
    logger.info("THRESHOLD SWEEP RESULTS")
    logger.info("=" * 70)
    logger.info("\n%s", sweep_df.to_string(index=False))
    logger.info("=" * 70)

    best = sweep_df.iloc[0]
    logger.info("\nBest config: method=%s, threshold=%.1f", best["method"], best["threshold"])
    logger.info("  DISHA gain vs random: +%.3f", best["disha_gain_vs_random"])
    logger.info("  Avoidance-only gain:  +%.3f", best["avoidance_gain"])
    logger.info("  Avg prompts avoided:  %.1f", best["avg_prompts_avoided"])

    return sweep_df


def generate_paper_stats(judge_df, compat, avoidance, routing_results, output_dir):
    """Generate all statistics needed for the paper."""

    stats_out = {}

    # 1. Mismatch magnitude
    per_query = judge_df.groupby(["cluster_id", "query_idx"])["overall"].agg(["min","max"])
    per_query["range"] = per_query["max"] - per_query["min"]
    stats_out["mismatch"] = {
        "mean_range": round(per_query["range"].mean(), 2),
        "median_range": round(per_query["range"].median(), 2),
        "max_range": round(per_query["range"].max(), 2),
        "pct_gt_2pt": round((per_query["range"] > 2).mean() * 100, 1),
        "pct_gt_3pt": round((per_query["range"] > 3).mean() * 100, 1),
    }

    # 2. Asymmetry
    oracle = routing_results["oracle"].mean()
    uniform = routing_results["uniform_best"].mean()
    disha = routing_results["disha_best"].mean()
    random_score = routing_results["random_any"].mean()
    safe = routing_results["random_safe"].mean()
    worst = routing_results["worst"].mean()

    optimization_gain = disha - uniform  # gain from selecting best vs best-universal
    avoidance_gain_val = safe - random_score  # gain from just avoiding bad prompts
    total_gain = disha - random_score

    stats_out["routing"] = {
        "oracle_mean": round(oracle, 3),
        "uniform_best_mean": round(uniform, 3),
        "disha_best_mean": round(disha, 3),
        "random_safe_mean": round(safe, 3),
        "random_any_mean": round(random_score, 3),
        "worst_mean": round(worst, 3),
        "optimization_gain": round(optimization_gain, 3),
        "avoidance_gain": round(avoidance_gain_val, 3),
        "total_gain": round(total_gain, 3),
        "asymmetry_ratio": round(avoidance_gain_val / max(optimization_gain, 0.001), 1),
        "gap_random_to_worst": round(random_score - worst, 3),
    }

    # 3. Best prompt diversity
    best_prompts = {cid: a["best"] for cid, a in avoidance.items()}
    unique_best = len(set(best_prompts.values()))
    stats_out["diversity"] = {
        "unique_best_prompts": unique_best,
        "total_clusters": len(best_prompts),
        "best_prompt_distribution": dict(pd.Series(list(best_prompts.values())).value_counts()),
    }

    # 4. Catastrophic combinations
    catastrophic = []
    for cid in compat.index:
        for pid in compat.columns:
            score = compat.loc[cid, pid]
            if score < 6.5:
                catastrophic.append({
                    "cluster": str(cid),
                    "prompt": pid,
                    "score": round(score, 2),
                    "gap_from_best": round(compat.loc[cid].max() - score, 2),
                })
    catastrophic.sort(key=lambda x: x["score"])
    stats_out["catastrophic_combos"] = catastrophic[:20]  # top 20 worst

    # 5. Universal avoid
    all_avoid = set()
    for a in avoidance.values():
        all_avoid.update(a["avoid"])
    universal = [p for p in all_avoid
                 if all(p in a["avoid"] for a in avoidance.values())]
    stats_out["universal_avoid"] = universal

    # Save
    out = Path(output_dir)
    with open(out / "paper_statistics.json", "w") as f:
        json.dump(stats_out, f, indent=2, default=str)

    # Print key paper claims
    print("\n" + "=" * 60)
    print("  KEY PAPER CLAIMS (copy-paste for writing)")
    print("=" * 60)
    print()
    print("Claim 1 (Mismatch magnitude):")
    print("  'Prompt mismatch causes quality degradation of %.1f points on average" % stats_out["mismatch"]["mean_range"])
    print("   (10-point scale), with %.0f%% of queries experiencing >2-point swings'" % stats_out["mismatch"]["pct_gt_2pt"])
    print()
    print("Claim 2 (Asymmetry):")
    print("  'Avoidance routing recovers +%.2f points, while optimal selection" % stats_out["routing"]["avoidance_gain"])
    print("   adds only +%.2f beyond avoidance — a %.0fx asymmetry'" % (
        stats_out["routing"]["optimization_gain"],
        stats_out["routing"]["asymmetry_ratio"]))
    print()
    print("Claim 3 (Diversity):")
    print("  '%d different prompts are optimal across %d clusters," % (
        stats_out["diversity"]["unique_best_prompts"],
        stats_out["diversity"]["total_clusters"]))
    print("   confirming no single prompt is universally optimal'")
    print()
    print("Claim 4 (Routing gain):")
    print("  'DISHA achieves %.2f mean quality, vs %.2f for random prompting" % (
        stats_out["routing"]["disha_best_mean"],
        stats_out["routing"]["random_any_mean"]))
    print("   (+%.2f), and %.2f for uniform-best (+%.2f)'" % (
        stats_out["routing"]["total_gain"],
        stats_out["routing"]["uniform_best_mean"],
        stats_out["routing"]["optimization_gain"]))
    print()
    print("Claim 5 (Universal avoid):")
    print("  'Prompts %s are catastrophically bad across ALL domains'" % stats_out["universal_avoid"])
    print()
    print("Claim 6 (Catastrophic):")
    if stats_out["catastrophic_combos"]:
        worst_combo = stats_out["catastrophic_combos"][0]
        print("  'The worst combination (%s on cluster %s) scores %.1f," % (
            worst_combo["prompt"], worst_combo["cluster"], worst_combo["score"]))
        print("   a %.1f-point drop from the cluster optimum'" % worst_combo["gap_from_best"])
    print()
    print("=" * 60)

    return stats_out


def main():
    parser = argparse.ArgumentParser(description="DISHA v2 — Mismatch Avoidance Analysis")
    parser.add_argument("--judge-scores", default="outputs/judge_scores.csv")
    parser.add_argument("--output-dir", default="outputs/mismatch")
    parser.add_argument("--threshold", type=float, default=2.0)
    parser.add_argument("--method", default="relative_best",
                        choices=["fixed", "relative_mean", "relative_best"])
    parser.add_argument("--sweep", action="store_true", help="Run threshold sweep")

    args = parser.parse_args()

    # Load judge scores
    judge_path = Path(args.judge_scores)
    if not judge_path.exists():
        logger.error("Judge scores not found at %s", judge_path)
        logger.error("Run the pilot first, or specify path with --judge-scores")
        sys.exit(1)

    judge_df = pd.read_csv(judge_path)
    logger.info("Loaded %d judge scores", len(judge_df))

    # Ensure cluster_id is string for consistency
    judge_df["cluster_id"] = judge_df["cluster_id"].astype(str)

    if args.sweep:
        run_threshold_sweep(judge_df, args.output_dir)
    else:
        # Run full analysis
        results = run_full_mismatch_analysis(
            judge_df, args.output_dir, args.threshold, args.method
        )

        # Generate paper statistics
        generate_paper_stats(
            judge_df,
            results["compat_matrix"],
            results["avoidance_sets"],
            results["routing_results"],
            args.output_dir,
        )


if __name__ == "__main__":
    main()
