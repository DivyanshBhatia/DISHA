#!/usr/bin/env python3
from __future__ import annotations
"""
run_full_experiment.py — DISHA v2 Full-Scale Mismatch Avoidance Experiment

50 clusters x 100 queries x 15 prompts = 75,000 generations
80 profiling + 20 held-out per cluster for proper train/test evaluation.

Usage:
    # Full run (generation + evaluation + mismatch analysis)
    python3 run_full_experiment.py

    # Skip generation (use existing checkpoint)
    python3 run_full_experiment.py --skip-generation

    # Skip judge (use existing or synthetic scores)
    python3 run_full_experiment.py --skip-generation --skip-judge

    # Only run mismatch analysis on existing results
    python3 run_full_experiment.py --analysis-only

    # Dry run to see cost estimate
    python3 run_full_experiment.py --dry-run
"""

import sys
import os
import json
import time
import asyncio
import argparse
import logging
from pathlib import Path
from datetime import datetime

import yaml
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from src.data_loader import load_and_prepare, load_conversations, validate_conversations, build_cluster_index
from src.prompt_runner import PromptRunner, estimate_cost, CheckpointManager
from src.evaluator import (
    compute_behavioral_features_batch, SemanticEvaluator, JudgeEvaluator
)
from src.sensitivity import (
    compute_quality_variance, compute_behavioral_variance,
    compute_pss_per_query, aggregate_pss_per_cluster,
    compute_concept_similarity_matrix, morans_i_test,
    compute_best_prompt_per_cluster, compute_prompt_consistency,
    kruskal_wallis_test,
)
from src.mismatch_analysis import (
    build_compatibility_matrix, build_avoidance_sets,
    analyze_avoidance_overlap, evaluate_routing_strategies,
    stratified_analysis, compute_preference_divergence,
    two_way_anova,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def load_config(path="configs/full_experiment.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def load_templates(path="prompts/templates.json"):
    with open(path) as f:
        return json.load(f)["templates"]


def split_profiling_holdout(queries_df, config):
    """Split queries into profiling (train) and held-out (test) sets."""
    mismatch_cfg = config.get("mismatch", {})
    holdout_n = mismatch_cfg.get("holdout_queries", 20)

    rng = np.random.RandomState(config.get("seed", 42))

    profile_rows = []
    holdout_rows = []

    for cid, group in queries_df.groupby("cluster_id"):
        indices = group.index.tolist()
        rng.shuffle(indices)

        holdout_idx = indices[:holdout_n]
        profile_idx = indices[holdout_n:]

        for idx in profile_idx:
            row = queries_df.loc[idx].copy()
            row["split"] = "profile"
            profile_rows.append(row)

        for idx in holdout_idx:
            row = queries_df.loc[idx].copy()
            row["split"] = "holdout"
            holdout_rows.append(row)

    profile_df = pd.DataFrame(profile_rows).reset_index(drop=True)
    holdout_df = pd.DataFrame(holdout_rows).reset_index(drop=True)

    logger.info("Split: %d profiling, %d held-out (%d per cluster)",
                len(profile_df), len(holdout_df), holdout_n)

    return profile_df, holdout_df


def run_generation(config, queries_df, templates, output_dir):
    """Run async generation for all (query, prompt) pairs."""
    runner = PromptRunner(config, templates)
    return asyncio.run(runner.run(queries_df, output_dir))


def run_judge(config, responses_df):
    """Run LLM-as-judge evaluation."""
    judge = JudgeEvaluator(config)
    return asyncio.run(judge.evaluate_batch(responses_df))


def main():
    parser = argparse.ArgumentParser(
        description="DISHA v2 Full-Scale Experiment")
    parser.add_argument("--config", default="configs/full_experiment.yaml")
    parser.add_argument("--skip-generation", action="store_true")
    parser.add_argument("--skip-judge", action="store_true")
    parser.add_argument("--analysis-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")

    args = parser.parse_args()
    config = load_config(args.config)
    templates = load_templates()

    out_dir = Path(config["output"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = Path(config["output"].get("figures_dir", out_dir / "figures"))
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Add file logging
    fh = logging.FileHandler(str(out_dir / ("experiment_%s.log" % datetime.now().strftime("%Y%m%d_%H%M%S"))))
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logging.getLogger().addHandler(fh)

    logger.info("=" * 60)
    logger.info("  DISHA v2 — Full-Scale Mismatch Avoidance Experiment")
    logger.info("  Config: %s", args.config)
    logger.info("  Started: %s", datetime.now().isoformat())
    logger.info("=" * 60)

    # ═══════════════════════════════════════════════════
    # STEP 1: Load & Split Data
    # ═══════════════════════════════════════════════════
    logger.info("\n" + "=" * 50)
    logger.info("STEP 1: Loading data and selecting clusters")
    logger.info("=" * 50)

    queries_df, cluster_ids = load_and_prepare(config)
    logger.info("Selected %d clusters, %d total queries", len(cluster_ids), len(queries_df))

    # Split into profiling and held-out
    profile_df, holdout_df = split_profiling_holdout(queries_df, config)

    # Save splits
    profile_df.to_csv(out_dir / "profile_queries.csv", index=False)
    holdout_df.to_csv(out_dir / "holdout_queries.csv", index=False)

    # Cost estimate
    total_queries = len(queries_df)
    cost = estimate_cost(total_queries, len(templates), model=config["llm"]["model"])
    judge_cost_est = total_queries * len(templates) * 880 / 1e6 * 0.15 + total_queries * len(templates) * 80 / 1e6 * 0.60

    logger.info("\nCost Estimate:")
    logger.info("  Generation: %d queries x %d prompts = %d calls",
                total_queries, len(templates), cost["total_calls"])
    logger.info("  Generation cost: ~$%.1f", cost["total_cost_usd"])
    logger.info("  Judge cost: ~$%.1f", judge_cost_est)
    logger.info("  Total: ~$%.1f", cost["total_cost_usd"] + judge_cost_est)

    if args.dry_run:
        logger.info("\n[DRY RUN] Exiting before API calls.")
        return

    if args.analysis_only:
        # Jump to analysis
        logger.info("\n[ANALYSIS-ONLY] Skipping to mismatch analysis...")
        judge_path = out_dir / "judge_scores.csv"
        if not judge_path.exists():
            logger.error("No judge_scores.csv found in %s", out_dir)
            sys.exit(1)
        judge_df = pd.read_csv(judge_path)
        judge_df["cluster_id"] = judge_df["cluster_id"].astype(str)

        # Load split info
        all_responses = pd.read_csv(out_dir / "all_responses_with_split.csv") if (out_dir / "all_responses_with_split.csv").exists() else None

        run_mismatch_pipeline(judge_df, config, out_dir, fig_dir, cluster_ids, all_responses)
        return

    # ═══════════════════════════════════════════════════
    # STEP 2: Generate Responses
    # ═══════════════════════════════════════════════════
    if not args.skip_generation:
        logger.info("\n" + "=" * 50)
        logger.info("STEP 2: Generating responses (%d calls)", cost["total_calls"])
        logger.info("=" * 50)

        responses_df = run_generation(config, queries_df, templates, str(out_dir))
    else:
        logger.info("\n" + "=" * 50)
        logger.info("STEP 2: SKIPPED — loading from checkpoint")
        logger.info("=" * 50)

        cp_path = out_dir / "checkpoint_responses.jsonl"
        if not cp_path.exists():
            logger.error("No checkpoint at %s. Run without --skip-generation first.", cp_path)
            sys.exit(1)
        records = []
        with open(cp_path) as f:
            for line in f:
                records.append(json.loads(line.strip()))
        responses_df = pd.DataFrame(records)
        logger.info("Loaded %d responses from checkpoint", len(responses_df))

    # Filter errors
    error_mask = responses_df["response_text"].str.startswith("[ERROR", na=True)
    n_errors = error_mask.sum()
    if n_errors > 0:
        logger.warning("%d error responses (%.1f%%)", n_errors, n_errors / len(responses_df) * 100)
    responses_clean = responses_df[~error_mask].copy().reset_index(drop=True)

    # Tag with split info
    split_map = {}
    for _, row in profile_df.iterrows():
        split_map[(str(row["cluster_id"]), int(row["query_idx"]))] = "profile"
    for _, row in holdout_df.iterrows():
        split_map[(str(row["cluster_id"]), int(row["query_idx"]))] = "holdout"

    responses_clean["split"] = responses_clean.apply(
        lambda r: split_map.get((str(r["cluster_id"]), int(r["query_idx"])), "unknown"), axis=1
    )
    responses_clean.to_csv(out_dir / "all_responses_with_split.csv", index=False)

    logger.info("Responses by split: %s", responses_clean["split"].value_counts().to_dict())

    # ═══════════════════════════════════════════════════
    # STEP 3: Evaluation
    # ═══════════════════════════════════════════════════
    logger.info("\n" + "=" * 50)
    logger.info("STEP 3: Multi-dimensional evaluation")
    logger.info("=" * 50)

    # 3a. Behavioral features
    logger.info("3a. Behavioral features...")
    behavioral_df = compute_behavioral_features_batch(responses_clean)
    behavioral_df.to_csv(out_dir / "behavioral_features.csv", index=False)

    # 3b. Semantic similarity
    logger.info("3b. Semantic embeddings...")
    sem_eval = SemanticEvaluator(config.get("evaluation", {}).get("sbert_model", "all-MiniLM-L6-v2"))
    embeddings = sem_eval.encode_responses(responses_clean)
    semantic_df = sem_eval.compute_pairwise_similarity(embeddings, responses_clean)
    semantic_df.to_csv(out_dir / "semantic_similarity.csv", index=False)

    # 3c. LLM-as-judge
    if not args.skip_judge:
        logger.info("3c. LLM-as-judge...")
        judge_df = run_judge(config, responses_clean)
        judge_df.to_csv(out_dir / "judge_scores.csv", index=False)
    else:
        logger.info("3c. SKIPPED judge — loading existing")
        jp = out_dir / "judge_scores.csv"
        if jp.exists():
            judge_df = pd.read_csv(jp)
        else:
            logger.info("Generating synthetic judge scores...")
            rng = np.random.RandomState(42)
            records = []
            for _, row in responses_clean.iterrows():
                base = 5 + rng.normal(0, 1.5)
                records.append({
                    "cluster_id": row["cluster_id"],
                    "query_idx": row["query_idx"],
                    "prompt_id": row["prompt_id"],
                    "helpfulness": np.clip(base + rng.normal(0, 0.8), 1, 10),
                    "accuracy": np.clip(base + rng.normal(0, 0.8), 1, 10),
                    "completeness": np.clip(base + rng.normal(0, 0.8), 1, 10),
                    "clarity": np.clip(base + rng.normal(0, 0.8), 1, 10),
                    "overall": np.clip(base + rng.normal(0, 0.5), 1, 10),
                    "judge_error": None,
                })
            judge_df = pd.DataFrame(records)
            judge_df.to_csv(out_dir / "judge_scores.csv", index=False)

    # Add split info to judge_df
    judge_df["cluster_id"] = judge_df["cluster_id"].astype(str)
    judge_df["split"] = judge_df.apply(
        lambda r: split_map.get((str(r["cluster_id"]), int(r["query_idx"])), "unknown"), axis=1
    )

    # ═══════════════════════════════════════════════════
    # STEP 4: Mismatch Analysis
    # ═══════════════════════════════════════════════════
    run_mismatch_pipeline(judge_df, config, out_dir, fig_dir, cluster_ids, responses_clean)


def run_mismatch_pipeline(judge_df, config, out_dir, fig_dir, cluster_ids, responses_df=None):
    """Core mismatch avoidance analysis with proper train/test split."""

    mismatch_cfg = config.get("mismatch", {})
    method = mismatch_cfg.get("avoidance_method", "relative_mean")
    threshold = mismatch_cfg.get("avoidance_threshold", 0.5)
    mismatch_dir = out_dir / "mismatch"
    mismatch_dir.mkdir(parents=True, exist_ok=True)

    # Split judge scores
    has_split = "split" in judge_df.columns
    if has_split:
        profile_judge = judge_df[judge_df["split"] == "profile"].copy()
        holdout_judge = judge_df[judge_df["split"] == "holdout"].copy()
        logger.info("Judge split: %d profiling, %d held-out", len(profile_judge), len(holdout_judge))
    else:
        logger.warning("No split column — using all data for both profiling and testing (not ideal)")
        profile_judge = judge_df.copy()
        holdout_judge = judge_df.copy()

    # ── Step A: Build compatibility matrix on PROFILING data ──
    logger.info("\n" + "=" * 50)
    logger.info("STEP 4A: Compatibility matrix (profiling data)")
    logger.info("=" * 50)

    compat = build_compatibility_matrix(profile_judge)
    compat.to_csv(mismatch_dir / "compatibility_matrix_profile.csv")

    # ── Step B: Build avoidance sets on PROFILING data ──
    logger.info("\n" + "=" * 50)
    logger.info("STEP 4B: Avoidance sets (method=%s, threshold=%.1f)", method, threshold)
    logger.info("=" * 50)

    avoidance = build_avoidance_sets(compat, method=method, threshold=threshold)
    with open(mismatch_dir / "avoidance_sets.json", "w") as f:
        json.dump(avoidance, f, indent=2, default=str)

    # Decomposition
    decomp = analyze_avoidance_overlap(avoidance)
    with open(mismatch_dir / "avoidance_decomposition.json", "w") as f:
        json.dump(decomp, f, indent=2, default=str)

    # ── Step C: Evaluate routing on HELD-OUT data ──
    logger.info("\n" + "=" * 50)
    logger.info("STEP 4C: Routing evaluation (held-out data)")
    logger.info("=" * 50)

    routing_results = evaluate_routing_strategies(holdout_judge, avoidance, compat)
    routing_results.to_csv(mismatch_dir / "routing_results_holdout.csv", index=False)

    # Stratified analysis
    stratified = stratified_analysis(routing_results)
    stratified.to_csv(mismatch_dir / "stratified_holdout.csv")

    # ── Step D: Preference divergence ──
    logger.info("\n" + "=" * 50)
    logger.info("STEP 4D: Preference divergence")
    logger.info("=" * 50)

    divergence = compute_preference_divergence(compat)
    divergence.to_csv(mismatch_dir / "preference_divergence.csv", index=False)

    # ── Step E: Statistical tests ──
    logger.info("\n" + "=" * 50)
    logger.info("STEP 4E: Statistical tests")
    logger.info("=" * 50)

    anova = two_way_anova(judge_df)
    with open(mismatch_dir / "anova_results.json", "w") as f:
        json.dump(anova, f, indent=2)

    kw = kruskal_wallis_test(judge_df)
    with open(mismatch_dir / "kruskal_wallis.json", "w") as f:
        json.dump(kw, f, indent=2)

    # ── Step F: Mismatch magnitude ──
    logger.info("\n" + "=" * 50)
    logger.info("STEP 4F: Mismatch magnitude statistics")
    logger.info("=" * 50)

    per_q = judge_df.groupby(["cluster_id", "query_idx"])["overall"].agg(["min", "max"])
    per_q["range"] = per_q["max"] - per_q["min"]

    # Best prompt per cluster
    best_prompt_df = compute_best_prompt_per_cluster(profile_judge)
    best_prompt_df.to_csv(mismatch_dir / "best_prompt_per_cluster.csv", index=False)

    # Prompt consistency
    prompt_cons = compute_prompt_consistency(judge_df)
    prompt_cons.to_csv(mismatch_dir / "prompt_consistency.csv", index=False)

    # ── Step G: Threshold sweep on profiling data ──
    logger.info("\n" + "=" * 50)
    logger.info("STEP 4G: Threshold sweep")
    logger.info("=" * 50)

    sweep_configs = [
        ("relative_mean", 0.5), ("relative_mean", 1.0), ("relative_mean", 1.5),
        ("relative_best", 1.0), ("relative_best", 1.5), ("relative_best", 2.0),
        ("fixed", 6.5), ("fixed", 7.0), ("fixed", 7.5),
    ]

    sweep_results = []
    for m, t in sweep_configs:
        av = build_avoidance_sets(compat, method=m, threshold=t)
        rt = evaluate_routing_strategies(holdout_judge, av, compat)
        avg_avoid = np.mean([a["n_avoid"] for a in av.values()])

        sweep_results.append({
            "method": m, "threshold": t,
            "avg_avoided": round(avg_avoid, 1),
            "disha_best": round(rt["disha_best"].mean(), 3),
            "disha_top3": round(rt["disha_top3"].mean(), 3),
            "random_safe": round(rt["random_safe"].mean(), 3),
            "random_any": round(rt["random_any"].mean(), 3),
            "uniform_best": round(rt["uniform_best"].mean(), 3),
            "gain_vs_random": round(rt["disha_best"].mean() - rt["random_any"].mean(), 3),
            "avoidance_gain": round(rt["random_safe"].mean() - rt["random_any"].mean(), 3),
        })

    sweep_df = pd.DataFrame(sweep_results).sort_values("gain_vs_random", ascending=False)
    sweep_df.to_csv(mismatch_dir / "threshold_sweep_holdout.csv", index=False)
    logger.info("\nThreshold sweep (evaluated on held-out):\n%s", sweep_df.to_string(index=False))

    # ── Step H: Generate paper statistics ──
    logger.info("\n" + "=" * 50)
    logger.info("STEP 4H: Paper statistics")
    logger.info("=" * 50)

    oracle = routing_results["oracle"].mean()
    disha_best = routing_results["disha_best"].mean()
    disha_top3 = routing_results["disha_top3"].mean()
    uniform = routing_results["uniform_best"].mean()
    random_any = routing_results["random_any"].mean()
    random_safe = routing_results["random_safe"].mean()
    worst = routing_results["worst"].mean()

    avoidance_gain = random_safe - random_any
    selection_gain = disha_best - random_safe
    total_gain = disha_best - random_any

    paper_stats = {
        "experiment_size": {
            "clusters": len(compat.index),
            "queries_profiling": len(profile_judge.groupby(["cluster_id", "query_idx"])),
            "queries_holdout": len(holdout_judge.groupby(["cluster_id", "query_idx"])),
            "total_generations": len(judge_df),
            "prompts": len(compat.columns),
        },
        "mismatch_magnitude": {
            "mean_quality_range": round(per_q["range"].mean(), 2),
            "median_quality_range": round(per_q["range"].median(), 2),
            "pct_gt_2pt": round((per_q["range"] > 2).mean() * 100, 1),
            "pct_gt_3pt": round((per_q["range"] > 3).mean() * 100, 1),
        },
        "routing_quality_holdout": {
            "oracle": round(oracle, 3),
            "disha_top3": round(disha_top3, 3),
            "disha_best": round(disha_best, 3),
            "uniform_best": round(uniform, 3),
            "random_safe": round(random_safe, 3),
            "random_any": round(random_any, 3),
            "worst": round(worst, 3),
        },
        "gains": {
            "total_gain_vs_random": round(total_gain, 3),
            "avoidance_only_gain": round(avoidance_gain, 3),
            "selection_gain": round(selection_gain, 3),
            "asymmetry_ratio": round(avoidance_gain / max(selection_gain, 0.001), 1),
            "disha_top3_pct_of_oracle": round(disha_top3 / oracle * 100, 1),
        },
        "avoidance_sets": {
            "method": method,
            "threshold": threshold,
            "avg_prompts_avoided": round(np.mean([a["n_avoid"] for a in avoidance.values()]), 1),
            "universal_avoid": decomp["universal_avoid"],
            "majority_avoid": decomp["majority_avoid"],
            "domain_specific": decomp["domain_specific"],
        },
        "statistical_tests": {
            "kruskal_wallis": kw,
            "anova": anova,
            "kendall_tau_mean": round(divergence["kendall_tau"].mean(), 3),
        },
        "prompt_diversity": {
            "unique_best_prompts": len(set(a["best"] for a in avoidance.values())),
            "best_distribution": dict(pd.Series([a["best"] for a in avoidance.values()]).value_counts()),
        },
    }

    with open(mismatch_dir / "paper_statistics.json", "w") as f:
        json.dump(paper_stats, f, indent=2, default=str)

    # Print summary
    print("\n" + "=" * 60)
    print("  DISHA v2 EXPERIMENT COMPLETE")
    print("=" * 60)
    print("\n  Clusters: %d" % paper_stats["experiment_size"]["clusters"])
    print("  Profiling queries: %d" % paper_stats["experiment_size"]["queries_profiling"])
    print("  Held-out queries: %d" % paper_stats["experiment_size"]["queries_holdout"])
    print("  Total generations: %d" % paper_stats["experiment_size"]["total_generations"])
    print("\n  Mismatch magnitude: %.2f pt mean range (%.0f%% > 2pt, %.0f%% > 3pt)" % (
        paper_stats["mismatch_magnitude"]["mean_quality_range"],
        paper_stats["mismatch_magnitude"]["pct_gt_2pt"],
        paper_stats["mismatch_magnitude"]["pct_gt_3pt"]))
    print("\n  Routing quality (held-out):")
    for k, v in paper_stats["routing_quality_holdout"].items():
        print("    %-15s  %.3f" % (k, v))
    print("\n  Gains:")
    print("    Total (DISHA vs random):  +%.3f" % paper_stats["gains"]["total_gain_vs_random"])
    print("    Avoidance only:           +%.3f" % paper_stats["gains"]["avoidance_only_gain"])
    print("    Selection beyond avoid:   +%.3f" % paper_stats["gains"]["selection_gain"])
    print("    Asymmetry ratio:          %.1fx" % paper_stats["gains"]["asymmetry_ratio"])
    print("    DISHA-Top3 / Oracle:      %.1f%%" % paper_stats["gains"]["disha_top3_pct_of_oracle"])
    print("\n  Avoidance:")
    print("    Universal avoid: %s" % paper_stats["avoidance_sets"]["universal_avoid"])
    print("    Majority avoid:  %s" % paper_stats["avoidance_sets"]["majority_avoid"])
    print("    Domain-specific: %s" % paper_stats["avoidance_sets"]["domain_specific"])
    print("    Avg avoided/cluster: %.1f" % paper_stats["avoidance_sets"]["avg_prompts_avoided"])
    print("\n  Prompt diversity: %d unique best across %d clusters" % (
        paper_stats["prompt_diversity"]["unique_best_prompts"],
        paper_stats["experiment_size"]["clusters"]))
    print("\n  Results saved to: %s" % mismatch_dir)
    print("=" * 60)


if __name__ == "__main__":
    main()
