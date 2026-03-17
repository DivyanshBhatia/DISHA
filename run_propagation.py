#!/usr/bin/env python3
from __future__ import annotations
"""
run_propagation.py — Run zero-shot avoidance propagation experiments.

Requires: completed mismatch analysis (avoidance_sets.json + compatibility_matrix.csv)

Usage:
    # Run all propagation experiments
    python3 run_propagation.py

    # Run on pilot data
    python3 run_propagation.py --data-dir outputs/mismatch

    # Run on full experiment data
    python3 run_propagation.py --data-dir outputs_full/mismatch

    # Quick test with fewer trials
    python3 run_propagation.py --n-trials 3 --k-values 5,10

    # Single method only
    python3 run_propagation.py --method neighbor_voting
    python3 run_propagation.py --method classifier
    python3 run_propagation.py --method gnn
"""

import sys
import json
import argparse
import logging
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from src.propagation import (
    ConceptGraph,
    NeighborVotingPropagator,
    ConceptFeatureClassifier,
    GNNPropagator,
    leave_k_out_evaluation,
    compare_propagation_methods,
)
from src.mismatch_analysis import build_compatibility_matrix, build_avoidance_sets

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_conversations_by_cluster(data_file: str) -> dict:
    """Load conversations grouped by cluster."""
    clusters = defaultdict(list)
    with open(data_file) as f:
        for line in f:
            conv = json.loads(line.strip())
            cid = str(conv["cluster_id"])
            clusters[cid].append(conv)
    logger.info("Loaded conversations for %d clusters", len(clusters))
    return dict(clusters)


def main():
    parser = argparse.ArgumentParser(
        description="DISHA — Zero-Shot Avoidance Propagation Experiments")
    parser.add_argument("--data-dir", default="outputs_full/mismatch",
                        help="Dir containing avoidance_sets.json + compatibility_matrix*.csv")
    parser.add_argument("--conversations", default="data/sharegpt_with_concepts.jsonl",
                        help="Conversations JSONL for building concept graph")
    parser.add_argument("--judge-scores", default=None,
                        help="Judge scores CSV (auto-detected from data-dir parent)")
    parser.add_argument("--templates", default="prompts/templates.json")
    parser.add_argument("--output-dir", default=None,
                        help="Output dir (default: data-dir/propagation)")
    parser.add_argument("--k-values", default="5,10,15,20",
                        help="Comma-separated K values for leave-K-out")
    parser.add_argument("--n-trials", type=int, default=10)
    parser.add_argument("--method", default="all",
                        choices=["all", "neighbor_voting", "classifier", "gnn"])

    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir) if args.output_dir else data_dir / "propagation"
    output_dir.mkdir(parents=True, exist_ok=True)
    k_values = [int(k) for k in args.k_values.split(",")]

    # ── Load Data ──
    logger.info("=" * 60)
    logger.info("DISHA — Zero-Shot Avoidance Propagation")
    logger.info("=" * 60)

    # Load avoidance sets
    avoidance_path = data_dir / "avoidance_sets.json"
    if not avoidance_path.exists():
        # Try profile version
        avoidance_path = data_dir / "avoidance_sets.json"
    if not avoidance_path.exists():
        logger.error("No avoidance_sets.json found in %s", data_dir)
        logger.error("Run mismatch analysis first: python3 run_mismatch_analysis.py")
        sys.exit(1)

    with open(avoidance_path) as f:
        avoidance_sets = json.load(f)
    logger.info("Loaded avoidance sets for %d clusters", len(avoidance_sets))

    # Load compatibility matrix
    compat_path = data_dir / "compatibility_matrix_profile.csv"
    if not compat_path.exists():
        compat_path = data_dir / "compatibility_matrix.csv"
    if not compat_path.exists():
        logger.error("No compatibility matrix found in %s", data_dir)
        sys.exit(1)

    compat_matrix = pd.read_csv(compat_path, index_col=0)
    compat_matrix.index = compat_matrix.index.astype(str)
    logger.info("Loaded compatibility matrix: %s", compat_matrix.shape)

    # Load judge scores
    judge_path = args.judge_scores
    if judge_path is None:
        for candidate in [data_dir.parent / "judge_scores.csv",
                         data_dir / "judge_scores.csv",
                         Path("outputs/judge_scores.csv"),
                         Path("outputs_full/judge_scores.csv")]:
            if candidate.exists():
                judge_path = str(candidate)
                break

    if judge_path and Path(judge_path).exists():
        judge_df = pd.read_csv(judge_path)
        judge_df["cluster_id"] = judge_df["cluster_id"].astype(str)
        logger.info("Loaded %d judge scores", len(judge_df))
    else:
        logger.warning("No judge scores found — routing quality eval will be limited")
        judge_df = pd.DataFrame()

    # Load templates
    with open(args.templates) as f:
        templates = json.load(f)["templates"]
    logger.info("Loaded %d templates", len(templates))

    # Load conversations and build concept graph
    logger.info("\nBuilding concept graph...")
    conversations_by_cluster = load_conversations_by_cluster(args.conversations)

    # Filter to only clusters that have avoidance sets
    relevant_clusters = {cid: convs for cid, convs in conversations_by_cluster.items()
                        if cid in avoidance_sets}
    logger.info("Using %d clusters (with avoidance sets) for graph", len(relevant_clusters))

    graph = ConceptGraph(relevant_clusters)

    # ── Run Experiments ──
    all_prompts = list(compat_matrix.columns)

    if args.method == "all":
        logger.info("\nRunning ALL propagation methods...")
        combined, comparison = compare_propagation_methods(
            all_avoidance_sets=avoidance_sets,
            compat_matrix=compat_matrix,
            judge_df=judge_df,
            graph=graph,
            templates=templates,
            output_dir=str(output_dir),
            k_values=k_values,
            n_trials=args.n_trials,
        )
    else:
        # Single method
        if args.method == "neighbor_voting":
            propagator = NeighborVotingPropagator(k=5, vote_threshold=0.6)
        elif args.method == "classifier":
            propagator = ConceptFeatureClassifier(model_type="gradient_boosting")
            propagator._encode_prompt_features(templates)
        elif args.method == "gnn":
            propagator = GNNPropagator(n_layers=2)

        results = leave_k_out_evaluation(
            all_avoidance_sets=avoidance_sets,
            compat_matrix=compat_matrix,
            judge_df=judge_df,
            graph=graph,
            templates=templates,
            propagator=propagator,
            k_values=k_values,
            n_trials=args.n_trials,
        )
        results.to_csv(output_dir / ("%s_results.csv" % args.method), index=False)

        # Summary
        summary = results.groupby("k").agg(
            f1=("f1", "mean"),
            precision=("precision", "mean"),
            recall=("recall", "mean"),
            accuracy=("accuracy", "mean"),
            pred_quality=("pred_best_quality", "mean"),
            quality_gap=("quality_gap", "mean"),
        ).round(3)

        logger.info("\n%s Results:\n%s", args.method, summary.to_string())

    # ── Generate Paper Statistics ──
    logger.info("\n" + "=" * 60)
    logger.info("PROPAGATION PAPER STATISTICS")
    logger.info("=" * 60)

    if args.method == "all":
        # Best method overall
        best = comparison.groupby(["approach", "config"]).agg(
            mean_f1=("f1", "mean"),
            mean_quality_gap=("quality_gap", "mean"),
        ).sort_values("mean_f1", ascending=False)

        best_row = best.iloc[0]
        logger.info("\nBest propagation method: %s", best.index[0])
        logger.info("  Mean F1: %.3f", best_row["mean_f1"])
        logger.info("  Mean quality gap: %.3f (lower is better)", best_row["mean_quality_gap"])

        # How many clusters need probing?
        # Find K where F1 > 0.8
        for k in sorted(k_values):
            k_results = combined[combined["k"] == k]
            mean_f1 = k_results.groupby(["approach", "config"])["f1"].mean().max()
            n_total = len(avoidance_sets)
            pct_probed = (n_total - k) / n_total * 100
            logger.info("  K=%d (%.0f%% probed): best F1=%.3f", k, pct_probed, mean_f1)

    print("\nPropagation results saved to: %s" % output_dir)
    print("\nNext: include these results in Section 4.2 of the paper")


if __name__ == "__main__":
    main()
