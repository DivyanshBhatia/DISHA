#!/usr/bin/env python3
from __future__ import annotations
"""
run_pilot.py — DISHA (दिशा) Pilot Test Orchestrator

DISHA: Difficulty-Informed Sensitivity-aware Hierarchical Adaptive
       Prompt Routing via Concept Graphs

Usage:
    # Full pilot (with real data + API calls)
    python run_pilot.py --config configs/pilot_config.yaml

    # Dry run with synthetic data (no API calls, tests the pipeline)
    python run_pilot.py --config configs/pilot_config.yaml --synthetic --skip-generation --skip-judge

    # Generate synthetic data only
    python run_pilot.py --generate-synthetic --output data/synthetic.jsonl

    # Resume interrupted run (uses checkpoints automatically)
    python run_pilot.py --config configs/pilot_config.yaml

    # Skip generation, only run evaluation on existing responses
    python run_pilot.py --config configs/pilot_config.yaml --skip-generation

    # Skip judge evaluation (saves API cost during debugging)
    python run_pilot.py --config configs/pilot_config.yaml --skip-judge
"""

import os
import sys
import json
import time
import argparse
import logging
from pathlib import Path
from datetime import datetime

import yaml
import numpy as np
import pandas as pd

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.data_loader import (
    load_and_prepare,
    save_synthetic_data,
    build_cluster_index,
    load_conversations,
    validate_conversations,
)
from src.prompt_runner import run_pilot_generation, estimate_cost
from src.evaluator import PilotEvaluator, compute_behavioral_features_batch
from src.sensitivity import (
    compute_quality_variance,
    compute_behavioral_variance,
    compute_pss_per_query,
    aggregate_pss_per_cluster,
    compute_concept_similarity_matrix,
    morans_i_test,
    compute_best_prompt_per_cluster,
    compute_prompt_consistency,
    kruskal_wallis_test,
)
from src.visualizer import generate_all_figures


# ── Logging ──
def setup_logging(output_dir: str):
    log_dir = Path(output_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"pilot_{timestamp}.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(str(log_file)),
        ],
    )
    return logging.getLogger(__name__)


# ── Template Loading ──
def load_templates(template_path: str = "prompts/templates.json") -> list[dict]:
    with open(template_path) as f:
        data = json.load(f)
    templates = data["templates"]
    logging.getLogger(__name__).info(f"Loaded {len(templates)} prompt templates")
    return templates


# ── Main Pipeline ──
def run_pilot(args):
    # Load config
    with open(args.config) as f:
        config = yaml.safe_load(f)

    output_dir = config.get("output", {}).get("dir", "outputs")
    logger = setup_logging(output_dir)
    logger.info(f"{'='*60}")
    logger.info(f"  DISHA (दिशा) Pilot Test")
    logger.info(f"  Difficulty-Informed Sensitivity-aware Hierarchical")
    logger.info(f"  Adaptive Prompt Routing via Concept Graphs")
    logger.info(f"  Config: {args.config}")
    logger.info(f"  Started: {datetime.now().isoformat()}")
    logger.info(f"{'='*60}")

    # Use synthetic data if requested
    if args.synthetic:
        logger.info("Using SYNTHETIC data (for pipeline testing)")
        synth_path = Path("data/synthetic.jsonl")
        if not synth_path.exists():
            save_synthetic_data(str(synth_path))
        config["data"]["conversation_file"] = str(synth_path)

    # ───────────────────────────────────────────
    # STEP 1: Load Data & Select Clusters
    # ───────────────────────────────────────────
    logger.info("\n" + "="*50)
    logger.info("STEP 1: Loading data and selecting clusters")
    logger.info("="*50)

    queries_df, cluster_ids = load_and_prepare(config)
    logger.info(f"Selected clusters: {cluster_ids}")
    logger.info(f"Total queries: {len(queries_df)}")

    # Save query sample
    queries_path = Path(output_dir) / "pilot_queries.csv"
    queries_df.to_csv(queries_path, index=False)
    logger.info(f"Saved query sample to {queries_path}")

    # Load templates
    templates = load_templates()

    # Cost estimate
    cost = estimate_cost(
        num_queries=len(queries_df),
        num_prompts=len(templates),
        model=config["llm"]["model"],
    )
    logger.info(f"\nCost Estimate:")
    for k, v in cost.items():
        logger.info(f"  {k}: {v}")

    # ───────────────────────────────────────────
    # STEP 2: Generate Responses
    # ───────────────────────────────────────────
    if not args.skip_generation:
        logger.info("\n" + "="*50)
        logger.info("STEP 2: Generating responses (API calls)")
        logger.info("="*50)

        responses_df = run_pilot_generation(config, queries_df, templates)
        responses_path = Path(output_dir) / config["output"].get("responses_file", "pilot_responses.jsonl")
        logger.info(f"Generated {len(responses_df)} responses")
    else:
        logger.info("\n" + "="*50)
        logger.info("STEP 2: SKIPPED (loading existing responses)")
        logger.info("="*50)

        checkpoint_path = Path(output_dir) / "checkpoint_responses.jsonl"
        if checkpoint_path.exists():
            records = []
            with open(checkpoint_path) as f:
                for line in f:
                    records.append(json.loads(line.strip()))
            responses_df = pd.DataFrame(records)
            logger.info(f"Loaded {len(responses_df)} existing responses")
        else:
            logger.error(f"No checkpoint found at {checkpoint_path}. Run without --skip-generation first.")
            sys.exit(1)

    # Filter out errors
    error_mask = responses_df["response_text"].str.startswith("[ERROR", na=True)
    num_errors = error_mask.sum()
    if num_errors > 0:
        logger.warning(f"Found {num_errors} error responses ({num_errors/len(responses_df)*100:.1f}%)")
    responses_clean = responses_df[~error_mask].copy()
    responses_clean = responses_clean.reset_index(drop=True)

    # ───────────────────────────────────────────
    # STEP 3: Evaluation
    # ───────────────────────────────────────────
    logger.info("\n" + "="*50)
    logger.info("STEP 3: Multi-dimensional evaluation")
    logger.info("="*50)

    # 3a. Behavioral features (fast, no API)
    logger.info("3a. Extracting behavioral features...")
    behavioral_df = compute_behavioral_features_batch(responses_clean)
    behavioral_df.to_csv(Path(output_dir) / "behavioral_features.csv", index=False)

    # 3b. Semantic similarity (local SBERT model)
    logger.info("3b. Computing semantic embeddings and similarity...")
    from src.evaluator import SemanticEvaluator
    sem_eval = SemanticEvaluator(config.get("evaluation", {}).get("sbert_model", "all-MiniLM-L6-v2"))
    embeddings = sem_eval.encode_responses(responses_clean)
    semantic_df = sem_eval.compute_pairwise_similarity(embeddings, responses_clean)
    semantic_df.to_csv(Path(output_dir) / "semantic_similarity.csv", index=False)

    # 3c. LLM-as-judge (API calls)
    if not args.skip_judge:
        logger.info("3c. Running LLM-as-judge evaluation...")
        import asyncio
        from src.evaluator import JudgeEvaluator
        judge = JudgeEvaluator(config)
        judge_df = asyncio.run(judge.evaluate_batch(responses_clean))
        judge_df.to_csv(Path(output_dir) / "judge_scores.csv", index=False)
    else:
        logger.info("3c. SKIPPED judge evaluation")
        judge_path = Path(output_dir) / "judge_scores.csv"
        if judge_path.exists():
            judge_df = pd.read_csv(judge_path)
            logger.info(f"Loaded {len(judge_df)} existing judge scores")
        else:
            # Generate synthetic judge scores for pipeline testing
            logger.info("Generating synthetic judge scores for pipeline testing...")
            rng = np.random.RandomState(config.get("seed", 42))
            judge_records = []
            for _, row in responses_clean.iterrows():
                base = 5 + rng.normal(0, 1.5)
                judge_records.append({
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
            judge_df = pd.DataFrame(judge_records)
            judge_df.to_csv(Path(output_dir) / "judge_scores.csv", index=False)

    # ───────────────────────────────────────────
    # STEP 4: PSS Computation
    # ───────────────────────────────────────────
    logger.info("\n" + "="*50)
    logger.info("STEP 4: Computing Prompt Sensitivity Scores")
    logger.info("="*50)

    # Quality variance
    quality_var_df = compute_quality_variance(judge_df)
    logger.info(f"Quality variance computed for {len(quality_var_df)} (cluster, query) pairs")

    # Behavioral variance
    behavioral_var_df = compute_behavioral_variance(behavioral_df)
    logger.info(f"Behavioral variance computed for {len(behavioral_var_df)} pairs")

    # PSS per query
    pss_weights = config.get("evaluation", {}).get("pss_weights", {
        "quality_variance": 0.4,
        "semantic_variance": 0.3,
        "behavioral_variance": 0.3,
    })
    pss_query_df = compute_pss_per_query(quality_var_df, semantic_df, behavioral_var_df, pss_weights)
    pss_query_df.to_csv(Path(output_dir) / "pss_per_query.csv", index=False)

    # PSS per cluster
    cluster_pss = aggregate_pss_per_cluster(pss_query_df)
    cluster_pss.to_csv(Path(output_dir) / config["output"].get("pss_file", "pilot_pss_scores.csv"), index=False)

    # ───────────────────────────────────────────
    # STEP 5: Statistical Tests (GO/NO-GO)
    # ───────────────────────────────────────────
    logger.info("\n" + "="*50)
    logger.info("STEP 5: Statistical Tests (GO/NO-GO)")
    logger.info("="*50)

    # Build concept similarity matrix for Moran's I
    conversations = load_conversations(config["data"]["conversation_file"])
    conversations = validate_conversations(conversations)
    clusters_dict = build_cluster_index(conversations)

    sim_matrix = compute_concept_similarity_matrix(cluster_ids, clusters_dict)

    # Moran's I test
    pss_values = np.array([
        cluster_pss[cluster_pss["cluster_id"] == cid]["pss_mean"].values[0]
        if cid in cluster_pss["cluster_id"].values else 0.0
        for cid in cluster_ids
    ])

    morans_result = morans_i_test(pss_values, sim_matrix, num_permutations=999)

    # Save Moran's I result
    with open(Path(output_dir) / "morans_i_result.json", "w") as f:
        json.dump(morans_result, f, indent=2)

    # Kruskal-Wallis test
    kw_result = kruskal_wallis_test(judge_df)
    with open(Path(output_dir) / "kruskal_wallis_result.json", "w") as f:
        json.dump(kw_result, f, indent=2)

    # Best prompt per cluster
    best_prompt_df = compute_best_prompt_per_cluster(judge_df)
    best_prompt_df.to_csv(Path(output_dir) / "best_prompt_per_cluster.csv", index=False)

    # Prompt consistency
    prompt_consistency_df = compute_prompt_consistency(judge_df)
    prompt_consistency_df.to_csv(Path(output_dir) / "prompt_consistency.csv", index=False)

    # ───────────────────────────────────────────
    # STEP 6: Visualizations
    # ───────────────────────────────────────────
    logger.info("\n" + "="*50)
    logger.info("STEP 6: Generating visualizations")
    logger.info("="*50)

    fig_dir = Path(output_dir) / "figures"
    generate_all_figures(
        cluster_pss=cluster_pss,
        judge_df=judge_df,
        best_prompt_df=best_prompt_df,
        morans_result=morans_result,
        kw_result=kw_result,
        output_dir=str(fig_dir),
    )

    # ───────────────────────────────────────────
    # STEP 7: Summary Report
    # ───────────────────────────────────────────
    logger.info("\n" + "="*60)
    logger.info("PILOT TEST SUMMARY")
    logger.info("="*60)

    summary = {
        "timestamp": datetime.now().isoformat(),
        "config": args.config,
        "data": {
            "total_queries": len(queries_df),
            "clusters_tested": len(cluster_ids),
            "queries_per_cluster": config["pilot"]["queries_per_cluster"],
            "prompt_templates": len(templates),
            "total_generations": len(responses_df),
            "error_rate": f"{num_errors/len(responses_df)*100:.1f}%",
        },
        "pss_summary": {
            "mean": round(cluster_pss["pss_mean"].mean(), 4),
            "std": round(cluster_pss["pss_mean"].std(), 4),
            "min": round(cluster_pss["pss_mean"].min(), 4),
            "max": round(cluster_pss["pss_mean"].max(), 4),
            "low_sensitivity_pct": f"{(cluster_pss['sensitivity_level']=='low').mean()*100:.1f}%",
            "medium_sensitivity_pct": f"{(cluster_pss['sensitivity_level']=='medium').mean()*100:.1f}%",
            "high_sensitivity_pct": f"{(cluster_pss['sensitivity_level']=='high').mean()*100:.1f}%",
        },
        "statistical_tests": {
            "morans_i": morans_result,
            "kruskal_wallis": kw_result,
        },
        "verdict": {
            "go": morans_result["significant"] and kw_result["significant"],
            "reasoning": (
                "PROCEED with DISHA — sensitivity clusters in concept space"
                if morans_result["significant"] and kw_result["significant"]
                else "RECONSIDER — see interpretation below"
            ),
            "morans_interpretation": morans_result["interpretation"],
            "kw_interpretation": kw_result["interpretation"],
        },
        "best_prompts": best_prompt_df.to_dict("records"),
    }

    # Save summary
    with open(Path(output_dir) / "pilot_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    # Print verdict
    logger.info(f"\n  Model: {config['llm']['model']}")
    logger.info(f"  Clusters: {len(cluster_ids)}")
    logger.info(f"  Queries: {len(queries_df)}")
    logger.info(f"  Responses: {len(responses_df)}")
    logger.info(f"\n  PSS: mean={summary['pss_summary']['mean']}, std={summary['pss_summary']['std']}")
    logger.info(f"  Low sensitivity:  {summary['pss_summary']['low_sensitivity_pct']}")
    logger.info(f"  Medium:           {summary['pss_summary']['medium_sensitivity_pct']}")
    logger.info(f"  High sensitivity: {summary['pss_summary']['high_sensitivity_pct']}")
    logger.info(f"\n  Moran's I: {morans_result['morans_i']} (p={morans_result['p_value']})")
    logger.info(f"  Kruskal-Wallis: H={kw_result['statistic']} (p={kw_result['p_value']})")

    verdict = "✓ GO — PROCEED" if summary["verdict"]["go"] else "✗ NO-GO — RECONSIDER"
    logger.info(f"\n{'='*60}")
    logger.info(f"  VERDICT: {verdict}")
    logger.info(f"{'='*60}")
    logger.info(f"\n  Results saved to: {output_dir}/")
    logger.info(f"  Dashboard: {fig_dir}/00_pilot_dashboard.png")

    return summary


# ── CLI ──
def main():
    parser = argparse.ArgumentParser(
        description="DISHA (दिशा) Pilot Test — Sensitivity-Aware Hierarchical Prompt Routing",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--config", default="configs/pilot_config.yaml", help="Config file path")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic data for testing")
    parser.add_argument("--skip-generation", action="store_true", help="Skip LLM generation (use existing)")
    parser.add_argument("--skip-judge", action="store_true", help="Skip LLM-as-judge evaluation")
    parser.add_argument("--generate-synthetic", action="store_true", help="Only generate synthetic data")
    parser.add_argument("--output", default="data/synthetic.jsonl", help="Synthetic data output path")

    args = parser.parse_args()

    if args.generate_synthetic:
        logging.basicConfig(level=logging.INFO)
        save_synthetic_data(args.output)
        return

    run_pilot(args)


if __name__ == "__main__":
    main()
