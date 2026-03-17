from __future__ import annotations
"""
mismatch_analysis.py — Core analysis for DISHA v2 mismatch avoidance framing.

Builds compatibility matrices, avoidance sets, and runs routing evaluation.
Uses pilot data or scaled-up data.
"""

import json
import logging
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════
# 1. Compatibility Matrix
# ═══════════════════════════════════════════════════

def build_compatibility_matrix(judge_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build the (cluster x prompt) quality matrix M[c,p].
    This is the core data structure for avoidance routing.
    """
    matrix = judge_df.groupby(["cluster_id", "prompt_id"])["overall"].agg(
        mean="mean", std="std", count="count",
        q25=lambda x: x.quantile(0.25),
        q75=lambda x: x.quantile(0.75),
    ).reset_index()

    # Pivot to wide format
    wide = matrix.pivot(index="cluster_id", columns="prompt_id", values="mean")

    logger.info("Compatibility matrix: %d clusters x %d prompts", *wide.shape)
    logger.info("  Quality range: %.2f - %.2f", wide.values.min(), wide.values.max())
    logger.info("  Overall mean: %.2f", wide.values.mean())

    return wide


# ═══════════════════════════════════════════════════
# 2. Avoidance Sets
# ═══════════════════════════════════════════════════

def build_avoidance_sets(
    compat_matrix: pd.DataFrame,
    method: str = "relative_best",
    threshold: float = 2.0,
) -> dict:
    """
    Build per-cluster avoidance sets.

    Methods:
        "fixed": Avoid if M[c,p] < threshold (absolute score)
        "relative_mean": Avoid if M[c,p] < cluster_mean - threshold * cluster_std
        "relative_best": Avoid if M[c,p] < Best(c) - threshold (points below best)

    Returns dict: {cluster_id: {avoid: [...], safe: [...], best: str, worst: str, gap: float}}
    """
    results = {}

    for cid in compat_matrix.index:
        row = compat_matrix.loc[cid]
        best_prompt = row.idxmax()
        best_score = row.max()
        worst_prompt = row.idxmin()
        worst_score = row.min()
        mean_score = row.mean()
        std_score = row.std()

        # Determine avoidance threshold
        if method == "fixed":
            cutoff = threshold
        elif method == "relative_mean":
            cutoff = mean_score - threshold * std_score
        elif method == "relative_best":
            cutoff = best_score - threshold
        else:
            raise ValueError("Unknown method: %s" % method)

        avoid = [p for p in row.index if row[p] < cutoff]
        safe = [p for p in row.index if row[p] >= cutoff]

        results[cid] = {
            "avoid": avoid,
            "safe": safe,
            "best": best_prompt,
            "best_score": float(best_score),
            "worst": worst_prompt,
            "worst_score": float(worst_score),
            "gap": float(best_score - worst_score),
            "cutoff": float(cutoff),
            "n_avoid": len(avoid),
            "n_safe": len(safe),
            "mean_score": float(mean_score),
        }

    # Summary
    avoid_sizes = [r["n_avoid"] for r in results.values()]
    gaps = [r["gap"] for r in results.values()]

    logger.info("\nAvoidance Sets (method=%s, threshold=%.1f):", method, threshold)
    logger.info("  Prompts avoided per cluster: min=%d, max=%d, mean=%.1f",
                min(avoid_sizes), max(avoid_sizes), np.mean(avoid_sizes))
    logger.info("  Best-worst gap: min=%.2f, max=%.2f, mean=%.2f",
                min(gaps), max(gaps), np.mean(gaps))

    return results


def analyze_avoidance_overlap(avoidance_sets: dict) -> dict:
    """
    Decompose avoidance into universal vs domain-specific.

    Universal: prompts in Avoid(c) for ALL clusters
    Domain-specific: prompts avoided only in some clusters
    """
    all_clusters = list(avoidance_sets.keys())
    n_clusters = len(all_clusters)

    # Count how many clusters avoid each prompt
    avoid_counts = Counter()
    for cid, aset in avoidance_sets.items():
        for p in aset["avoid"]:
            avoid_counts[p] += 1

    universal = [p for p, cnt in avoid_counts.items() if cnt == n_clusters]
    majority = [p for p, cnt in avoid_counts.items()
                if cnt >= n_clusters * 0.7 and p not in universal]
    domain_specific = [p for p, cnt in avoid_counts.items()
                       if cnt < n_clusters * 0.7]

    # Per-cluster domain-specific avoidance
    domain_avoid_per_cluster = {}
    for cid, aset in avoidance_sets.items():
        domain_avoid_per_cluster[cid] = [
            p for p in aset["avoid"] if p in domain_specific
        ]

    result = {
        "universal_avoid": universal,
        "majority_avoid": majority,
        "domain_specific": domain_specific,
        "avoid_counts": dict(avoid_counts.most_common()),
        "universal_pct": len(universal) / max(len(avoid_counts), 1) * 100,
        "domain_specific_pct": len(domain_specific) / max(len(avoid_counts), 1) * 100,
        "domain_avoid_per_cluster": domain_avoid_per_cluster,
    }

    logger.info("\nAvoidance Decomposition:")
    logger.info("  Universal (avoided by ALL clusters): %s", universal)
    logger.info("  Majority (avoided by 70%%+): %s", majority)
    logger.info("  Domain-specific (avoided by <70%%): %s", domain_specific)
    logger.info("  Per-prompt avoid frequency:")
    for p, cnt in avoid_counts.most_common():
        pct = cnt / n_clusters * 100
        logger.info("    %s: %d/%d clusters (%.0f%%)", p, cnt, n_clusters, pct)

    return result


# ═══════════════════════════════════════════════════
# 3. Routing Evaluation
# ═══════════════════════════════════════════════════

def evaluate_routing_strategies(
    judge_df: pd.DataFrame,
    avoidance_sets: dict,
    compat_matrix: pd.DataFrame,
) -> pd.DataFrame:
    """
    Evaluate routing strategies on per-query quality.

    For each query, simulates what quality it would get under each strategy.
    Uses actual judge scores from the pilot/full run.
    """
    # Get per-(cluster, query, prompt) scores
    query_scores = judge_df.groupby(
        ["cluster_id", "query_idx", "prompt_id"]
    )["overall"].mean().reset_index()

    # Pivot: for each (cluster, query), get score per prompt
    query_prompt_scores = query_scores.pivot_table(
        index=["cluster_id", "query_idx"],
        columns="prompt_id",
        values="overall",
    )

    all_prompts = list(compat_matrix.columns)
    rng = np.random.RandomState(42)

    results = []
    for (cid, qidx), row in query_prompt_scores.iterrows():
        cid_str = str(cid)
        available_scores = row.dropna()

        if len(available_scores) == 0:
            continue

        aset = avoidance_sets.get(cid_str, avoidance_sets.get(cid, None))
        if aset is None:
            continue

        # Oracle: best prompt for THIS specific query
        oracle_score = available_scores.max()
        oracle_prompt = available_scores.idxmax()

        # Worst: worst prompt for this query
        worst_score = available_scores.min()

        # Uniform-Best: use the globally best prompt (P12 from pilot)
        global_best = compat_matrix.mean().idxmax()
        uniform_score = available_scores.get(global_best, np.nan)

        # Random-Any: random from all prompts
        random_prompt = rng.choice(list(available_scores.index))
        random_score = available_scores[random_prompt]

        # Random-Safe: random from Safe(c)
        safe_available = [p for p in aset["safe"] if p in available_scores.index]
        if safe_available:
            random_safe_prompt = rng.choice(safe_available)
            random_safe_score = available_scores[random_safe_prompt]
        else:
            random_safe_score = random_score  # fallback

        # DISHA-Best: use Best(c) from profiling
        disha_best_prompt = aset["best"]
        disha_best_score = available_scores.get(disha_best_prompt, np.nan)

        # DISHA-Top3: best of top-3 safe prompts
        safe_ranked = compat_matrix.loc[cid, safe_available].sort_values(ascending=False)
        top3 = safe_ranked.head(3).index.tolist()
        top3_scores = [available_scores.get(p, np.nan) for p in top3]
        disha_top3_score = np.nanmax(top3_scores) if top3_scores else disha_best_score

        results.append({
            "cluster_id": cid,
            "query_idx": qidx,
            "oracle": oracle_score,
            "worst": worst_score,
            "uniform_best": uniform_score,
            "random_any": random_score,
            "random_safe": random_safe_score,
            "disha_best": disha_best_score,
            "disha_top3": disha_top3_score,
            "oracle_prompt": oracle_prompt,
            "quality_range": oracle_score - worst_score,
        })

    results_df = pd.DataFrame(results)

    # Summary
    strategies = ["oracle", "uniform_best", "disha_best", "disha_top3",
                  "random_safe", "random_any", "worst"]

    logger.info("\n" + "=" * 60)
    logger.info("ROUTING EVALUATION RESULTS")
    logger.info("=" * 60)

    for s in strategies:
        vals = results_df[s].dropna()
        logger.info("  %-15s  mean=%.3f  std=%.3f  min=%.2f  max=%.2f",
                    s, vals.mean(), vals.std(), vals.min(), vals.max())

    # Key comparisons
    disha_vs_random = results_df["disha_best"].mean() - results_df["random_any"].mean()
    disha_vs_uniform = results_df["disha_best"].mean() - results_df["uniform_best"].mean()
    avoidance_gain = results_df["random_safe"].mean() - results_df["random_any"].mean()
    selection_gain = results_df["disha_best"].mean() - results_df["random_safe"].mean()

    logger.info("\n  Key comparisons:")
    logger.info("    DISHA-Best vs Random-Any:      +%.3f (total routing gain)", disha_vs_random)
    logger.info("    DISHA-Best vs Uniform-Best:     %+.3f (gain over best-universal)", disha_vs_uniform)
    logger.info("    Random-Safe vs Random-Any:      +%.3f (avoidance-only gain)", avoidance_gain)
    logger.info("    DISHA-Best vs Random-Safe:      +%.3f (selection-on-top-of-avoidance)", selection_gain)
    logger.info("    Avoidance fraction of total:    %.0f%%", avoidance_gain / max(disha_vs_random, 0.001) * 100)

    logger.info("=" * 60)

    return results_df


def stratified_analysis(routing_results: pd.DataFrame) -> pd.DataFrame:
    """
    Break down routing gains by query difficulty quartiles.
    Bottom-25% queries (worst under random) should show largest routing gains.
    """
    df = routing_results.copy()

    # Quartiles based on Random-Any score
    df["quartile"] = pd.qcut(df["random_any"], q=4,
                             labels=["Q1 (worst)", "Q2", "Q3", "Q4 (best)"])

    strategies = ["oracle", "uniform_best", "disha_best", "disha_top3",
                  "random_safe", "random_any"]

    summary = df.groupby("quartile")[strategies].mean()

    logger.info("\nStratified Analysis (by Random-Any quartile):")
    logger.info(summary.round(3).to_string())

    # Key finding: DISHA gain by quartile
    for q in summary.index:
        gain = summary.loc[q, "disha_best"] - summary.loc[q, "random_any"]
        logger.info("  %s: DISHA gain = +%.3f", q, gain)

    return summary


# ═══════════════════════════════════════════════════
# 4. Prompt Preference Divergence
# ═══════════════════════════════════════════════════

def compute_preference_divergence(compat_matrix: pd.DataFrame) -> pd.DataFrame:
    """
    Compute pairwise Kendall's tau between cluster prompt rankings.
    Low tau = different preferences = routing adds value.
    """
    from itertools import combinations

    clusters = compat_matrix.index.tolist()
    results = []

    for c1, c2 in combinations(clusters, 2):
        r1 = compat_matrix.loc[c1].rank()
        r2 = compat_matrix.loc[c2].rank()
        tau, p = stats.kendalltau(r1, r2)
        results.append({
            "cluster_1": c1, "cluster_2": c2,
            "kendall_tau": tau, "p_value": p,
        })

    div_df = pd.DataFrame(results)

    logger.info("\nPrompt Preference Divergence:")
    logger.info("  Kendall's tau: mean=%.3f, std=%.3f, min=%.3f, max=%.3f",
                div_df["kendall_tau"].mean(), div_df["kendall_tau"].std(),
                div_df["kendall_tau"].min(), div_df["kendall_tau"].max())
    logger.info("  Pairs with tau < 0.5 (different prefs): %d/%d (%.0f%%)",
                (div_df["kendall_tau"] < 0.5).sum(), len(div_df),
                (div_df["kendall_tau"] < 0.5).mean() * 100)

    return div_df


# ═══════════════════════════════════════════════════
# 5. ANOVA: Cluster x Prompt Interaction
# ═══════════════════════════════════════════════════

def two_way_anova(judge_df: pd.DataFrame) -> dict:
    """
    Two-way ANOVA: cluster (factor A) x prompt (factor B) on quality.
    Significant interaction = different clusters respond differently to prompts.
    """
    from scipy.stats import f_oneway

    # Simplified: test interaction by checking if prompt effect differs by cluster
    clusters = judge_df["cluster_id"].unique()
    prompts = judge_df["prompt_id"].unique()

    # Per-cluster prompt rankings
    rankings = {}
    for cid in clusters:
        sub = judge_df[judge_df["cluster_id"] == cid]
        prompt_means = sub.groupby("prompt_id")["overall"].mean()
        rankings[cid] = prompt_means.rank().values

    # Test if rankings differ across clusters (Friedman-like)
    rank_matrix = np.array(list(rankings.values()))
    if rank_matrix.shape[0] >= 3:
        # Friedman test across clusters
        friedman_stat, friedman_p = stats.friedmanchisquare(
            *[rank_matrix[:, i] for i in range(rank_matrix.shape[1])]
        )
    else:
        friedman_stat, friedman_p = 0, 1.0

    # Main effects
    # Prompt effect
    prompt_groups = [judge_df[judge_df["prompt_id"] == p]["overall"].values for p in prompts]
    f_prompt, p_prompt = f_oneway(*prompt_groups)

    # Cluster effect
    cluster_groups = [judge_df[judge_df["cluster_id"] == c]["overall"].values for c in clusters]
    f_cluster, p_cluster = f_oneway(*cluster_groups)

    result = {
        "prompt_effect": {"F": round(float(f_prompt), 2), "p": float(p_prompt)},
        "cluster_effect": {"F": round(float(f_cluster), 2), "p": float(p_cluster)},
        "interaction_friedman": {"chi2": round(float(friedman_stat), 2), "p": float(friedman_p)},
    }

    logger.info("\nTwo-Way Analysis:")
    logger.info("  Prompt main effect:  F=%.2f, p=%.6f %s",
                f_prompt, p_prompt, "(significant)" if p_prompt < 0.05 else "")
    logger.info("  Cluster main effect: F=%.2f, p=%.6f %s",
                f_cluster, p_cluster, "(significant)" if p_cluster < 0.05 else "")
    logger.info("  Interaction (Friedman): chi2=%.2f, p=%.6f %s",
                friedman_stat, friedman_p, "(significant)" if friedman_p < 0.05 else "")

    return result


# ═══════════════════════════════════════════════════
# 6. Full Analysis Pipeline
# ═══════════════════════════════════════════════════

def run_full_mismatch_analysis(
    judge_df: pd.DataFrame,
    output_dir: str = "outputs",
    avoidance_threshold: float = 2.0,
    avoidance_method: str = "relative_best",
) -> dict:
    """Run the complete mismatch avoidance analysis pipeline."""

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    logger.info("\n" + "=" * 60)
    logger.info("DISHA MISMATCH AVOIDANCE ANALYSIS")
    logger.info("=" * 60)

    # 1. Compatibility matrix
    logger.info("\n--- Step 1: Compatibility Matrix ---")
    compat = build_compatibility_matrix(judge_df)
    compat.to_csv(out / "compatibility_matrix.csv")

    # 2. Avoidance sets
    logger.info("\n--- Step 2: Avoidance Sets ---")
    avoidance = build_avoidance_sets(compat, method=avoidance_method, threshold=avoidance_threshold)
    with open(out / "avoidance_sets.json", "w") as f:
        json.dump(avoidance, f, indent=2, default=str)

    # 3. Avoidance decomposition
    logger.info("\n--- Step 3: Avoidance Decomposition ---")
    decomp = analyze_avoidance_overlap(avoidance)
    with open(out / "avoidance_decomposition.json", "w") as f:
        json.dump(decomp, f, indent=2, default=str)

    # 4. Routing evaluation
    logger.info("\n--- Step 4: Routing Evaluation ---")
    routing_results = evaluate_routing_strategies(judge_df, avoidance, compat)
    routing_results.to_csv(out / "routing_results.csv", index=False)

    # 5. Stratified analysis
    logger.info("\n--- Step 5: Stratified Analysis ---")
    stratified = stratified_analysis(routing_results)
    stratified.to_csv(out / "stratified_results.csv")

    # 6. Preference divergence
    logger.info("\n--- Step 6: Preference Divergence ---")
    divergence = compute_preference_divergence(compat)
    divergence.to_csv(out / "preference_divergence.csv", index=False)

    # 7. ANOVA
    logger.info("\n--- Step 7: Statistical Tests ---")
    anova = two_way_anova(judge_df)
    with open(out / "anova_results.json", "w") as f:
        json.dump(anova, f, indent=2)

    # 8. Mismatch magnitude summary
    logger.info("\n--- Step 8: Mismatch Magnitude ---")
    per_query_range = judge_df.groupby(["cluster_id", "query_idx"])["overall"].agg(
        ["min", "max"]).reset_index()
    per_query_range["range"] = per_query_range["max"] - per_query_range["min"]

    mismatch_summary = {
        "n_queries": len(per_query_range),
        "quality_range_mean": round(per_query_range["range"].mean(), 3),
        "quality_range_median": round(per_query_range["range"].median(), 3),
        "quality_range_std": round(per_query_range["range"].std(), 3),
        "pct_range_gt_2": round((per_query_range["range"] > 2.0).mean() * 100, 1),
        "pct_range_gt_3": round((per_query_range["range"] > 3.0).mean() * 100, 1),
        "asymmetry_ratio": round(
            (routing_results["random_safe"].mean() - routing_results["random_any"].mean()) /
            max(routing_results["disha_best"].mean() - routing_results["random_safe"].mean(), 0.001),
            1
        ),
    }
    with open(out / "mismatch_summary.json", "w") as f:
        json.dump(mismatch_summary, f, indent=2)

    logger.info("\n  Mismatch magnitude:")
    logger.info("    Mean quality range: %.2f points", mismatch_summary["quality_range_mean"])
    logger.info("    Queries with >2pt range: %.1f%%", mismatch_summary["pct_range_gt_2"])
    logger.info("    Queries with >3pt range: %.1f%%", mismatch_summary["pct_range_gt_3"])
    logger.info("    Asymmetry ratio (avoid/select): %.1fx", mismatch_summary["asymmetry_ratio"])

    return {
        "compat_matrix": compat,
        "avoidance_sets": avoidance,
        "decomposition": decomp,
        "routing_results": routing_results,
        "stratified": stratified,
        "divergence": divergence,
        "anova": anova,
        "mismatch_summary": mismatch_summary,
    }
