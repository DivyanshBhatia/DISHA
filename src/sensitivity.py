from __future__ import annotations
"""
sensitivity.py — Prompt Sensitivity Score (PSS) computation and spatial analysis for DISHA.

Core contribution: Measuring and analyzing how prompt sensitivity distributes
across concept clusters.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import pdist, squareform
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════
# 1. Prompt Sensitivity Score (PSS) Computation
# ═══════════════════════════════════════════════════

def compute_quality_variance(judge_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute quality score variance across prompts, per (cluster, query).
    
    High variance = quality depends heavily on prompt choice = sensitive.
    """
    grouped = judge_df.groupby(["cluster_id", "query_idx"])["overall"].agg(
        quality_mean="mean",
        quality_std="std",
        quality_min="min",
        quality_max="max",
        quality_range=lambda x: x.max() - x.min(),
        quality_cv=lambda x: x.std() / max(x.mean(), 0.01),  # coeff of variation
    ).reset_index()

    return grouped


def compute_behavioral_variance(behavioral_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute behavioral feature variance across prompts, per (cluster, query).
    
    High variance = response style changes a lot with prompt = sensitive.
    """
    feature_cols = [
        "response_length", "word_count", "code_block_ratio",
        "list_structure_ratio", "hedge_word_ratio", "question_ratio",
        "avg_sentence_length", "paragraph_count",
    ]

    # Normalize features to [0, 1] range before computing variance
    scaler = StandardScaler()
    available_cols = [c for c in feature_cols if c in behavioral_df.columns]

    if not available_cols:
        logger.warning("No behavioral feature columns found!")
        return pd.DataFrame()

    behavioral_df = behavioral_df.copy()
    behavioral_df[available_cols] = scaler.fit_transform(
        behavioral_df[available_cols].fillna(0)
    )

    # Compute variance per (cluster, query) across prompts
    results = []
    grouped = behavioral_df.groupby(["cluster_id", "query_idx"])

    for (cid, qidx), group in grouped:
        if len(group) < 2:
            continue

        feature_vars = {}
        for col in available_cols:
            feature_vars[f"{col}_var"] = group[col].var()

        # Aggregate: mean variance across all behavioral features
        all_vars = [v for v in feature_vars.values() if not np.isnan(v)]
        feature_vars["behavioral_variance_mean"] = np.mean(all_vars) if all_vars else 0.0

        feature_vars["cluster_id"] = cid
        feature_vars["query_idx"] = qidx
        results.append(feature_vars)

    return pd.DataFrame(results)


def compute_pss_per_query(
    quality_var_df: pd.DataFrame,
    semantic_sim_df: pd.DataFrame,
    behavioral_var_df: pd.DataFrame,
    weights: Optional[dict] = None,
) -> pd.DataFrame:
    """
    Compute Prompt Sensitivity Score (PSS) for each (cluster, query) pair.
    
    PSS = w_q * quality_variance + w_s * semantic_variance + w_b * behavioral_variance
    
    All components are normalized to [0, 1] before combining.
    """
    if weights is None:
        weights = {
            "quality_variance": 0.4,
            "semantic_variance": 0.3,
            "behavioral_variance": 0.3,
        }

    # Merge all signals
    merge_keys = ["cluster_id", "query_idx"]

    merged = quality_var_df[merge_keys + ["quality_cv", "quality_range"]].copy()

    if not semantic_sim_df.empty:
        merged = merged.merge(
            semantic_sim_df[merge_keys + ["semantic_variance"]],
            on=merge_keys, how="left",
        )
    else:
        merged["semantic_variance"] = 0.0

    if not behavioral_var_df.empty:
        merged = merged.merge(
            behavioral_var_df[merge_keys + ["behavioral_variance_mean"]],
            on=merge_keys, how="left",
        )
    else:
        merged["behavioral_variance_mean"] = 0.0

    merged = merged.fillna(0)

    # Normalize each component to [0, 1] using min-max
    for col, new_col in [
        ("quality_cv", "quality_norm"),
        ("semantic_variance", "semantic_norm"),
        ("behavioral_variance_mean", "behavioral_norm"),
    ]:
        vals = merged[col].values
        vmin, vmax = vals.min(), vals.max()
        if vmax > vmin:
            merged[new_col] = (vals - vmin) / (vmax - vmin)
        else:
            merged[new_col] = 0.0

    # Compute PSS
    merged["pss"] = (
        weights["quality_variance"] * merged["quality_norm"] +
        weights["semantic_variance"] * merged["semantic_norm"] +
        weights["behavioral_variance"] * merged["behavioral_norm"]
    )

    logger.info(f"PSS computed for {len(merged)} (cluster, query) pairs")
    logger.info(f"  PSS range: [{merged['pss'].min():.3f}, {merged['pss'].max():.3f}]")
    logger.info(f"  PSS mean: {merged['pss'].mean():.3f}, std: {merged['pss'].std():.3f}")

    return merged


def aggregate_pss_per_cluster(pss_query_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate query-level PSS to cluster-level PSS.
    
    This is the key output: one PSS score per concept cluster.
    """
    cluster_pss = pss_query_df.groupby("cluster_id").agg(
        pss_mean=("pss", "mean"),
        pss_std=("pss", "std"),
        pss_median=("pss", "median"),
        pss_q25=("pss", lambda x: x.quantile(0.25)),
        pss_q75=("pss", lambda x: x.quantile(0.75)),
        quality_cv_mean=("quality_cv", "mean"),
        quality_range_mean=("quality_range", "mean"),
        semantic_variance_mean=("semantic_norm", "mean"),
        behavioral_variance_mean=("behavioral_norm", "mean"),
        num_queries=("pss", "count"),
    ).reset_index()

    # Classify sensitivity level
    thresholds = cluster_pss["pss_mean"].quantile([0.33, 0.67])
    low_thresh = thresholds.iloc[0]
    high_thresh = thresholds.iloc[1]

    cluster_pss["sensitivity_level"] = pd.cut(
        cluster_pss["pss_mean"],
        bins=[-np.inf, low_thresh, high_thresh, np.inf],
        labels=["low", "medium", "high"],
    )

    logger.info(f"\n{'='*50}")
    logger.info(f"CLUSTER-LEVEL PSS SUMMARY")
    logger.info(f"{'='*50}")
    logger.info(f"  Clusters: {len(cluster_pss)}")
    logger.info(f"  PSS mean: {cluster_pss['pss_mean'].mean():.3f}")
    logger.info(f"  PSS std:  {cluster_pss['pss_mean'].std():.3f}")
    logger.info(f"  Sensitivity distribution:")
    for level in ["low", "medium", "high"]:
        count = (cluster_pss["sensitivity_level"] == level).sum()
        pct = count / len(cluster_pss) * 100
        logger.info(f"    {level}: {count} clusters ({pct:.1f}%)")
    logger.info(f"{'='*50}")

    return cluster_pss


# ═══════════════════════════════════════════════════
# 2. Spatial Autocorrelation (Moran's I)
# ═══════════════════════════════════════════════════

def compute_concept_similarity_matrix(
    cluster_ids: list[str],
    conversations_by_cluster: dict[str, list[dict]],
) -> np.ndarray:
    """
    Build concept-based similarity matrix between clusters.
    Uses Jaccard similarity of top concept sets.
    """
    n = len(cluster_ids)
    sim_matrix = np.zeros((n, n))

    # Get concept sets per cluster
    cluster_concepts = {}
    for cid in cluster_ids:
        concepts = set()
        for conv in conversations_by_cluster.get(cid, []):
            concepts.update(conv.get("concepts", []))
        cluster_concepts[cid] = concepts

    for i in range(n):
        for j in range(n):
            if i == j:
                sim_matrix[i, j] = 1.0
            else:
                ci = cluster_concepts.get(cluster_ids[i], set())
                cj = cluster_concepts.get(cluster_ids[j], set())
                intersection = len(ci & cj)
                union = len(ci | cj)
                sim_matrix[i, j] = intersection / max(union, 1)

    return sim_matrix


def morans_i_test(
    pss_values: np.ndarray,
    weight_matrix: np.ndarray,
    num_permutations: int = 999,
) -> dict:
    """
    Compute Moran's I statistic for spatial autocorrelation.
    
    Tests whether PSS values cluster spatially in concept space.
    
    H0: PSS is randomly distributed across clusters (no spatial pattern)
    H1: PSS exhibits spatial autocorrelation (clusters with similar concepts
        have similar sensitivity)
    
    This is the GO/NO-GO test for the paper's core hypothesis.
    
    Args:
        pss_values: PSS scores per cluster (n,)
        weight_matrix: Spatial weight matrix (n, n) — concept similarity
        num_permutations: Number of permutations for significance testing
    
    Returns:
        dict with Moran's I statistic, expected I, z-score, and p-value
    """
    n = len(pss_values)
    assert weight_matrix.shape == (n, n)

    # Row-standardize weights
    W = weight_matrix.copy()
    np.fill_diagonal(W, 0)  # No self-loops
    row_sums = W.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1  # Avoid division by zero
    W = W / row_sums

    # Center values
    y = pss_values - pss_values.mean()
    
    # Total sum of weights
    S0 = W.sum()

    # Moran's I
    numerator = n * (y @ W @ y)
    denominator = S0 * (y @ y)

    if denominator == 0:
        logger.warning("Moran's I: denominator is zero (no variance in PSS)")
        return {
            "morans_i": 0.0,
            "expected_i": -1.0 / (n - 1),
            "z_score": 0.0,
            "p_value": 1.0,
            "significant": False,
            "interpretation": "NO VARIANCE — all clusters have same sensitivity",
        }

    I_observed = numerator / denominator
    I_expected = -1.0 / (n - 1)

    # Permutation test for significance
    I_permuted = np.zeros(num_permutations)
    rng = np.random.RandomState(42)
    
    for k in range(num_permutations):
        perm = rng.permutation(y)
        num_perm = n * (perm @ W @ perm)
        den_perm = S0 * (perm @ perm)
        I_permuted[k] = num_perm / den_perm if den_perm != 0 else 0.0

    # Z-score and p-value
    I_mean = I_permuted.mean()
    I_std = I_permuted.std()

    if I_std > 0:
        z_score = (I_observed - I_mean) / I_std
    else:
        z_score = 0.0

    # Two-tailed p-value
    p_value = (np.abs(I_permuted - I_mean) >= np.abs(I_observed - I_mean)).mean()

    significant = p_value < 0.05

    # Interpretation
    if not significant:
        interpretation = (
            "NOT SIGNIFICANT (p >= 0.05) — PSS does NOT cluster spatially. "
            "The core hypothesis is NOT supported. Consider pivoting."
        )
    elif I_observed > I_expected:
        interpretation = (
            f"POSITIVE autocorrelation (p = {p_value:.4f}) — "
            "Similar concept clusters have similar prompt sensitivity. "
            "CORE HYPOTHESIS SUPPORTED. Proceed with DISHA."
        )
    else:
        interpretation = (
            f"NEGATIVE autocorrelation (p = {p_value:.4f}) — "
            "Neighboring clusters have OPPOSITE sensitivity levels. "
            "Unexpected but still spatially structured. Investigate further."
        )

    result = {
        "morans_i": round(float(I_observed), 4),
        "expected_i": round(float(I_expected), 4),
        "z_score": round(float(z_score), 4),
        "p_value": round(float(p_value), 4),
        "significant": bool(significant),
        "num_permutations": num_permutations,
        "interpretation": interpretation,
    }

    logger.info(f"\n{'='*60}")
    logger.info(f"MORAN'S I TEST (GO/NO-GO)")
    logger.info(f"{'='*60}")
    logger.info(f"  Moran's I:    {result['morans_i']}")
    logger.info(f"  Expected I:   {result['expected_i']}")
    logger.info(f"  Z-score:      {result['z_score']}")
    logger.info(f"  P-value:      {result['p_value']}")
    logger.info(f"  Significant:  {result['significant']}")
    logger.info(f"  {result['interpretation']}")
    logger.info(f"{'='*60}")

    return result


# ═══════════════════════════════════════════════════
# 3. Additional Analyses
# ═══════════════════════════════════════════════════

def compute_best_prompt_per_cluster(
    judge_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    For each cluster, find the best prompt template based on mean quality.
    Also compute how much the best prompt beats the worst prompt.
    """
    cluster_prompt_scores = judge_df.groupby(
        ["cluster_id", "prompt_id"]
    )["overall"].mean().reset_index()

    results = []
    for cid, group in cluster_prompt_scores.groupby("cluster_id"):
        best = group.loc[group["overall"].idxmax()]
        worst = group.loc[group["overall"].idxmin()]
        results.append({
            "cluster_id": cid,
            "best_prompt_id": best["prompt_id"],
            "best_prompt_score": best["overall"],
            "worst_prompt_id": worst["prompt_id"],
            "worst_prompt_score": worst["overall"],
            "best_worst_gap": best["overall"] - worst["overall"],
            "prompt_quality_std": group["overall"].std(),
        })

    return pd.DataFrame(results)


def compute_prompt_consistency(
    judge_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    How consistent is each prompt across different clusters?
    
    A good "universal" prompt has low variance across clusters.
    """
    prompt_stats = judge_df.groupby("prompt_id")["overall"].agg(
        mean_score="mean",
        std_score="std",
        min_score="min",
        max_score="max",
    ).reset_index()

    prompt_stats["cv"] = prompt_stats["std_score"] / prompt_stats["mean_score"].clip(0.01)
    prompt_stats = prompt_stats.sort_values("mean_score", ascending=False)

    logger.info(f"\nPrompt Consistency Ranking:")
    for _, row in prompt_stats.iterrows():
        logger.info(
            f"  {row['prompt_id']:25s}  mean={row['mean_score']:.2f}  "
            f"std={row['std_score']:.2f}  cv={row['cv']:.3f}"
        )

    return prompt_stats


def kruskal_wallis_test(
    judge_df: pd.DataFrame,
) -> dict:
    """
    Test if prompt choice significantly affects quality (across all clusters).
    
    H0: All prompts produce the same quality distribution
    H1: At least one prompt is different
    """
    groups = []
    prompt_ids = judge_df["prompt_id"].unique()

    for pid in prompt_ids:
        scores = judge_df[judge_df["prompt_id"] == pid]["overall"].values
        groups.append(scores)

    stat, p_value = stats.kruskal(*groups)

    result = {
        "statistic": round(float(stat), 4),
        "p_value": round(float(p_value), 6),
        "num_prompts": len(prompt_ids),
        "significant": p_value < 0.05,
        "interpretation": (
            "Prompt choice SIGNIFICANTLY affects quality (p < 0.05)"
            if p_value < 0.05 else
            "Prompt choice does NOT significantly affect quality (p >= 0.05)"
        ),
    }

    logger.info(f"\nKruskal-Wallis test: H={stat:.2f}, p={p_value:.6f}")
    logger.info(f"  {result['interpretation']}")

    return result
