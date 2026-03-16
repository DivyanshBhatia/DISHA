"""
visualizer.py — DISHA pilot test visualizations.

Generates all key figures for the pilot analysis.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

logger = logging.getLogger(__name__)

# Style
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#FAFBFC",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
})

COLORS = {
    "low": "#10B981",
    "medium": "#F59E0B",
    "high": "#EF4444",
    "indigo": "#4F46E5",
    "slate": "#64748B",
}


def plot_pss_distribution(
    cluster_pss: pd.DataFrame,
    output_path: str,
):
    """
    Figure 2: PSS distribution histogram.
    Shows whether sensitivity is bimodal/heavy-tailed or uniform.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: Histogram
    ax = axes[0]
    pss_vals = cluster_pss["pss_mean"].values

    ax.hist(pss_vals, bins=20, color=COLORS["indigo"], alpha=0.7, edgecolor="white", linewidth=1.2)
    ax.axvline(pss_vals.mean(), color=COLORS["slate"], linestyle="--", linewidth=1.5, label=f"Mean: {pss_vals.mean():.3f}")
    ax.axvline(np.median(pss_vals), color=COLORS["high"], linestyle=":", linewidth=1.5, label=f"Median: {np.median(pss_vals):.3f}")

    ax.set_xlabel("Prompt Sensitivity Score (PSS)")
    ax.set_ylabel("Number of Clusters")
    ax.set_title("PSS Distribution Across Clusters")
    ax.legend(fontsize=9)

    # Right: Box plots by sensitivity level
    ax = axes[1]
    level_order = ["low", "medium", "high"]
    level_colors = [COLORS[l] for l in level_order]

    data_by_level = []
    for level in level_order:
        vals = cluster_pss[cluster_pss["sensitivity_level"] == level]["pss_mean"].values
        if len(vals) > 0:
            data_by_level.append(vals)
        else:
            data_by_level.append([0])

    bp = ax.boxplot(data_by_level, labels=level_order, patch_artist=True, widths=0.6)
    for patch, color in zip(bp["boxes"], level_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.4)

    ax.set_xlabel("Sensitivity Level")
    ax.set_ylabel("PSS Score")
    ax.set_title("PSS by Sensitivity Category")

    # Add counts
    for i, level in enumerate(level_order):
        count = (cluster_pss["sensitivity_level"] == level).sum()
        ax.text(i + 1, ax.get_ylim()[1] * 0.95, f"n={count}", ha="center", fontsize=10, fontweight="bold")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved: {output_path}")


def plot_sensitivity_heatmap(
    judge_df: pd.DataFrame,
    cluster_pss: pd.DataFrame,
    output_path: str,
):
    """
    Heatmap: clusters (rows) x prompts (columns), colored by quality score.
    Sorted by cluster PSS to show sensitivity gradient.
    """
    # Pivot to (cluster x prompt) matrix
    pivot = judge_df.groupby(["cluster_id", "prompt_id"])["overall"].mean().reset_index()
    matrix = pivot.pivot(index="cluster_id", columns="prompt_id", values="overall")

    # Sort clusters by PSS
    pss_order = cluster_pss.sort_values("pss_mean")["cluster_id"].tolist()
    matrix = matrix.reindex([c for c in pss_order if c in matrix.index])

    fig, ax = plt.subplots(figsize=(16, max(6, len(matrix) * 0.5)))

    sns.heatmap(
        matrix, ax=ax, cmap="RdYlGn", center=matrix.values.mean(),
        linewidths=0.5, linecolor="white",
        xticklabels=True, yticklabels=True,
        cbar_kws={"label": "Quality Score (1-10)"},
    )

    ax.set_xlabel("Prompt Template")
    ax.set_ylabel("Cluster (sorted by PSS: low → high)")
    ax.set_title("Response Quality: Clusters × Prompts")

    # Rotate labels
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(ax.get_yticklabels(), fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved: {output_path}")


def plot_variance_components(
    cluster_pss: pd.DataFrame,
    output_path: str,
):
    """
    Stacked bar chart showing composition of PSS per cluster.
    Shows which component (quality, semantic, behavioral) drives sensitivity.
    """
    fig, ax = plt.subplots(figsize=(14, 6))

    sorted_pss = cluster_pss.sort_values("pss_mean")
    x = range(len(sorted_pss))
    width = 0.8

    # Stack components
    bottom = np.zeros(len(sorted_pss))

    components = [
        ("quality_cv_mean", "Quality Variance", "#4F46E5"),
        ("semantic_variance_mean", "Semantic Variance", "#0891B2"),
        ("behavioral_variance_mean", "Behavioral Variance", "#059669"),
    ]

    for col, label, color in components:
        vals = sorted_pss[col].fillna(0).values
        # Normalize to fraction of total
        total = sorted_pss[["quality_cv_mean", "semantic_variance_mean", "behavioral_variance_mean"]].sum(axis=1).values
        total[total == 0] = 1
        frac = vals / total
        ax.bar(x, frac, width, bottom=bottom, label=label, color=color, alpha=0.75)
        bottom += frac

    ax.set_xlabel("Cluster (sorted by PSS)")
    ax.set_ylabel("Relative Contribution")
    ax.set_title("PSS Component Decomposition per Cluster")
    ax.legend(loc="upper left")
    ax.set_xticks(x)
    ax.set_xticklabels(sorted_pss["cluster_id"].values, rotation=45, fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved: {output_path}")


def plot_best_vs_worst_prompt(
    best_prompt_df: pd.DataFrame,
    cluster_pss: pd.DataFrame,
    output_path: str,
):
    """
    Scatter plot: PSS vs best-worst prompt gap.
    Should show positive correlation (high PSS → large gap → routing matters).
    """
    merged = cluster_pss.merge(best_prompt_df, on="cluster_id")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left: PSS vs gap
    ax = axes[0]
    colors = [COLORS.get(str(l), COLORS["slate"]) for l in merged["sensitivity_level"]]
    ax.scatter(merged["pss_mean"], merged["best_worst_gap"], c=colors, s=80, alpha=0.7, edgecolors="white", linewidth=1)

    # Regression line
    z = np.polyfit(merged["pss_mean"], merged["best_worst_gap"], 1)
    p = np.poly1d(z)
    x_line = np.linspace(merged["pss_mean"].min(), merged["pss_mean"].max(), 100)
    ax.plot(x_line, p(x_line), "--", color=COLORS["slate"], alpha=0.5)

    r, p_val = __import__("scipy").stats.pearsonr(merged["pss_mean"], merged["best_worst_gap"])
    ax.set_xlabel("Prompt Sensitivity Score (PSS)")
    ax.set_ylabel("Best - Worst Prompt Quality Gap")
    ax.set_title(f"PSS vs Routing Potential (r={r:.3f}, p={p_val:.4f})")

    # Right: Best prompt distribution
    ax = axes[1]
    best_counts = merged["best_prompt_id"].value_counts()
    ax.barh(range(len(best_counts)), best_counts.values, color=COLORS["indigo"], alpha=0.7)
    ax.set_yticks(range(len(best_counts)))
    ax.set_yticklabels(best_counts.index, fontsize=8)
    ax.set_xlabel("Number of Clusters Where This Is Best")
    ax.set_title("Best Prompt per Cluster")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved: {output_path}")


def plot_prompt_quality_profiles(
    judge_df: pd.DataFrame,
    output_path: str,
):
    """
    Radar/violin plot showing quality distribution per prompt template.
    """
    fig, ax = plt.subplots(figsize=(14, 6))

    prompt_order = judge_df.groupby("prompt_id")["overall"].mean().sort_values(ascending=False).index.tolist()

    data = [judge_df[judge_df["prompt_id"] == pid]["overall"].values for pid in prompt_order]

    parts = ax.violinplot(data, positions=range(len(prompt_order)), showmeans=True, showmedians=True)

    for pc in parts["bodies"]:
        pc.set_facecolor(COLORS["indigo"])
        pc.set_alpha(0.4)

    ax.set_xticks(range(len(prompt_order)))
    ax.set_xticklabels([p.replace("P", "P") for p in prompt_order], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Quality Score")
    ax.set_title("Quality Distribution per Prompt Template")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved: {output_path}")


def plot_pilot_summary_dashboard(
    cluster_pss: pd.DataFrame,
    judge_df: pd.DataFrame,
    morans_result: dict,
    kw_result: dict,
    output_path: str,
):
    """
    Single-page summary dashboard combining key pilot findings.
    """
    fig = plt.figure(figsize=(18, 12))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.3)

    # 1. PSS Distribution
    ax1 = fig.add_subplot(gs[0, 0])
    pss_vals = cluster_pss["pss_mean"].values
    ax1.hist(pss_vals, bins=15, color=COLORS["indigo"], alpha=0.7, edgecolor="white")
    ax1.axvline(pss_vals.mean(), color="red", linestyle="--", linewidth=1.5)
    ax1.set_title("PSS Distribution")
    ax1.set_xlabel("PSS")
    ax1.set_ylabel("Count")

    # 2. Sensitivity Level Pie
    ax2 = fig.add_subplot(gs[0, 1])
    level_counts = cluster_pss["sensitivity_level"].value_counts()
    colors_pie = [COLORS.get(str(l), COLORS["slate"]) for l in level_counts.index]
    ax2.pie(level_counts.values, labels=level_counts.index, colors=colors_pie,
            autopct="%1.0f%%", startangle=90, textprops={"fontsize": 11})
    ax2.set_title("Sensitivity Categories")

    # 3. Statistical Tests
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.axis("off")
    test_text = (
        f"GO/NO-GO: Moran's I Test\n"
        f"{'─' * 30}\n"
        f"Moran's I:  {morans_result['morans_i']}\n"
        f"Z-score:    {morans_result['z_score']}\n"
        f"P-value:    {morans_result['p_value']}\n"
        f"Significant: {'YES ✓' if morans_result['significant'] else 'NO ✗'}\n\n"
        f"Kruskal-Wallis Test\n"
        f"{'─' * 30}\n"
        f"H-statistic: {kw_result['statistic']}\n"
        f"P-value:     {kw_result['p_value']}\n"
        f"Significant: {'YES ✓' if kw_result['significant'] else 'NO ✗'}"
    )
    ax3.text(0.1, 0.9, test_text, transform=ax3.transAxes, fontsize=11,
             verticalalignment="top", fontfamily="monospace",
             bbox=dict(boxstyle="round", facecolor="#F8FAFC", edgecolor="#E2E8F0"))

    # 4. Quality by cluster (sorted by PSS)
    ax4 = fig.add_subplot(gs[1, 0:2])
    sorted_pss = cluster_pss.sort_values("pss_mean")
    x = range(len(sorted_pss))

    colors_bar = [COLORS.get(str(l), COLORS["slate"]) for l in sorted_pss["sensitivity_level"]]
    ax4.bar(x, sorted_pss["pss_mean"], color=colors_bar, alpha=0.7, edgecolor="white")
    ax4.errorbar(x, sorted_pss["pss_mean"], yerr=sorted_pss["pss_std"],
                 fmt="none", color="gray", alpha=0.5, capsize=3)
    ax4.set_xticks(x)
    ax4.set_xticklabels(sorted_pss["cluster_id"].values, rotation=45, fontsize=8)
    ax4.set_xlabel("Cluster ID")
    ax4.set_ylabel("PSS (mean ± std)")
    ax4.set_title("Prompt Sensitivity by Cluster")

    # 5. Quality range per cluster
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.barh(x, sorted_pss["quality_range_mean"], color=COLORS["indigo"], alpha=0.6)
    ax5.set_yticks(x)
    ax5.set_yticklabels(sorted_pss["cluster_id"].values, fontsize=8)
    ax5.set_xlabel("Mean Quality Range (best - worst prompt)")
    ax5.set_title("Routing Potential")

    # Title
    verdict = "PROCEED ✓" if morans_result["significant"] else "RECONSIDER ✗"
    fig.suptitle(
        f"DISHA (दिशा) Pilot Test — {verdict}",
        fontsize=16, fontweight="bold", y=1.02,
    )

    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved: {output_path}")


def generate_all_figures(
    cluster_pss: pd.DataFrame,
    judge_df: pd.DataFrame,
    best_prompt_df: pd.DataFrame,
    morans_result: dict,
    kw_result: dict,
    output_dir: str = "outputs/figures",
):
    """Generate all pilot visualization figures."""
    fig_dir = Path(output_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_pss_distribution(cluster_pss, str(fig_dir / "01_pss_distribution.png"))
    plot_sensitivity_heatmap(judge_df, cluster_pss, str(fig_dir / "02_quality_heatmap.png"))
    plot_variance_components(cluster_pss, str(fig_dir / "03_variance_components.png"))
    plot_best_vs_worst_prompt(best_prompt_df, cluster_pss, str(fig_dir / "04_routing_potential.png"))
    plot_prompt_quality_profiles(judge_df, str(fig_dir / "05_prompt_profiles.png"))
    plot_pilot_summary_dashboard(
        cluster_pss, judge_df, morans_result, kw_result,
        str(fig_dir / "00_pilot_dashboard.png"),
    )

    logger.info(f"\nAll figures saved to {fig_dir}/")
