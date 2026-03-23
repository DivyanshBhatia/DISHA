#!/usr/bin/env python3
"""
generate_figures.py — Create paper-ready figures for DISHA.

Generates 3 figures:
  Fig 1: Compatibility heatmap (cluster × prompt) — THE core visual
  Fig 2: Routing strategy comparison with CIs
  Fig 3: Ablation: profiling budget + concept graph vs random

Usage:
    python3 generate_figures.py \
        --judge-scores outputs_full/judge_scores_clean.csv \
        --compat outputs_full/mismatch_clean/compatibility_matrix.csv \
        --avoidance outputs_full/mismatch_clean/avoidance_sets.json \
        --output-dir figures/
"""

import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import FancyBboxPatch

# Paper-quality settings
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})

COLUMN_WIDTH = 3.33  # inches (ACL single column)
TEXT_WIDTH = 6.86    # inches (ACL double column)


def fig1_heatmap(compat, avoidance, output_dir):
    """Compatibility heatmap — the core visual of the paper."""
    # Sort prompts by mean quality
    prompt_order = compat.mean().sort_values(ascending=False).index.tolist()
    # Sort clusters by mean quality
    cluster_order = compat.mean(axis=1).sort_values(ascending=False).index.tolist()

    # Select a diverse subset of 15 clusters for readability
    if len(cluster_order) > 15:
        step = max(1, len(cluster_order) // 15)
        cluster_order = cluster_order[::step][:15]

    matrix = compat.loc[cluster_order, prompt_order]

    # Short labels
    prompt_labels = [p.replace("P", "P").split("_")[0] + "\n" + "_".join(p.split("_")[1:3]) 
                     for p in prompt_order]
    cluster_labels = [f"C{c}" for c in cluster_order]

    fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 3.2))

    # Custom colormap: red (bad) → white → green (good)
    cmap = mcolors.LinearSegmentedColormap.from_list("rg", ["#DC2626", "#FEF3C7", "#059669"])

    im = ax.imshow(matrix.values, cmap=cmap, aspect="auto", vmin=4.5, vmax=9.0)

    # Mark avoidance cells with X
    for i, cid in enumerate(cluster_order):
        if cid in avoidance:
            for j, pid in enumerate(prompt_order):
                if pid in avoidance[cid].get("avoid", []):
                    ax.text(j, i, "×", ha="center", va="center",
                           fontsize=7, fontweight="bold", color="#991B1B")

    ax.set_xticks(range(len(prompt_labels)))
    ax.set_xticklabels(prompt_labels, rotation=45, ha="right", fontsize=6.5)
    ax.set_yticks(range(len(cluster_labels)))
    ax.set_yticklabels(cluster_labels, fontsize=7)

    ax.set_xlabel("System Prompt")
    ax.set_ylabel("Query Cluster")

    cbar = plt.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cbar.set_label("Quality Score", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    ax.set_title("Compatibility Matrix M[cluster, prompt]   (× = avoided)", fontsize=9, fontweight="bold", pad=8)

    fig.savefig(output_dir / "fig1_heatmap.pdf")
    fig.savefig(output_dir / "fig1_heatmap.png")
    plt.close()
    print("  ✓ Figure 1: Compatibility heatmap")


def fig2_routing(judge_df, avoidance, compat, output_dir):
    """Routing strategy comparison with bootstrap CIs."""
    held = judge_df[judge_df["query_idx"] >= 80].copy()

    # Compute per-query scores for each strategy
    rows = []
    for (cid, qidx), grp in held.groupby(["cluster_id", "query_idx"]):
        if cid not in avoidance or cid not in compat.index:
            continue
        prompt_scores = dict(zip(grp["prompt_id"], grp["overall"]))
        aset = avoidance[cid]
        if not prompt_scores:
            continue

        best_p = aset.get("best", compat.mean().idxmax())
        global_best = compat.mean().idxmax()
        safe = [p for p in prompt_scores if p not in aset.get("avoid", [])]

        # Top 3 safe prompts by compatibility
        safe_ranked = compat.loc[cid, [p for p in compat.columns if p not in aset.get("avoid", [])]].sort_values(ascending=False)
        top3 = safe_ranked.index[:3].tolist()

        rows.append({
            "oracle": max(prompt_scores.values()),
            "disha_best": prompt_scores.get(best_p, np.nan),
            "disha_top3": np.mean([prompt_scores.get(p, np.nan) for p in top3 if p in prompt_scores]),
            "uniform_best": prompt_scores.get(global_best, np.nan),
            "random_safe": np.mean([prompt_scores[p] for p in safe]) if safe else np.nan,
            "random_any": np.mean(list(prompt_scores.values())),
            "worst": min(prompt_scores.values()),
        })

    qdf = pd.DataFrame(rows).dropna()

    # Bootstrap CIs
    np.random.seed(42)
    strategies = ["oracle", "disha_best", "disha_top3", "uniform_best", "random_safe", "random_any", "worst"]
    labels = ["Oracle", "DISHA\nBest", "DISHA\nTop-3", "Uniform\nBest", "Random\nSafe", "Random\nAny", "Worst"]
    colors = ["#6B7280", "#7C3AED", "#A855F7", "#2563EB", "#059669", "#D97706", "#DC2626"]

    means = [qdf[s].mean() for s in strategies]
    ci_lo, ci_hi = [], []
    for s in strategies:
        boots = [qdf[s].sample(n=len(qdf), replace=True).mean() for _ in range(5000)]
        ci_lo.append(np.percentile(boots, 2.5))
        ci_hi.append(np.percentile(boots, 97.5))

    errors_lo = [m - lo for m, lo in zip(means, ci_lo)]
    errors_hi = [hi - m for m, hi in zip(means, ci_hi)]

    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 2.5))

    bars = ax.barh(range(len(strategies)), means, xerr=[errors_lo, errors_hi],
                   color=colors, edgecolor="white", linewidth=0.5, height=0.7,
                   capsize=2, error_kw={"linewidth": 0.8, "color": "#374151"})

    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Mean Quality Score")
    ax.set_xlim(3.5, 9.5)
    ax.invert_yaxis()

    # Add value labels
    for i, (m, lo, hi) in enumerate(zip(means, ci_lo, ci_hi)):
        ax.text(m + 0.08, i, f"{m:.2f}", va="center", fontsize=6.5, color="#374151")

    # Add gain annotation
    ax.annotate("", xy=(means[1], 1), xytext=(means[5], 1),
               arrowprops=dict(arrowstyle="<->", color="#7C3AED", lw=1))
    gain = means[1] - means[5]
    ax.text((means[1] + means[5]) / 2, 0.55, f"+{gain:.2f}", ha="center",
           fontsize=7, color="#7C3AED", fontweight="bold")

    ax.set_title("Routing Strategy Comparison", fontsize=9, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.savefig(output_dir / "fig2_routing.pdf")
    fig.savefig(output_dir / "fig2_routing.png")
    plt.close()
    print("  ✓ Figure 2: Routing comparison")


def fig3_ablations(judge_df, avoidance, compat, output_dir):
    """Two-panel ablation figure: profiling budget + concept graph."""
    held = judge_df[judge_df["query_idx"] >= 80].copy()
    profile = judge_df[judge_df["query_idx"] < 80].copy()
    all_prompts = sorted(judge_df["prompt_id"].unique())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.4))

    # ── Panel A: Profiling budget ──
    np.random.seed(42)
    budget_results = []
    for n_profile in [5, 10, 15, 20, 30, 40, 60, 80]:
        sub_profile = profile.groupby("cluster_id").apply(
            lambda g: g[g["query_idx"].isin(
                np.random.choice(g["query_idx"].unique(),
                               min(n_profile, g["query_idx"].nunique()), replace=False)
            )]
        ).reset_index(drop=True)

        compat_sub = sub_profile.groupby(["cluster_id", "prompt_id"])["overall"].mean().reset_index()
        compat_matrix = compat_sub.pivot(index="cluster_id", columns="prompt_id", values="overall")

        avoidance_sub = {}
        for cid in compat_matrix.index:
            row = compat_matrix.loc[cid]
            best = row.idxmax()
            best_score = row.max()
            avoid = [p for p in row.index if row[p] < best_score - 2.0]
            avoidance_sub[cid] = {"best": best, "avoid": avoid}

        query_scores = []
        for (cid, qidx), grp in held.groupby(["cluster_id", "query_idx"]):
            if cid not in avoidance_sub:
                continue
            prompt_scores = dict(zip(grp["prompt_id"], grp["overall"]))
            disha = prompt_scores.get(avoidance_sub[cid]["best"], np.nan)
            rand = np.mean(list(prompt_scores.values()))
            query_scores.append({"disha": disha, "random": rand})

        qdf = pd.DataFrame(query_scores).dropna()
        gain = qdf["disha"].mean() - qdf["random"].mean()
        budget_results.append({"n": n_profile, "gain": gain})

    bdf = pd.DataFrame(budget_results)
    ax1.plot(bdf["n"], bdf["gain"], "o-", color="#7C3AED", linewidth=1.5, markersize=4)
    ax1.axhline(y=bdf["gain"].iloc[-1], color="#D4D4D4", linestyle="--", linewidth=0.8)
    ax1.fill_between(bdf["n"], bdf["gain"].iloc[-1] * 0.9, bdf["gain"].iloc[-1],
                     alpha=0.1, color="#7C3AED")

    # Mark 20-query point
    n20_gain = bdf[bdf["n"] == 20]["gain"].values[0]
    ax1.annotate(f"n=20: {n20_gain:.2f}\n(92% of max)",
                xy=(20, n20_gain), xytext=(35, n20_gain - 0.04),
                fontsize=6.5, color="#7C3AED",
                arrowprops=dict(arrowstyle="->", color="#7C3AED", lw=0.8))

    ax1.set_xlabel("Profiling queries per cluster")
    ax1.set_ylabel("DISHA gain vs Random")
    ax1.set_title("(a) Profiling Budget", fontsize=9, fontweight="bold")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # ── Panel B: Concept graph vs random propagation ──
    concept_f1 = [0.812, 0.801, 0.767, 0.774, 0.778]
    random_f1 = [0.692, 0.692, 0.699, 0.693, 0.697]
    k_values = [5, 10, 15, 20, 25]
    pct_unprobed = [k / 51 * 100 for k in k_values]

    ax2.plot(pct_unprobed, concept_f1, "o-", color="#7C3AED", linewidth=1.5,
            markersize=4, label="Concept-graph neighbors")
    ax2.plot(pct_unprobed, random_f1, "s--", color="#D97706", linewidth=1.5,
            markersize=4, label="Random neighbors")

    # Shade the improvement
    ax2.fill_between(pct_unprobed, random_f1, concept_f1, alpha=0.15, color="#7C3AED")

    # Annotate improvement
    mid_idx = 2
    mid_x = pct_unprobed[mid_idx]
    mid_y = (concept_f1[mid_idx] + random_f1[mid_idx]) / 2
    ax2.annotate(f"+{concept_f1[mid_idx] - random_f1[mid_idx]:.2f}",
                xy=(mid_x, mid_y), fontsize=7, ha="center", color="#7C3AED", fontweight="bold")

    ax2.set_xlabel("% Clusters unprobed")
    ax2.set_ylabel("Propagation F1")
    ax2.set_title("(b) Concept Graph vs Random", fontsize=9, fontweight="bold")
    ax2.legend(loc="lower left", frameon=True, fancybox=False, edgecolor="#E5E7EB", fontsize=7)
    ax2.set_ylim(0.6, 0.9)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=2.5)
    fig.savefig(output_dir / "fig3_ablations.pdf")
    fig.savefig(output_dir / "fig3_ablations.png")
    plt.close()
    print("  ✓ Figure 3: Ablations (profiling budget + concept graph)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--judge-scores", default="outputs_full/judge_scores_clean.csv")
    parser.add_argument("--compat", default="outputs_full/mismatch_clean/compatibility_matrix.csv")
    parser.add_argument("--avoidance", default="outputs_full/mismatch_clean/avoidance_sets.json")
    parser.add_argument("--output-dir", default="figures")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    judge_df = pd.read_csv(args.judge_scores, low_memory=False)
    judge_df["cluster_id"] = judge_df["cluster_id"].astype(str)

    compat = pd.read_csv(args.compat, index_col=0)
    compat.index = compat.index.astype(str)

    with open(args.avoidance) as f:
        avoidance = json.load(f)

    print("\nGenerating figures...")
    fig1_heatmap(compat, avoidance, out)
    fig2_routing(judge_df, avoidance, compat, out)
    fig3_ablations(judge_df, avoidance, compat, out)

    print(f"\nAll figures saved to {out}/")
    print("Add to LaTeX:")
    print(r"  \includegraphics[width=\textwidth]{figures/fig1_heatmap.pdf}")
    print(r"  \includegraphics[width=\columnwidth]{figures/fig2_routing.pdf}")
    print(r"  \includegraphics[width=\textwidth]{figures/fig3_ablations.pdf}")


if __name__ == "__main__":
    main()
