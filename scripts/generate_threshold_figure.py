#!/usr/bin/env python3
"""
generate_threshold_figure.py — Threshold sweep figure for all 3 experiments.

Generates a 2-panel figure:
  Left: Avoidance threshold τ vs DISHA-Best quality
  Right: τ vs number of prompts avoided

For ShareGPT (Llama), LMSYS (Llama), ShareGPT (Gemini).

Usage:
    python3 generate_threshold_figure.py
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def compute_sweep(df, profile_cutoff, label):
    """Compute DISHA routing quality at different thresholds."""
    df = df[df['overall'].notna()].copy()
    df['overall'] = df['overall'].astype(float)
    df['cluster_id'] = df['cluster_id'].astype(str)
    
    profile = df[df['query_idx'] < profile_cutoff]
    held = df[df['query_idx'] >= profile_cutoff]
    
    compat = profile.groupby(['cluster_id', 'prompt_id'])['overall'].mean().reset_index()
    cm = compat.pivot(index='cluster_id', columns='prompt_id', values='overall')
    
    taus = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
    results = []
    
    for tau in taus:
        avoidance = {}
        avg_avoided = []
        for cid in cm.index:
            row = cm.loc[cid]
            best = row.idxmax()
            if tau == 0:
                avoid = []
            else:
                avoid = [p for p in row.index if row[p] < row.mean() - tau * row.std()]
            safe = [p for p in row.index if p not in avoid]
            if not safe:
                safe = [best]
                avoid = [p for p in row.index if p != best]
            avoidance[cid] = {'best': best, 'avoid': avoid, 'safe': safe}
            avg_avoided.append(len(avoid))
        
        # Evaluate on held-out
        rows = []
        for (cid, qidx), grp in held.groupby(['cluster_id', 'query_idx']):
            if cid not in avoidance:
                continue
            ps = dict(zip(grp['prompt_id'], grp['overall']))
            if not ps:
                continue
            aset = avoidance[cid]
            
            disha_best = ps.get(aset['best'], np.nan)
            safe_scores = [ps[p] for p in aset['safe'] if p in ps]
            random_safe = np.mean(safe_scores) if safe_scores else np.nan
            random_any = np.mean(list(ps.values()))
            
            rows.append({'disha': disha_best, 'safe': random_safe, 'random': random_any})
        
        qdf = pd.DataFrame(rows).dropna()
        results.append({
            'tau': tau,
            'disha_best': qdf['disha'].mean(),
            'random_safe': qdf['safe'].mean(),
            'random_any': qdf['random'].mean(),
            'avg_avoided': np.mean(avg_avoided),
            'label': label,
        })
    
    return pd.DataFrame(results)


def main():
    # Load all three datasets
    print("Loading ShareGPT (Llama)...")
    sg_df = pd.read_csv('outputs_full/judge_scores_clean.csv', low_memory=False)
    sg_results = compute_sweep(sg_df, profile_cutoff=80, label='ShareGPT (Llama)')
    
    print("Loading LMSYS (Llama)...")
    lmsys_df = pd.read_csv('outputs_lmsys/judge_scores_clean.csv', low_memory=False)
    lmsys_results = compute_sweep(lmsys_df, profile_cutoff=35, label='LMSYS (Llama)')
    
    print("Loading ShareGPT (Gemini)...")
    gemini_df = pd.read_csv('outputs_full/gemini_crossmodel/gemini_results.csv', low_memory=False)
    gemini_results = compute_sweep(gemini_df, profile_cutoff=35, label='ShareGPT (Gemini)')
    
    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    
    colors = {'ShareGPT (Llama)': '#2196F3', 'LMSYS (Llama)': '#4CAF50', 'ShareGPT (Gemini)': '#FF9800'}
    markers = {'ShareGPT (Llama)': 'o', 'LMSYS (Llama)': 's', 'ShareGPT (Gemini)': '^'}
    
    for res_df in [sg_results, lmsys_results, gemini_results]:
        label = res_df['label'].iloc[0]
        color = colors[label]
        marker = markers[label]
        
        # Left panel: Quality
        ax1.plot(res_df['tau'], res_df['disha_best'], '-', color=color, marker=marker, 
                markersize=6, linewidth=1.5, label=f'{label} (DISHA-Best)')
        ax1.axhline(y=res_df['random_any'].iloc[0], color=color, linestyle=':', alpha=0.5)
        
        # Right panel: Avg avoided
        ax2.plot(res_df['tau'], res_df['avg_avoided'], '-', color=color, marker=marker,
                markersize=6, linewidth=1.5, label=label)
    
    ax1.set_xlabel('Avoidance threshold τ', fontsize=11)
    ax1.set_ylabel('DISHA-Best quality (held-out)', fontsize=11)
    ax1.set_title('(a) Routing quality vs. threshold', fontsize=11)
    ax1.legend(fontsize=8, loc='lower right')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(-0.05, 2.05)
    
    ax2.set_xlabel('Avoidance threshold τ', fontsize=11)
    ax2.set_ylabel('Avg. prompts avoided per cluster', fontsize=11)
    ax2.set_title('(b) Avoidance set size vs. threshold', fontsize=11)
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(-0.05, 2.05)
    
    plt.tight_layout()
    plt.savefig('fig_threshold_sweep.pdf', bbox_inches='tight', dpi=300)
    plt.savefig('fig_threshold_sweep.png', bbox_inches='tight', dpi=150)
    print("Saved fig_threshold_sweep.pdf and .png")
    
    # Print table for paper
    print("\nFull results:")
    for res_df in [sg_results, lmsys_results, gemini_results]:
        label = res_df['label'].iloc[0]
        print(f"\n{label}:")
        print(f"  {'τ':>5s}  {'DISHA':>7s}  {'Safe':>7s}  {'Random':>7s}  {'Avoided':>7s}")
        for _, r in res_df.iterrows():
            print(f"  {r['tau']:>5.2f}  {r['disha_best']:>7.3f}  {r['random_safe']:>7.3f}  {r['random_any']:>7.3f}  {r['avg_avoided']:>7.1f}")


if __name__ == "__main__":
    main()
