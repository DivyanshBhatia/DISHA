#!/usr/bin/env python3
"""
generate_threshold_figure_v2.py — Practitioner-focused threshold figure.

Shows: at each τ, what quality do you get from each strategy?
- Random-Any (baseline, no routing)
- Random-Safe (avoidance only — Tier 1)
- DISHA-Best (avoidance + selection — Tier 2)

The GAP between lines is what matters:
- Random-Safe − Random-Any = avoidance gain (what τ controls)
- DISHA-Best − Random-Safe = selection gain (independent of τ)
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def compute_sweep(df, profile_cutoff, label):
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
            oracle = max(ps.values())
            rows.append({'disha': disha_best, 'safe': random_safe, 
                        'random': random_any, 'oracle': oracle})
        
        qdf = pd.DataFrame(rows).dropna()
        results.append({
            'tau': tau,
            'disha_best': qdf['disha'].mean(),
            'random_safe': qdf['safe'].mean(),
            'random_any': qdf['random'].mean(),
            'oracle': qdf['oracle'].mean(),
            'avoid_gain': qdf['safe'].mean() - qdf['random'].mean(),
            'select_gain': qdf['disha'].mean() - qdf['safe'].mean(),
            'total_gain': qdf['disha'].mean() - qdf['random'].mean(),
            'label': label,
        })
    
    return pd.DataFrame(results)


def main():
    print("Loading data...")
    sg_df = pd.read_csv('outputs_full/judge_scores_clean.csv', low_memory=False)
    sg = compute_sweep(sg_df, 80, 'ShareGPT (Llama)')
    
    lmsys_df = pd.read_csv('outputs_lmsys/judge_scores_clean.csv', low_memory=False)
    lmsys = compute_sweep(lmsys_df, 35, 'LMSYS (Llama)')
    
    gemini_df = pd.read_csv('outputs_full/gemini_crossmodel/gemini_results.csv', low_memory=False)
    gemini = compute_sweep(gemini_df, 35, 'ShareGPT (Gemini)')
    
    # Figure 1: Stacked gain decomposition for each experiment
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=False)
    
    for ax, res, title in zip(axes, [sg, lmsys, gemini], 
                               ['ShareGPT (Llama)', 'LMSYS (Llama)', 'ShareGPT (Gemini)']):
        taus = res['tau'].values
        avoid = res['avoid_gain'].values
        select = res['select_gain'].values
        
        ax.bar(taus, avoid, width=0.18, color='#FF7043', label='Avoidance gain', alpha=0.85)
        ax.bar(taus, select, width=0.18, bottom=avoid, color='#42A5F5', label='Selection gain', alpha=0.85)
        
        # Total gain line
        ax.plot(taus, res['total_gain'].values, 'ko-', markersize=4, linewidth=1.5, label='Total gain')
        
        ax.set_xlabel('Threshold τ', fontsize=10)
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_xlim(-0.15, 2.15)
        ax.grid(True, alpha=0.2, axis='y')
        
        # Add recommended τ marker
        ax.axvline(x=0.5, color='gray', linestyle='--', alpha=0.4, linewidth=1)
        
    axes[0].set_ylabel('Quality gain over Random-Any', fontsize=10)
    axes[0].legend(fontsize=8, loc='upper right')
    
    # Add annotation for recommended τ
    axes[0].annotate('rec.\nτ=0.5', xy=(0.5, 0), fontsize=7, color='gray', ha='center',
                     xytext=(0.5, -0.08), va='top')
    
    plt.tight_layout()
    plt.savefig('fig_threshold_sweep_v2.pdf', bbox_inches='tight', dpi=300)
    plt.savefig('fig_threshold_sweep_v2.png', bbox_inches='tight', dpi=150)
    print("Saved fig_threshold_sweep_v2.pdf")
    
    # Figure 2: Quality levels (3 strategies) for each experiment  
    fig2, axes2 = plt.subplots(1, 3, figsize=(12, 4))
    
    for ax, res, title in zip(axes2, [sg, lmsys, gemini],
                               ['ShareGPT (Llama)', 'LMSYS (Llama)', 'ShareGPT (Gemini)']):
        ax.fill_between(res['tau'], res['random_any'], res['random_safe'], 
                        alpha=0.25, color='#FF7043', label='Avoidance gain')
        ax.fill_between(res['tau'], res['random_safe'], res['disha_best'],
                        alpha=0.25, color='#42A5F5', label='Selection gain')
        
        ax.plot(res['tau'], res['oracle'], 'k--', alpha=0.4, linewidth=1, label='Oracle')
        ax.plot(res['tau'], res['disha_best'], 'b-o', markersize=4, linewidth=1.5, label='DISHA-Best')
        ax.plot(res['tau'], res['random_safe'], '-s', color='#FF7043', markersize=4, linewidth=1.5, label='Random-Safe')
        ax.plot(res['tau'], res['random_any'], 'k-', alpha=0.6, linewidth=1.5, label='Random-Any')
        
        ax.axvline(x=0.5, color='gray', linestyle='--', alpha=0.3)
        ax.set_xlabel('Threshold τ', fontsize=10)
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.2)
        
    axes2[0].set_ylabel('Quality score (held-out)', fontsize=10)
    axes2[2].legend(fontsize=7, loc='center right')
    
    plt.tight_layout()
    plt.savefig('fig_threshold_levels.pdf', bbox_inches='tight', dpi=300)
    plt.savefig('fig_threshold_levels.png', bbox_inches='tight', dpi=150)
    print("Saved fig_threshold_levels.pdf")
    
    # Print summary
    print("\nPractitioner guidance:")
    for res in [sg, lmsys, gemini]:
        label = res['label'].iloc[0]
        rec = res[res['tau'] == 0.5].iloc[0]
        print(f"\n  {label} (τ=0.5 recommended):")
        print(f"    Avoidance gain: +{rec['avoid_gain']:.3f}")
        print(f"    Selection gain: +{rec['select_gain']:.3f}")
        print(f"    Total gain:     +{rec['total_gain']:.3f}")
        print(f"    Tier 1 (avoidance only) captures {rec['avoid_gain']/rec['total_gain']*100:.0f}% of gain")
        print(f"    Tier 2 (full DISHA) adds remaining {rec['select_gain']/rec['total_gain']*100:.0f}%")


if __name__ == "__main__":
    main()
