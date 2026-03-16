# DISHA (दिशा) — Pilot Test

**DISHA: Difficulty-Informed Sensitivity-aware Hierarchical Adaptive Prompt Routing via Concept Graphs**

*दिशा (disha) = direction, guidance — giving each query the right direction toward its best prompt*

**Goal:** Validate the core hypothesis — *Does prompt sensitivity cluster in concept space?*

This pilot runs 10 concept clusters × 50 queries × 15 prompts = **7,500 LLM generations**, then computes Prompt Sensitivity Scores (PSS) and tests for spatial autocorrelation using Moran's I.

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set your API key

```bash
export OPENAI_API_KEY="sk-..."
```

### 3. Test the pipeline (no API calls, synthetic data)

```bash
python run_pilot.py --config configs/pilot_config.yaml --synthetic --skip-generation --skip-judge
```

This generates synthetic data, synthetic responses, and synthetic judge scores to verify the full analysis pipeline works end-to-end.

### 4. Run the real pilot

**Option A:** Using your Concept-kNN data:
```bash
# Edit configs/pilot_config.yaml to point to your data file
# Then:
python run_pilot.py --config configs/pilot_config.yaml
```

**Option B:** Generate synthetic data first, then run real LLM calls on it:
```bash
python run_pilot.py --generate-synthetic --output data/synthetic.jsonl
python run_pilot.py --config configs/pilot_config.yaml --synthetic
```

### 5. Resume an interrupted run

Checkpoints are saved automatically. Just re-run the same command:
```bash
python run_pilot.py --config configs/pilot_config.yaml
```

## Data Format

Your Concept-kNN output should be a JSONL file where each line has:

```json
{
  "prompt": "How do I increase Flask upload limit?",
  "response": "You can set MAX_CONTENT_LENGTH...",
  "concepts": ["flask-web-framework", "file-upload-limit", "server-configuration"],
  "cluster_id": 472,
  "cluster_label": "Python Web Config"
}
```

## Pipeline Steps

| Step | What | API Cost | Time |
|------|------|----------|------|
| 1. Data Loading | Select clusters, sample queries | $0 | ~10s |
| 2. Generation | Run 7,500 LLM calls | ~$19 (GPT-4o) / ~$1 (GPT-4o-mini) | ~2-3 hrs |
| 3a. Behavioral | Extract response features | $0 | ~30s |
| 3b. Semantic | SBERT embeddings + similarity | $0 | ~2 min |
| 3c. Judge | LLM-as-judge (7,500 calls) | ~$9 (GPT-4o) / ~$0.50 (mini) | ~2-3 hrs |
| 4. PSS | Compute sensitivity scores | $0 | ~5s |
| 5. Statistics | Moran's I + Kruskal-Wallis | $0 | ~10s |
| 6. Visualize | Generate all figures | $0 | ~15s |

**Total estimated cost:** ~$28 with GPT-4o, ~$1.50 with GPT-4o-mini

## Outputs

```
outputs/
├── 00_pilot_dashboard.png    # Single-page summary (your GO/NO-GO figure)
├── figures/
│   ├── 01_pss_distribution.png
│   ├── 02_quality_heatmap.png
│   ├── 03_variance_components.png
│   ├── 04_routing_potential.png
│   └── 05_prompt_profiles.png
├── pilot_pss_scores.csv      # PSS per cluster
├── pilot_summary.json        # Full results + verdict
├── morans_i_result.json      # GO/NO-GO test
├── judge_scores.csv          # Quality scores per response
├── behavioral_features.csv   # Response features
├── semantic_similarity.csv   # Cross-prompt similarity
├── best_prompt_per_cluster.csv
├── prompt_consistency.csv
└── pilot_*.log               # Full execution log
```

## GO/NO-GO Decision

After the pilot, check `outputs/pilot_summary.json`:

- **Moran's I p < 0.05** → Sensitivity clusters spatially → **GO**
- **Moran's I p >= 0.05** → No spatial pattern → Pivot to stability paper
- **Kruskal-Wallis p < 0.05** → Prompt choice matters → Routing is worthwhile
- **PSS variance is high** → Good spread between sensitive/insensitive clusters → Strong paper

## Cost-Saving Tips

1. Use `gpt-4o-mini` for initial testing (change `model` in config)
2. Run with `--skip-judge` first to check generation quality
3. Use `--synthetic` to debug the analysis pipeline before spending API credits
4. Reduce `queries_per_cluster` to 20 for a cheaper initial probe

## Project Structure

```
disha_pilot/
├── configs/
│   └── pilot_config.yaml     # All configuration
├── prompts/
│   └── templates.json         # 15 prompt templates
├── src/
│   ├── data_loader.py         # Data loading + cluster selection
│   ├── prompt_runner.py       # Async API calls + rate limiting
│   ├── evaluator.py           # Quality scoring + embeddings
│   ├── sensitivity.py         # PSS computation + Moran's I
│   └── visualizer.py          # All visualizations
├── run_pilot.py               # Main orchestrator
├── requirements.txt
└── README.md
```
