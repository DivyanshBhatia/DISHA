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

### 2. Prepare data from your Concept-kNN outputs

```bash
# Copy prepare_disha_data.py to your Concept-kNN project directory
cp prepare_disha_data.py /path/to/concept-knn/

# Run inside Concept-kNN directory
cd /path/to/concept-knn/

# First, inspect your files to check format
python prepare_disha_data.py --inspect

# Then convert (ShareGPT)
python prepare_disha_data.py \
    --features train_20260204_2347_features_v5.json \
    --cascade cascade_sharegpt.json \
    --profiles cluster_profiles.json \
    --output /path/to/disha_pilot/data/sharegpt_with_concepts.jsonl

# Or LMSYS
python prepare_disha_data.py \
    --features train_lmsys_features_v4_cleaned.json \
    --cascade cascade_lmsys.json \
    --profiles cluster_profiles_lmsys.json \
    --output /path/to/disha_pilot/data/lmsys_with_concepts.jsonl
```

### 3. Set your API key

```bash
export OPENAI_API_KEY="sk-..."
```

### 4. Test the pipeline (no API calls, synthetic data)

```bash
cd disha_pilot
python run_pilot.py --config configs/pilot_config.yaml --synthetic --skip-generation --skip-judge
```

### 5. Run the real pilot

```bash
python run_pilot.py --config configs/pilot_config.yaml
```

### 6. Resume an interrupted run

Checkpoints are saved automatically. Just re-run the same command:
```bash
python run_pilot.py --config configs/pilot_config.yaml
```

## Your Concept-kNN Files → DISHA

| Your File | Contains | Used By DISHA |
|-----------|----------|---------------|
| `train_*_features_v5.json` | Conversations + extracted concepts | Queries & concept vectors |
| `cascade_sharegpt.json` | Hierarchical cluster assignments | Cluster IDs (coarse/mid/fine) |
| `cluster_profiles.json` | Cluster metadata & top concepts | Cluster labels & diversity selection |
| `train_lmsys_features_v4_cleaned.json` | LMSYS conversations + concepts | Alternative dataset |
| `cascade_lmsys.json` | LMSYS cluster assignments | Alternative cluster IDs |
| `cluster_profiles_lmsys.json` | LMSYS cluster metadata | Alternative profiles |

The `prepare_disha_data.py` script auto-detects these files and converts them to DISHA's JSONL format:

```json
{
  "prompt": "How do I increase Flask upload limit?",
  "response": "You can set MAX_CONTENT_LENGTH...",
  "concepts": ["flask-web-framework", "file-upload-limit", "server-configuration"],
  "cluster_id": 472,
  "cluster_label": "Python Web Config",
  "coarse_cluster": 5,
  "mid_cluster": 47,
  "fine_cluster": 472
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
├── prepare_disha_data.py      # ← Run this first in your Concept-kNN dir
├── configs/
│   └── pilot_config.yaml      # All configuration
├── prompts/
│   └── templates.json          # 15 prompt templates
├── src/
│   ├── data_loader.py          # Data loading + cluster selection
│   ├── prompt_runner.py        # Async API calls + rate limiting
│   ├── evaluator.py            # Quality scoring + embeddings
│   ├── sensitivity.py          # PSS computation + Moran's I
│   └── visualizer.py           # All visualizations
├── run_pilot.py                # Main orchestrator
├── requirements.txt
└── README.md
```
