from __future__ import annotations
"""
data_loader.py — Load conversation data and select diverse clusters for DISHA pilot.
"""

import json
import random
import logging
from pathlib import Path
from collections import Counter, defaultdict
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def load_conversations(filepath: str) -> list[dict]:
    """Load conversations from JSONL or JSON file."""
    path = Path(filepath)
    conversations = []

    if path.suffix == ".jsonl":
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    conversations.append(json.loads(line))
    elif path.suffix == ".json":
        with open(path) as f:
            data = json.load(f)
            if isinstance(data, list):
                conversations = data
            elif isinstance(data, dict) and "conversations" in data:
                conversations = data["conversations"]
            else:
                raise ValueError(f"Unexpected JSON structure in {filepath}")
    else:
        raise ValueError(f"Unsupported file format: {path.suffix}")

    logger.info(f"Loaded {len(conversations)} conversations from {filepath}")
    return conversations


def validate_conversations(conversations: list[dict]) -> list[dict]:
    """Validate and filter conversations to ensure required fields exist."""
    required_fields = ["prompt", "concepts", "cluster_id"]
    valid = []
    missing_counts = Counter()

    for conv in conversations:
        missing = [f for f in required_fields if f not in conv or conv[f] is None]
        if missing:
            for f in missing:
                missing_counts[f] += 1
            continue
        if not conv["concepts"] or not isinstance(conv["concepts"], list):
            missing_counts["empty_concepts"] += 1
            continue
        if not conv["prompt"].strip():
            missing_counts["empty_prompt"] += 1
            continue
        valid.append(conv)

    logger.info(f"Validated: {len(valid)}/{len(conversations)} conversations passed")
    if missing_counts:
        logger.warning(f"Skipped due to: {dict(missing_counts)}")

    return valid


def build_cluster_index(conversations: list[dict]) -> dict[str, list[dict]]:
    """Group conversations by cluster_id."""
    clusters = defaultdict(list)
    for conv in conversations:
        clusters[str(conv["cluster_id"])].append(conv)
    
    logger.info(f"Found {len(clusters)} unique clusters")
    sizes = [len(v) for v in clusters.values()]
    logger.info(f"Cluster sizes: min={min(sizes)}, max={max(sizes)}, "
                f"median={np.median(sizes):.0f}, mean={np.mean(sizes):.1f}")
    return dict(clusters)


def select_diverse_clusters(
    clusters: dict[str, list[dict]],
    num_clusters: int = 10,
    min_size: int = 80,
    seed: int = 42,
) -> list[str]:
    """
    Select diverse clusters by picking from different concept domains.
    
    Strategy:
    1. Filter clusters by minimum size
    2. For each cluster, compute its "domain signature" (top concepts)
    3. Greedily select clusters that maximize concept diversity
    """
    rng = random.Random(seed)

    # Filter by size
    eligible = {cid: convs for cid, convs in clusters.items() if len(convs) >= min_size}
    logger.info(f"Eligible clusters (size >= {min_size}): {len(eligible)}/{len(clusters)}")

    if len(eligible) < num_clusters:
        logger.warning(
            f"Only {len(eligible)} eligible clusters, requested {num_clusters}. "
            f"Reducing min_size or using all eligible."
        )
        num_clusters = min(num_clusters, len(eligible))

    # Compute domain signature per cluster
    cluster_signatures = {}
    for cid, convs in eligible.items():
        concept_counts = Counter()
        for conv in convs:
            for c in conv["concepts"]:
                concept_counts[c] += 1
        # Top 10 concepts as signature
        top_concepts = set(c for c, _ in concept_counts.most_common(10))
        cluster_signatures[cid] = top_concepts

    # Greedy diverse selection
    selected = []
    covered_concepts = set()
    remaining = set(cluster_signatures.keys())

    for _ in range(num_clusters):
        if not remaining:
            break

        # Score: number of NEW concepts this cluster would add
        best_cid = None
        best_score = -1
        best_candidates = []

        for cid in remaining:
            new_concepts = cluster_signatures[cid] - covered_concepts
            score = len(new_concepts)
            if score > best_score:
                best_score = score
                best_candidates = [cid]
            elif score == best_score:
                best_candidates.append(cid)

        # Break ties by cluster size (prefer larger)
        best_cid = max(best_candidates, key=lambda c: len(eligible[c]))
        selected.append(best_cid)
        covered_concepts |= cluster_signatures[best_cid]
        remaining.discard(best_cid)

    logger.info(f"Selected {len(selected)} diverse clusters covering {len(covered_concepts)} unique concepts")
    
    for cid in selected:
        top3 = Counter()
        for conv in eligible[cid]:
            for c in conv["concepts"]:
                top3[c] += 1
        top = [c for c, _ in top3.most_common(3)]
        logger.info(f"  Cluster {cid}: size={len(eligible[cid])}, top_concepts={top}")

    return selected


def select_random_clusters(
    clusters: dict[str, list[dict]],
    num_clusters: int = 10,
    min_size: int = 80,
    seed: int = 42,
) -> list[str]:
    """Simple random selection of clusters."""
    rng = random.Random(seed)
    eligible = [cid for cid, convs in clusters.items() if len(convs) >= min_size]
    selected = rng.sample(eligible, min(num_clusters, len(eligible)))
    logger.info(f"Randomly selected {len(selected)} clusters")
    return selected


def sample_queries_from_clusters(
    clusters: dict[str, list[dict]],
    cluster_ids: list[str],
    queries_per_cluster: int = 50,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Sample queries from selected clusters.
    
    Returns DataFrame with columns:
    - cluster_id, query_idx, prompt, concepts, original_response
    """
    rng = random.Random(seed)
    records = []

    for cid in cluster_ids:
        convs = clusters[cid]
        sample_size = min(queries_per_cluster, len(convs))
        sampled = rng.sample(convs, sample_size)

        for idx, conv in enumerate(sampled):
            records.append({
                "cluster_id": cid,
                "query_idx": idx,
                "prompt": conv["prompt"],
                "concepts": conv["concepts"],
                "original_response": conv.get("response", ""),
                "cluster_label": conv.get("cluster_label", f"cluster_{cid}"),
            })

    df = pd.DataFrame(records)
    logger.info(
        f"Sampled {len(df)} queries from {len(cluster_ids)} clusters "
        f"({queries_per_cluster} per cluster)"
    )
    return df


def load_and_prepare(config: dict) -> tuple[pd.DataFrame, list[str]]:
    """
    End-to-end data loading and preparation.
    
    Returns:
        queries_df: DataFrame of sampled queries
        cluster_ids: List of selected cluster IDs
    """
    data_cfg = config["data"]
    pilot_cfg = config["pilot"]
    seed = config.get("seed", 42)

    # Load
    conversations = load_conversations(data_cfg["conversation_file"])
    conversations = validate_conversations(conversations)

    # Build index
    clusters = build_cluster_index(conversations)

    # Select clusters
    strategy = pilot_cfg.get("cluster_selection", "diverse")
    if strategy == "diverse":
        cluster_ids = select_diverse_clusters(
            clusters,
            num_clusters=pilot_cfg["num_clusters"],
            min_size=pilot_cfg["min_cluster_size"],
            seed=seed,
        )
    elif strategy == "random":
        cluster_ids = select_random_clusters(
            clusters,
            num_clusters=pilot_cfg["num_clusters"],
            min_size=pilot_cfg["min_cluster_size"],
            seed=seed,
        )
    elif strategy == "manual":
        cluster_ids = [str(c) for c in pilot_cfg["manual_cluster_ids"]]
    else:
        raise ValueError(f"Unknown cluster_selection strategy: {strategy}")

    # Sample queries
    queries_df = sample_queries_from_clusters(
        clusters, cluster_ids,
        queries_per_cluster=pilot_cfg["queries_per_cluster"],
        seed=seed,
    )

    return queries_df, cluster_ids


# ── Synthetic Data Generator (for testing without real data) ──

def generate_synthetic_data(
    num_conversations: int = 5000,
    num_clusters: int = 25,
    seed: int = 42,
) -> list[dict]:
    """
    Generate synthetic conversation data for testing the pipeline.
    Remove this once you plug in real Concept-kNN data.
    """
    rng = random.Random(seed)
    np_rng = np.random.RandomState(seed)

    # Define synthetic domains
    domains = {
        "python_web": {
            "concepts": ["flask", "django", "fastapi", "rest-api", "http", "web-server",
                         "routing", "middleware", "authentication", "database"],
            "queries": [
                "How do I set up Flask routes?",
                "My Django app returns a 500 error on POST requests",
                "How to implement JWT authentication in FastAPI?",
                "Best way to handle file uploads in Flask?",
                "How do I configure CORS in Django?",
                "Flask SQLAlchemy relationship not loading",
                "How to deploy Flask app to production?",
                "Django REST framework serializer validation",
                "FastAPI dependency injection example",
                "How to handle WebSocket connections in Flask?",
            ],
        },
        "machine_learning": {
            "concepts": ["neural-network", "training", "pytorch", "loss-function", "gradient",
                         "overfitting", "batch-size", "learning-rate", "transformer", "fine-tuning"],
            "queries": [
                "How to fix vanishing gradients in deep networks?",
                "Best learning rate schedule for transformer training?",
                "My model is overfitting on small dataset, what to do?",
                "How to implement custom loss function in PyTorch?",
                "Difference between Adam and AdamW optimizer?",
                "How to do distributed training with PyTorch?",
                "My training loss is NaN after few epochs",
                "How to fine-tune BERT for text classification?",
                "Batch normalization vs layer normalization?",
                "How to reduce GPU memory usage during training?",
            ],
        },
        "creative_writing": {
            "concepts": ["story", "character", "plot", "dialogue", "narrative",
                         "fiction", "writing-style", "world-building", "conflict", "theme"],
            "queries": [
                "Write a short story about a time traveler",
                "Help me develop a villain character for my novel",
                "How to write realistic dialogue?",
                "Give me a plot twist idea for a mystery",
                "How to show instead of tell in fiction writing?",
                "Write a poem about the ocean at night",
                "Help me build a magic system for my fantasy world",
                "How to create tension in a scene?",
                "Write a compelling opening paragraph for a thriller",
                "How to develop a character arc over a series?",
            ],
        },
        "data_analysis": {
            "concepts": ["pandas", "dataframe", "csv", "visualization", "statistics",
                         "matplotlib", "groupby", "merge", "missing-data", "aggregation"],
            "queries": [
                "How to merge two DataFrames on multiple columns?",
                "Best way to handle missing values in pandas?",
                "How to create a heatmap with seaborn?",
                "Pandas groupby with multiple aggregation functions",
                "How to read a large CSV file efficiently?",
                "Pivot table vs groupby in pandas?",
                "How to plot time series data with matplotlib?",
                "Pandas apply function is too slow, alternatives?",
                "How to calculate rolling statistics in pandas?",
                "Best practices for exploratory data analysis?",
            ],
        },
        "devops_cloud": {
            "concepts": ["docker", "kubernetes", "aws", "ci-cd", "deployment",
                         "container", "terraform", "monitoring", "scaling", "nginx"],
            "queries": [
                "How to write a multi-stage Dockerfile?",
                "Kubernetes pod keeps crashing with OOMKilled",
                "How to set up CI/CD pipeline with GitHub Actions?",
                "AWS Lambda cold start optimization",
                "How to configure Nginx as reverse proxy?",
                "Docker compose vs Kubernetes for small projects?",
                "How to monitor container resource usage?",
                "Terraform state management best practices",
                "How to scale a microservice horizontally?",
                "How to set up SSL with Let's Encrypt and Nginx?",
            ],
        },
        "math_reasoning": {
            "concepts": ["algebra", "calculus", "probability", "proof", "equation",
                         "integral", "matrix", "optimization", "statistics", "theorem"],
            "queries": [
                "Solve this integral: integral of x*e^x dx",
                "Prove that sqrt(2) is irrational",
                "What's the probability of getting 3 heads in 5 flips?",
                "How to find eigenvalues of a 3x3 matrix?",
                "Explain the central limit theorem",
                "How to solve a system of nonlinear equations?",
                "What is gradient descent intuitively?",
                "Prove the Pythagorean theorem geometrically",
                "How to compute a double integral?",
                "Explain Bayes theorem with an example",
            ],
        },
        "general_knowledge": {
            "concepts": ["history", "science", "geography", "culture", "explanation",
                         "comparison", "definition", "fact", "overview", "summary"],
            "queries": [
                "What caused World War I?",
                "Explain how vaccines work",
                "What's the difference between weather and climate?",
                "Why is the sky blue?",
                "Summarize the French Revolution",
                "How does photosynthesis work?",
                "What are the main differences between TCP and UDP?",
                "Explain quantum entanglement simply",
                "What is the difference between a virus and bacteria?",
                "How do black holes form?",
            ],
        },
        "personal_advice": {
            "concepts": ["career", "decision", "productivity", "communication", "relationship",
                         "goal-setting", "time-management", "negotiation", "leadership", "stress"],
            "queries": [
                "Should I switch careers to tech at 35?",
                "How to negotiate a higher salary?",
                "Tips for better time management?",
                "How to deal with a difficult coworker?",
                "Should I pursue a PhD or join industry?",
                "How to build a morning routine?",
                "How to give constructive feedback to a team member?",
                "Tips for work-life balance as a remote worker?",
                "How to prepare for a leadership role?",
                "How to overcome imposter syndrome?",
            ],
        },
        "system_admin": {
            "concepts": ["linux", "bash", "permissions", "networking", "ssh",
                         "firewall", "disk-space", "process", "cron", "systemd"],
            "queries": [
                "How to find which process is using port 8080?",
                "Bash script to monitor disk space and send alert",
                "How to set up SSH key-based authentication?",
                "Linux file permissions explained",
                "How to configure a firewall with iptables?",
                "Cron job not running, how to debug?",
                "How to check memory usage per process?",
                "Systemd service file example for a Python app",
                "How to compress and archive files in Linux?",
                "How to troubleshoot DNS resolution issues?",
            ],
        },
        "frontend_dev": {
            "concepts": ["react", "css", "javascript", "html", "responsive",
                         "component", "state-management", "animation", "accessibility", "typescript"],
            "queries": [
                "How to manage global state in React without Redux?",
                "CSS flexbox vs grid, when to use which?",
                "How to make a responsive navbar with CSS?",
                "React useEffect cleanup function explained",
                "How to animate page transitions in React?",
                "TypeScript generics explained with examples",
                "How to handle form validation in React?",
                "CSS-in-JS vs traditional CSS files?",
                "How to improve web accessibility?",
                "How to optimize React component re-renders?",
            ],
        },
    }

    conversations_out = []
    domain_names = list(domains.keys())
    cluster_id = 0

    for domain_name in domain_names:
        domain = domains[domain_name]
        # Create 2-3 sub-clusters per domain
        num_sub = rng.randint(2, 3)
        for sub in range(num_sub):
            cluster_id += 1
            n_convs = rng.randint(80, 300)
            for _ in range(n_convs):
                query = rng.choice(domain["queries"])
                # Add slight variation
                prefixes = ["", "Hey, ", "Quick question: ", "I need help. ", "Can you explain "]
                suffixes = ["", " Thanks!", " Please help.", " Any ideas?", ""]
                query = rng.choice(prefixes) + query + rng.choice(suffixes)

                # Sample concepts (3-6 from domain)
                n_concepts = rng.randint(3, 6)
                concepts = rng.sample(domain["concepts"], min(n_concepts, len(domain["concepts"])))

                conversations_out.append({
                    "prompt": query,
                    "response": f"[Synthetic response for {domain_name}]",
                    "concepts": concepts,
                    "cluster_id": cluster_id,
                    "cluster_label": f"{domain_name}_sub{sub}",
                })

    rng.shuffle(conversations_out)
    logger.info(f"Generated {len(conversations_out)} synthetic conversations "
                f"across {cluster_id} clusters from {len(domains)} domains")
    return conversations_out


def save_synthetic_data(output_path: str, num_conversations: int = 5000):
    """Generate and save synthetic data for testing."""
    convs = generate_synthetic_data(num_conversations=num_conversations)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w") as f:
        for conv in convs:
            f.write(json.dumps(conv) + "\n")

    logger.info(f"Saved {len(convs)} synthetic conversations to {path}")
    return path
