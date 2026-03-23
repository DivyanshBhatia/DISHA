#!/usr/bin/env python3
from __future__ import annotations
"""
prepare_disha_data.py — Bridge Concept-kNN v5 outputs to DISHA pilot format.

Your data structure:
  train_*_features_v5.json -> list of conversations, each with:
    - prompt, response, conv_id
    - features.concepts_all (list of concept strings)
    - features.concepts_prompt, features.concepts_response
    - features.concept_weights (dict: concept -> IDF weight)

  cluster_profiles.json -> {summary, clusters: [{cluster_id, size, top_concepts}]}
    (17,685 clusters but NO per-conversation -> cluster mapping in files)

Since per-conversation cluster assignments aren't saved to disk,
this script rebuilds them:
  1. Load concepts from features_v5
  2. Build sparse concept vectors (IDF-weighted)
  3. Build kNN graph
  4. Run Leiden community detection
  5. Output DISHA-ready JSONL

Usage:
    # Full pipeline (builds clusters from scratch, ~2-3 min)
    python prepare_disha_data.py --features train_20260204_2347_features_v5.json

    # With cluster profiles for label enrichment
    python prepare_disha_data.py \
        --features train_20260204_2347_features_v5.json \
        --profiles cluster_profiles.json

    # Inspect your data first
    python prepare_disha_data.py --inspect-file train_20260204_2347_features_v5.json

    # Control clustering resolution (higher = more clusters)
    python prepare_disha_data.py \
        --features train_20260204_2347_features_v5.json \
        --resolution 50.0 --knn 15

    # Use KMeans if leidenalg not installed
    python prepare_disha_data.py \
        --features train_20260204_2347_features_v5.json \
        --use-kmeans --kmeans-k 500

    # LMSYS dataset
    python prepare_disha_data.py \
        --features train_lmsys_features_v4_cleaned.json \
        --output disha_pilot/data/lmsys_with_concepts.jsonl
"""

import os
import sys
import json
import time
import argparse
import logging
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
from scipy import sparse

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ===================================================================
# 1. Inspect Mode
# ===================================================================

def inspect_file(filepath, max_items=3):
    """Print structure of a JSON file for debugging."""
    logger.info("Loading %s...", filepath)
    with open(filepath) as f:
        data = json.load(f)

    print("\n" + "=" * 60)
    print("FILE: %s" % filepath)
    print("=" * 60)

    if isinstance(data, list):
        print("Type: List[%s] with %d items" % (type(data[0]).__name__, len(data)))
        for i, item in enumerate(data[:max_items]):
            print("\n--- Item %d ---" % i)
            if isinstance(item, dict):
                for k, v in item.items():
                    if isinstance(v, list):
                        print("  %s: list(%d) -> %s" % (k, len(v), repr(v[:3])[:100]))
                    elif isinstance(v, dict):
                        print("  %s: dict(%d) -> %s" % (k, len(v), list(v.keys())[:6]))
                    else:
                        print("  %s: %s" % (k, repr(v)[:100]))
    elif isinstance(data, dict):
        print("Type: Dict with %d keys" % len(data))
        print("Keys: %s" % list(data.keys())[:10])
        for k in list(data.keys())[:max_items]:
            v = data[k]
            print("\n--- Key '%s' ---" % k)
            if isinstance(v, dict):
                for kk in list(v.keys())[:6]:
                    vv = v[kk]
                    if isinstance(vv, (list, dict)):
                        print("  %s: %s(%d)" % (kk, type(vv).__name__, len(vv)))
                    else:
                        print("  %s: %s" % (kk, repr(vv)[:100]))
            elif isinstance(v, list):
                print("  List[%d]: %s" % (len(v), repr(v[:2])[:200]))
            else:
                print("  %s" % repr(v)[:200])


# ===================================================================
# 2. Load Features v5
# ===================================================================

def load_features(filepath):
    """Load conversations from train_*_features_v5.json"""
    logger.info("Loading features from %s...", filepath)
    with open(filepath) as f:
        data = json.load(f)

    logger.info("Loaded %d conversation records", len(data))

    # Validate structure
    sample = data[0]
    assert "prompt" in sample, "Missing 'prompt' field. Keys: %s" % list(sample.keys())
    assert "features" in sample, "Missing 'features' field. Keys: %s" % list(sample.keys())

    feat = sample["features"]
    assert "concepts_all" in feat or "concepts_prompt" in feat, \
        "Missing concept fields. Feature keys: %s" % list(feat.keys())

    logger.info("  Fields per record: %s", list(sample.keys()))
    logger.info("  Feature fields: %s", list(feat.keys()))

    return data


def extract_conversations(raw_data):
    """Extract prompt, response, concepts, weights from features v5 format."""
    conversations = []
    skipped = 0

    for idx, record in enumerate(raw_data):
        feat = record.get("features", {})

        # Get concepts: prefer concepts_all, fallback to prompt + response
        concepts = feat.get("concepts_all", [])
        if not concepts:
            cp = feat.get("concepts_prompt", [])
            cr = feat.get("concepts_response", [])
            concepts = list(set(cp + cr))

        if not concepts:
            skipped += 1
            continue

        # Get concept weights
        weights = feat.get("concept_weights", {})

        prompt = record.get("prompt", "")
        if not prompt or not prompt.strip():
            skipped += 1
            continue

        conversations.append({
            "idx": idx,
            "conv_id": record.get("conv_id", idx),
            "prompt": prompt.strip(),
            "response": record.get("response", "").strip(),
            "concepts": concepts,
            "concepts_prompt": feat.get("concepts_prompt", []),
            "concepts_response": feat.get("concepts_response", []),
            "concept_weights": weights,
            "satisfaction_score": record.get("satisfaction_score", 0.0),
        })

    logger.info("Extracted %d conversations (skipped %d)", len(conversations), skipped)
    return conversations


# ===================================================================
# 3. Build Concept Vectors & Cluster
# ===================================================================

def build_concept_vocabulary(conversations):
    """Build concept -> index mapping with IDF weights."""
    doc_freq = Counter()
    for conv in conversations:
        unique_concepts = set(conv["concepts"])
        for c in unique_concepts:
            doc_freq[c] += 1

    n_docs = len(conversations)

    # Filter: keep concepts appearing in >= 3 and <= 50% of docs
    min_df = 3
    max_df_ratio = 0.5
    vocab = {}
    idf = {}

    for concept, df in doc_freq.most_common():
        if df >= min_df and df <= n_docs * max_df_ratio:
            idx = len(vocab)
            vocab[concept] = idx
            idf[concept] = np.log(n_docs / df)

    logger.info("Vocabulary: %d concepts (from %d total, filtered min_df=%d)",
                len(vocab), len(doc_freq), min_df)
    logger.info("  Top 10: %s", [c for c, _ in doc_freq.most_common(10)])

    return vocab, idf


def build_sparse_vectors(conversations, vocab, idf):
    """Build IDF-weighted sparse concept vectors."""
    n = len(conversations)
    d = len(vocab)

    rows, cols, vals = [], [], []

    for i, conv in enumerate(conversations):
        weights = conv.get("concept_weights", {})
        for concept in conv["concepts"]:
            if concept in vocab:
                j = vocab[concept]
                # Use concept_weights if available, else IDF
                w = weights.get(concept, idf.get(concept, 1.0))
                rows.append(i)
                cols.append(j)
                vals.append(w)

    matrix = sparse.csr_matrix((vals, (rows, cols)), shape=(n, d))

    # L2 normalize
    norms = sparse.linalg.norm(matrix, axis=1)
    norms[norms == 0] = 1.0
    matrix = matrix.multiply(1.0 / norms.reshape(-1, 1))

    logger.info("Sparse vectors: %s, nnz=%d, density=%.4f",
                matrix.shape, matrix.nnz, matrix.nnz / (n * d))

    return matrix


def cluster_with_leiden(vectors, k_neighbors=15, resolution=50.0):
    """Build kNN graph and run Leiden community detection."""
    try:
        from sklearn.neighbors import NearestNeighbors
        import leidenalg
        import igraph as ig
    except ImportError as e:
        logger.error(
            "Missing dependency: %s\n"
            "Install with: pip install scikit-learn leidenalg python-igraph", e
        )
        sys.exit(1)

    n = vectors.shape[0]
    logger.info("Building %d-NN graph for %d items...", k_neighbors, n)
    t0 = time.time()

    # kNN search
    nn = NearestNeighbors(n_neighbors=min(k_neighbors + 1, n), metric="cosine", algorithm="brute")
    nn.fit(vectors)
    distances, indices = nn.kneighbors(vectors)

    # Build igraph
    edges = []
    weights = []
    for i in range(n):
        for j_idx in range(1, indices.shape[1]):  # skip self
            j = indices[i, j_idx]
            sim = 1.0 - distances[i, j_idx]
            if sim > 0:
                edges.append((i, j))
                weights.append(sim)

    logger.info("  kNN graph: %d nodes, %d edges (%.1fs)", n, len(edges), time.time() - t0)

    # Leiden
    logger.info("Running Leiden (resolution=%.1f)...", resolution)
    t0 = time.time()
    g = ig.Graph(n=n, edges=edges, directed=False)
    g.es["weight"] = weights

    partition = leidenalg.find_partition(
        g,
        leidenalg.RBConfigurationVertexPartition,
        weights="weight",
        resolution_parameter=resolution,
        seed=42,
    )

    labels = partition.membership
    n_clusters = len(set(labels))
    logger.info("  Leiden: %d clusters (%.1fs)", n_clusters, time.time() - t0)

    # Stats
    cluster_sizes = Counter(labels)
    sizes = sorted(cluster_sizes.values(), reverse=True)
    logger.info("  Cluster sizes: min=%d, max=%d, median=%d, mean=%.1f",
                min(sizes), max(sizes), sizes[len(sizes) // 2], np.mean(sizes))

    return labels


def cluster_with_kmeans(vectors, n_clusters=500):
    """Fallback: KMeans clustering if Leiden dependencies unavailable."""
    from sklearn.cluster import MiniBatchKMeans

    logger.info("Running MiniBatchKMeans (k=%d)...", n_clusters)
    t0 = time.time()

    km = MiniBatchKMeans(n_clusters=n_clusters, random_state=42, batch_size=2048)
    labels = km.fit_predict(vectors)

    logger.info("  KMeans: %d clusters (%.1fs)", n_clusters, time.time() - t0)
    return labels


# ===================================================================
# 4. Generate Cluster Labels
# ===================================================================

def generate_cluster_labels(conversations, labels, vocab):
    """Generate labels for clusters based on top weighted concepts."""
    cluster_concepts = defaultdict(Counter)

    for conv, label in zip(conversations, labels):
        for concept in conv["concepts"]:
            if concept in vocab:
                w = conv.get("concept_weights", {}).get(concept, 1.0)
                cluster_concepts[label][concept] += w

    label_map = {}
    for cid, concept_counts in cluster_concepts.items():
        top3 = [c for c, _ in concept_counts.most_common(3)]
        label_map[cid] = ", ".join(top3)

    return label_map


# ===================================================================
# 5. Output
# ===================================================================

def save_disha_format(conversations, labels, label_map, output_path):
    """Save in DISHA-expected JSONL format."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w") as f:
        for conv, cluster_id in zip(conversations, labels):
            record = {
                "prompt": conv["prompt"],
                "response": conv["response"],
                "concepts": conv["concepts"],
                "cluster_id": int(cluster_id),
                "cluster_label": label_map.get(cluster_id, "cluster_%d" % cluster_id),
                "concept_weights": conv.get("concept_weights", {}),
                "conv_id": conv.get("conv_id", conv["idx"]),
                "satisfaction_score": conv.get("satisfaction_score", 0.0),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    n = len(conversations)
    size_mb = path.stat().st_size / 1024 / 1024
    logger.info("Saved %d conversations to %s (%.1f MB)", n, path, size_mb)


def print_summary(conversations, labels):
    """Print data summary and pilot feasibility."""
    n = len(conversations)
    cluster_counts = Counter(labels)
    n_clusters = len(cluster_counts)
    sizes = sorted(cluster_counts.values(), reverse=True)

    # Concept stats
    all_concepts = Counter()
    concept_counts = []
    for conv in conversations:
        concept_counts.append(len(conv["concepts"]))
        for c in conv["concepts"]:
            all_concepts[c] += 1

    # Eligible clusters
    eligible_80 = sum(1 for s in sizes if s >= 80)
    eligible_50 = sum(1 for s in sizes if s >= 50)

    print("\n" + "=" * 60)
    print("  DISHA (दिशा) Data Preparation Summary")
    print("=" * 60)
    print("\n  Conversations: {:,}".format(n))
    print("  Clusters: {:,}".format(n_clusters))
    print("  Cluster sizes: min=%d, max=%d, median=%d, mean=%.1f" %
          (min(sizes), max(sizes), sizes[len(sizes) // 2], np.mean(sizes)))
    print("\n  Unique concepts: {:,}".format(len(all_concepts)))
    print("  Concepts/conv: min=%d, max=%d, mean=%.1f" %
          (min(concept_counts), max(concept_counts), np.mean(concept_counts)))
    print("  Top 10 concepts:")
    for concept, count in all_concepts.most_common(10):
        print("    %s: {:,} (%.1f%%)".format(count) % (concept, count / n * 100))

    print("\n  Pilot Feasibility:")
    print("    Clusters >= 80 items: %d" % eligible_80)
    print("    Clusters >= 50 items: %d" % eligible_50)

    if eligible_80 >= 10:
        pilot_n = min(10, eligible_80) * 50
        print("    OK: Ready for pilot: %d clusters x 50 queries = %d queries" %
              (min(10, eligible_80), pilot_n))
        print("    OK: Total generations: {:,} (x 15 prompts)".format(pilot_n * 15))
        cost = pilot_n * 15 * 280 / 1e6 * 2.5 + pilot_n * 15 * 500 / 1e6 * 10
        print("    OK: Estimated cost (GPT-4o): ~$%.1f" % cost)
    elif eligible_50 >= 10:
        print("    WARN: Set min_cluster_size: 50 in pilot_config.yaml")
    else:
        print("    WARN: Try lower resolution for fewer, larger clusters")

    print("=" * 60 + "\n")


# ===================================================================
# Main
# ===================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Prepare Concept-kNN v5 data for DISHA pilot test",
    )
    parser.add_argument("--features",
                        help="Features file (train_*_features_v5.json)")
    parser.add_argument("--profiles",
                        help="Cluster profiles (cluster_profiles.json)")
    parser.add_argument("--output",
                        default="disha_pilot/data/sharegpt_with_concepts.jsonl")
    parser.add_argument("--resolution", type=float, default=50.0,
                        help="Leiden resolution (higher = more clusters, default: 50.0)")
    parser.add_argument("--knn", type=int, default=15,
                        help="kNN neighbors (default: 15)")
    parser.add_argument("--use-kmeans", action="store_true",
                        help="Use KMeans instead of Leiden (no leidenalg needed)")
    parser.add_argument("--kmeans-k", type=int, default=500,
                        help="KMeans clusters (default: 500)")
    parser.add_argument("--inspect", action="store_true",
                        help="Inspect auto-detected files")
    parser.add_argument("--inspect-file",
                        help="Inspect one specific file")

    args = parser.parse_args()

    # Inspect mode
    if args.inspect_file:
        inspect_file(args.inspect_file)
        return

    if args.inspect:
        for fn in ["train_20260204_2347_features_v5.json",
                    "train_20260204_2347_features_v4.json",
                    "train_lmsys_features_v4_cleaned.json",
                    "cascade_sharegpt.json",
                    "cascade_lmsys.json",
                    "cluster_profiles.json",
                    "cluster_profiles_lmsys.json"]:
            if os.path.exists(fn):
                inspect_file(fn)
        return

    # Auto-detect features file
    if not args.features:
        for fn in ["train_20260204_2347_features_v5.json",
                    "train_20260204_2347_features_v4.json",
                    "train_lmsys_features_v4_cleaned.json"]:
            if os.path.exists(fn):
                args.features = fn
                logger.info("Auto-detected features: %s", fn)
                break

    if not args.features:
        logger.error("No features file found. Specify with --features")
        sys.exit(1)

    # Auto-detect profiles
    if not args.profiles:
        for fn in ["cluster_profiles.json", "cluster_profiles_lmsys.json",
                    "cluster_profiles_slim.json"]:
            if os.path.exists(fn):
                args.profiles = fn
                logger.info("Auto-detected profiles: %s", fn)
                break

    # Step 1: Load
    logger.info("\n" + "=" * 50)
    logger.info("Step 1: Loading features")
    logger.info("=" * 50)
    raw_data = load_features(args.features)
    conversations = extract_conversations(raw_data)

    # Step 2: Build vectors
    logger.info("\n" + "=" * 50)
    logger.info("Step 2: Building concept vectors")
    logger.info("=" * 50)
    vocab, idf = build_concept_vocabulary(conversations)
    vectors = build_sparse_vectors(conversations, vocab, idf)

    # Step 3: Cluster
    logger.info("\n" + "=" * 50)
    logger.info("Step 3: Clustering")
    logger.info("=" * 50)

    if args.use_kmeans:
        labels = cluster_with_kmeans(vectors, n_clusters=args.kmeans_k)
    else:
        try:
            labels = cluster_with_leiden(
                vectors, k_neighbors=args.knn, resolution=args.resolution
            )
        except (ImportError, ModuleNotFoundError):
            logger.warning("leidenalg not installed. Falling back to KMeans.")
            logger.warning("Install with: pip install leidenalg python-igraph")
            labels = cluster_with_kmeans(vectors, n_clusters=args.kmeans_k)

    # Step 4: Labels
    logger.info("\n" + "=" * 50)
    logger.info("Step 4: Generating cluster labels")
    logger.info("=" * 50)
    label_map = generate_cluster_labels(conversations, labels, vocab)

    # Step 5: Save
    logger.info("\n" + "=" * 50)
    logger.info("Step 5: Saving DISHA format")
    logger.info("=" * 50)
    save_disha_format(conversations, labels, label_map, args.output)

    # Summary
    print_summary(conversations, labels)

    print("Next steps:")
    print("  1. cd disha_pilot")
    print("  2. Update configs/pilot_config.yaml:")
    print("     conversation_file: \"%s\"" % args.output)
    print("  3. export OPENAI_API_KEY='sk-...'")
    print("  4. python run_pilot.py --config configs/pilot_config.yaml")


if __name__ == "__main__":
    main()
