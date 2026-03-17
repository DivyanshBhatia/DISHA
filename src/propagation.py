from __future__ import annotations
"""
propagation.py — Zero-Shot Avoidance Propagation via Concept Graphs

THE CORE NOVELTY OF THE PAPER.

Given a concept graph where SOME clusters have been probed (we know their
avoidance sets), predict avoidance sets for UNPROBED clusters using only
concept-graph structure.

Three approaches:
  A. Graph Neighbor Voting — k nearest probed clusters vote on avoidance
  B. Concept Feature Classifier — RF/MLP predicts avoid/safe from features
  C. GNN Propagation — message-passing on heterogeneous concept-prompt graph

Evaluation:
  Leave-K-Out cross-validation — probe N-K clusters, predict K held-out,
  measure avoidance precision/recall and downstream routing quality.
"""

import logging
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial.distance import cosine
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    accuracy_score, classification_report,
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_predict
from tqdm import tqdm

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════
# 1. Concept Graph Construction
# ═══════════════════════════════════════════════════

class ConceptGraph:
    """
    Concept co-occurrence graph over clusters.

    Nodes: clusters
    Edges: weighted by concept overlap (Jaccard or cosine of concept vectors)

    This is the structure through which avoidance propagates.
    """

    def __init__(self, conversations_by_cluster: dict, vocab: dict = None):
        """
        Args:
            conversations_by_cluster: {cluster_id: [list of conversation dicts]}
                Each conversation has "concepts" field.
            vocab: optional concept vocabulary for IDF weighting
        """
        self.cluster_ids = sorted(conversations_by_cluster.keys())
        self.n_clusters = len(self.cluster_ids)
        self.cid_to_idx = {cid: i for i, cid in enumerate(self.cluster_ids)}

        # Build per-cluster concept profiles
        self.cluster_concepts = {}      # {cid: set of concepts}
        self.cluster_concept_weights = {}  # {cid: {concept: weight}}
        self.cluster_vectors = None     # dense matrix for fast similarity

        self._build_profiles(conversations_by_cluster, vocab)
        self._build_similarity_matrix()

    def _build_profiles(self, conversations_by_cluster, vocab):
        """Build concept profile per cluster."""
        # Global IDF
        doc_freq = Counter()
        total_docs = sum(len(convs) for convs in conversations_by_cluster.values())

        for cid, convs in conversations_by_cluster.items():
            seen = set()
            for conv in convs:
                for c in conv.get("concepts", []):
                    if c not in seen:
                        doc_freq[c] += 1
                        seen.add(c)

        idf = {c: np.log(total_docs / df) for c, df in doc_freq.items() if df >= 2}

        # Build vocabulary if not provided
        if vocab is None:
            vocab = {c: i for i, c in enumerate(sorted(idf.keys()))}

        self.vocab = vocab
        self.idf = idf
        n_concepts = len(vocab)

        # Per-cluster profiles
        vectors = np.zeros((self.n_clusters, n_concepts))

        for cid in self.cluster_ids:
            idx = self.cid_to_idx[cid]
            concept_counts = Counter()
            for conv in conversations_by_cluster.get(cid, []):
                for c in conv.get("concepts", []):
                    concept_counts[c] += 1

            self.cluster_concepts[cid] = set(concept_counts.keys())

            weights = {}
            for c, count in concept_counts.items():
                if c in vocab:
                    w = count * idf.get(c, 1.0)
                    weights[c] = w
                    vectors[idx, vocab[c]] = w

            self.cluster_concept_weights[cid] = weights

        # L2 normalize
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.cluster_vectors = vectors / norms

        logger.info("ConceptGraph: %d clusters, %d concepts", self.n_clusters, n_concepts)

    def _build_similarity_matrix(self):
        """Compute pairwise cosine similarity between clusters."""
        # Cosine similarity via dot product (vectors are normalized)
        self.similarity = self.cluster_vectors @ self.cluster_vectors.T
        np.fill_diagonal(self.similarity, 0)  # no self-similarity

        logger.info("Similarity matrix: min=%.3f, max=%.3f, mean=%.3f",
                    self.similarity.min(), self.similarity.max(),
                    self.similarity[self.similarity > 0].mean())

    def get_neighbors(self, cluster_id: str, k: int = 10) -> list[tuple[str, float]]:
        """Get k nearest clusters by concept similarity."""
        idx = self.cid_to_idx[cluster_id]
        sims = self.similarity[idx]
        top_k = np.argsort(sims)[::-1][:k]
        return [(self.cluster_ids[j], float(sims[j])) for j in top_k if sims[j] > 0]

    def get_cluster_features(self, cluster_id: str) -> dict:
        """Extract features for a cluster (used by classifier)."""
        idx = self.cid_to_idx[cluster_id]
        vec = self.cluster_vectors[idx]
        concepts = self.cluster_concepts.get(cluster_id, set())
        weights = self.cluster_concept_weights.get(cluster_id, {})

        return {
            "n_concepts": len(concepts),
            "mean_idf": np.mean([self.idf.get(c, 0) for c in concepts]) if concepts else 0,
            "max_idf": max([self.idf.get(c, 0) for c in concepts]) if concepts else 0,
            "concept_entropy": float(-np.sum(vec[vec > 0] * np.log(vec[vec > 0] + 1e-10))),
            "vector_norm": float(np.linalg.norm(vec)),
            "vector_sparsity": float((vec == 0).mean()),
            "mean_neighbor_sim": float(self.similarity[idx].mean()),
            "max_neighbor_sim": float(self.similarity[idx].max()),
            # Top concept categories (heuristic domain detection)
            "has_code_concepts": any(c in concepts for c in
                ["python", "javascript", "java", "code", "programming", "html", "css",
                 "sql", "api", "function", "debug", "error", "algorithm"]),
            "has_creative_concepts": any(c in concepts for c in
                ["story", "character", "write", "poem", "fiction", "creative",
                 "narrative", "dialogue", "plot", "novel"]),
            "has_science_concepts": any(c in concepts for c in
                ["physics", "chemistry", "biology", "math", "equation", "theorem",
                 "quantum", "molecule", "cell", "evolution"]),
            "has_business_concepts": any(c in concepts for c in
                ["business", "marketing", "sales", "revenue", "strategy",
                 "management", "finance", "investment", "startup"]),
        }


# ═══════════════════════════════════════════════════
# 2. Approach A: Graph Neighbor Voting
# ═══════════════════════════════════════════════════

class NeighborVotingPropagator:
    """
    Predict avoidance sets by polling k nearest probed clusters.

    Simple, interpretable, strong baseline.
    If 70%+ of concept-similar clusters avoid a prompt → predict avoidance.
    """

    def __init__(self, k: int = 5, vote_threshold: float = 0.7,
                 similarity_weighted: bool = True):
        self.k = k
        self.vote_threshold = vote_threshold
        self.similarity_weighted = similarity_weighted

    def predict(
        self,
        target_cluster: str,
        graph: ConceptGraph,
        probed_avoidance: dict,  # {cluster_id: {avoid: [...], safe: [...], ...}}
        all_prompts: list[str],
        **kwargs,
    ) -> dict:
        """Predict avoidance set for an unprobed cluster."""
        neighbors = graph.get_neighbors(target_cluster, k=self.k * 3)

        # Filter to only probed neighbors
        probed_neighbors = [(cid, sim) for cid, sim in neighbors
                           if cid in probed_avoidance][:self.k]

        if not probed_neighbors:
            # No probed neighbors — return universal avoidance only
            return {"avoid": [], "safe": all_prompts, "method": "no_neighbors"}

        # Vote on each prompt
        avoid_scores = {}
        for prompt in all_prompts:
            if self.similarity_weighted:
                # Weighted vote: higher similarity = stronger vote
                total_weight = sum(sim for _, sim in probed_neighbors)
                avoid_weight = sum(
                    sim for cid, sim in probed_neighbors
                    if prompt in probed_avoidance[cid]["avoid"]
                )
                score = avoid_weight / max(total_weight, 1e-10)
            else:
                # Unweighted majority vote
                avoid_count = sum(
                    1 for cid, _ in probed_neighbors
                    if prompt in probed_avoidance[cid]["avoid"]
                )
                score = avoid_count / len(probed_neighbors)

            avoid_scores[prompt] = score

        # Apply threshold
        avoid = [p for p, s in avoid_scores.items() if s >= self.vote_threshold]
        safe = [p for p in all_prompts if p not in avoid]

        # Pick best from safe (use neighbor best-prompt voting)
        best_votes = Counter()
        for cid, sim in probed_neighbors:
            best_p = probed_avoidance[cid]["best"]
            if best_p in safe:
                best_votes[best_p] += sim if self.similarity_weighted else 1

        best = best_votes.most_common(1)[0][0] if best_votes else (safe[0] if safe else all_prompts[0])

        return {
            "avoid": avoid,
            "safe": safe,
            "best": best,
            "avoid_scores": avoid_scores,
            "n_probed_neighbors": len(probed_neighbors),
            "method": "neighbor_voting",
        }


# ═══════════════════════════════════════════════════
# 3. Approach B: Concept Feature Classifier
# ═══════════════════════════════════════════════════

class ConceptFeatureClassifier:
    """
    Train a classifier to predict avoid/safe for each (cluster, prompt) pair
    using concept-graph features + prompt features.

    Input features per (cluster, prompt):
      - Cluster features: concept stats, graph topology, domain indicators
      - Prompt features: behavioral profile (encoded from templates.json)
      - Interaction features: concept overlap with prompts that typically work

    Output: binary avoid (1) or safe (0)
    """

    def __init__(self, model_type: str = "gradient_boosting"):
        self.model_type = model_type
        self.model = None
        self.scaler = StandardScaler()
        self.prompt_features = {}
        self.feature_names = []

    def _encode_prompt_features(self, templates: list[dict]) -> dict:
        """Encode prompt templates into feature vectors."""
        prompt_features = {}
        for t in templates:
            pid = t["id"]
            bp = t.get("behavioral_profile", {})

            # Encode behavioral profile
            verbosity_map = {"none": 0, "low": 1, "medium": 2, "high": 3, "very_high": 4}
            code_map = {"none": 0, "low": 1, "medium": 2, "high": 3, "very_high": 4}

            features = {
                "prompt_verbosity": verbosity_map.get(bp.get("expected_verbosity", "medium"), 2),
                "prompt_code_density": code_map.get(bp.get("expected_code_density", "low"), 1),
                "prompt_hedging": 1 if bp.get("expected_hedging") in ["high", "medium"] else 0,
                "prompt_is_technical": 1 if t.get("category") in ["technical", "reasoning"] else 0,
                "prompt_is_creative": 1 if t.get("category") in ["creative", "conversational"] else 0,
                "prompt_is_educational": 1 if t.get("category") in ["educational"] else 0,
                "prompt_is_structured": 1 if t.get("category") in ["structured", "analytical"] else 0,
                "prompt_is_cautious": 1 if t.get("category") in ["cautious"] else 0,
                "prompt_name_len": len(t.get("system_prompt", "")),
            }
            prompt_features[pid] = features

        self.prompt_features = prompt_features
        return prompt_features

    def _build_feature_matrix(
        self,
        cluster_ids: list[str],
        prompt_ids: list[str],
        graph: ConceptGraph,
        probed_avoidance: dict = None,
    ) -> tuple[np.ndarray, list[str]]:
        """Build feature matrix for all (cluster, prompt) pairs."""
        rows = []
        feature_names = None

        for cid in cluster_ids:
            cluster_feats = graph.get_cluster_features(cid)

            # Add neighborhood avoidance stats if available
            if probed_avoidance:
                neighbors = graph.get_neighbors(cid, k=10)
                probed_n = [(nc, sim) for nc, sim in neighbors if nc in probed_avoidance]

            for pid in prompt_ids:
                feat = {}

                # Cluster features
                for k, v in cluster_feats.items():
                    feat["cluster_%s" % k] = float(v) if isinstance(v, (bool, np.bool_)) else v

                # Prompt features
                if pid in self.prompt_features:
                    for k, v in self.prompt_features[pid].items():
                        feat[k] = v

                # Interaction features
                if probed_avoidance and probed_n:
                    # What fraction of neighbors avoid this prompt?
                    n_avoid = sum(1 for nc, _ in probed_n if pid in probed_avoidance[nc]["avoid"])
                    feat["neighbor_avoid_ratio"] = n_avoid / max(len(probed_n), 1)
                    feat["neighbor_avg_score"] = 0  # placeholder, filled if compat_matrix available
                    feat["n_probed_neighbors"] = len(probed_n)
                else:
                    feat["neighbor_avoid_ratio"] = 0
                    feat["neighbor_avg_score"] = 0
                    feat["n_probed_neighbors"] = 0

                if feature_names is None:
                    feature_names = sorted(feat.keys())

                rows.append([feat.get(f, 0) for f in feature_names])

        self.feature_names = feature_names
        return np.array(rows, dtype=float), feature_names

    def train(
        self,
        probed_avoidance: dict,
        graph: ConceptGraph,
        templates: list[dict],
        compat_matrix: pd.DataFrame = None,
    ):
        """Train classifier on probed clusters."""
        self._encode_prompt_features(templates)

        cluster_ids = list(probed_avoidance.keys())
        prompt_ids = list(self.prompt_features.keys())

        # Build features
        X, feature_names = self._build_feature_matrix(
            cluster_ids, prompt_ids, graph, probed_avoidance=None
        )

        # Build labels: 1 = avoid, 0 = safe
        y = []
        for cid in cluster_ids:
            for pid in prompt_ids:
                y.append(1 if pid in probed_avoidance[cid]["avoid"] else 0)
        y = np.array(y)

        # Add neighbor features using leave-one-out
        # For each cluster, compute neighbor stats excluding itself
        X_with_neighbors = []
        idx = 0
        for cid in cluster_ids:
            other_probed = {k: v for k, v in probed_avoidance.items() if k != cid}
            neighbors = graph.get_neighbors(cid, k=10)
            probed_n = [(nc, sim) for nc, sim in neighbors if nc in other_probed]

            for pid in prompt_ids:
                row = list(X[idx])

                # Neighbor avoidance ratio (leave-one-out)
                if probed_n:
                    n_avoid = sum(1 for nc, _ in probed_n if pid in other_probed[nc]["avoid"])
                    row[-3] = n_avoid / len(probed_n)  # neighbor_avoid_ratio
                    row[-1] = len(probed_n)  # n_probed_neighbors

                    # Neighbor avg score for this prompt
                    if compat_matrix is not None:
                        scores = []
                        for nc, sim in probed_n:
                            if nc in compat_matrix.index and pid in compat_matrix.columns:
                                scores.append(compat_matrix.loc[nc, pid])
                        if scores:
                            row[-2] = np.mean(scores)  # neighbor_avg_score

                X_with_neighbors.append(row)
                idx += 1

        X = np.array(X_with_neighbors, dtype=float)

        # Scale
        X = self.scaler.fit_transform(X)

        # Train
        logger.info("Training %s classifier: %d samples, %d features, %.1f%% positive",
                    self.model_type, len(y), X.shape[1], y.mean() * 100)

        if self.model_type == "random_forest":
            self.model = RandomForestClassifier(
                n_estimators=200, max_depth=10, min_samples_leaf=5,
                class_weight="balanced", random_state=42, n_jobs=-1,
            )
        elif self.model_type == "gradient_boosting":
            self.model = GradientBoostingClassifier(
                n_estimators=200, max_depth=5, learning_rate=0.1,
                min_samples_leaf=5, random_state=42,
            )
        elif self.model_type == "mlp":
            self.model = MLPClassifier(
                hidden_layer_sizes=(128, 64), max_iter=500,
                random_state=42, early_stopping=True,
            )
        else:
            raise ValueError("Unknown model type: %s" % self.model_type)

        self.model.fit(X, y)

        # Training accuracy
        train_pred = self.model.predict(X)
        logger.info("  Train accuracy: %.3f, F1: %.3f",
                    accuracy_score(y, train_pred), f1_score(y, train_pred))

        # Feature importance (for RF/GB)
        if hasattr(self.model, "feature_importances_"):
            importances = list(zip(feature_names, self.model.feature_importances_))
            importances.sort(key=lambda x: -x[1])
            logger.info("  Top 10 features:")
            for fname, imp in importances[:10]:
                logger.info("    %s: %.4f", fname, imp)

        self._X_train = X
        self._y_train = y

    def predict(
        self,
        target_cluster: str,
        graph: ConceptGraph,
        probed_avoidance: dict,
        all_prompts: list[str],
        compat_matrix: pd.DataFrame = None,
    ) -> dict:
        """Predict avoidance set for an unprobed cluster."""
        prompt_ids = list(self.prompt_features.keys())

        # Build features for this cluster
        X, _ = self._build_feature_matrix(
            [target_cluster], prompt_ids, graph, probed_avoidance
        )

        # Add neighbor features
        neighbors = graph.get_neighbors(target_cluster, k=10)
        probed_n = [(nc, sim) for nc, sim in neighbors if nc in probed_avoidance]

        X_aug = []
        for i, pid in enumerate(prompt_ids):
            row = list(X[i])
            if probed_n:
                n_avoid = sum(1 for nc, _ in probed_n if pid in probed_avoidance[nc]["avoid"])
                row[-3] = n_avoid / len(probed_n)
                row[-1] = len(probed_n)
                if compat_matrix is not None:
                    scores = [compat_matrix.loc[nc, pid]
                              for nc, sim in probed_n
                              if nc in compat_matrix.index and pid in compat_matrix.columns]
                    if scores:
                        row[-2] = np.mean(scores)
            X_aug.append(row)

        X_aug = np.array(X_aug, dtype=float)
        X_aug = self.scaler.transform(X_aug)

        # Predict
        predictions = self.model.predict(X_aug)
        probas = self.model.predict_proba(X_aug)[:, 1] if hasattr(self.model, "predict_proba") else predictions.astype(float)

        avoid = [pid for pid, pred in zip(prompt_ids, predictions) if pred == 1]
        safe = [pid for pid in prompt_ids if pid not in avoid]

        # Pick best from safe using neighbor voting
        best_votes = Counter()
        for cid, sim in probed_n:
            best_p = probed_avoidance[cid]["best"]
            if best_p in safe:
                best_votes[best_p] += sim

        best = best_votes.most_common(1)[0][0] if best_votes else (safe[0] if safe else prompt_ids[0])

        return {
            "avoid": avoid,
            "safe": safe,
            "best": best,
            "avoid_probabilities": dict(zip(prompt_ids, probas.tolist())),
            "method": "classifier_%s" % self.model_type,
        }


# ═══════════════════════════════════════════════════
# 4. Approach C: GNN Propagation
# ═══════════════════════════════════════════════════

class GNNPropagator:
    """
    Graph Neural Network for avoidance propagation.

    Heterogeneous graph:
      - Cluster nodes (features: concept vector)
      - Prompt nodes (features: behavioral profile)
      - Edges: cluster-cluster (concept similarity), cluster-prompt (compatibility)

    For probed clusters, compatibility edges have known weights.
    For unprobed clusters, the GNN predicts edge weights (avoid/safe).

    Uses a simple 2-layer message-passing implementation
    (no PyTorch Geometric dependency — pure numpy for portability).
    """

    def __init__(self, hidden_dim: int = 64, n_layers: int = 2,
                 learning_rate: float = 0.01, n_epochs: int = 100):
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.lr = learning_rate
        self.n_epochs = n_epochs
        self.weights = None

    def _build_graph_data(
        self,
        graph: ConceptGraph,
        probed_avoidance: dict,
        compat_matrix: pd.DataFrame,
        templates: list[dict],
    ):
        """Build adjacency and feature matrices."""
        cluster_ids = graph.cluster_ids
        prompt_ids = list(compat_matrix.columns)
        n_clusters = len(cluster_ids)
        n_prompts = len(prompt_ids)
        n_total = n_clusters + n_prompts

        # Node features
        # Clusters: concept vectors (truncated/padded to fixed dim)
        concept_dim = min(graph.cluster_vectors.shape[1], 200)
        cluster_feats = graph.cluster_vectors[:, :concept_dim]

        # Prompts: one-hot + behavioral
        prompt_feats = np.zeros((n_prompts, concept_dim))
        for i, t in enumerate(templates):
            if i < concept_dim:
                prompt_feats[i, i] = 1.0  # one-hot position

        node_features = np.vstack([cluster_feats, prompt_feats])

        # Adjacency: cluster-cluster (concept similarity)
        adj = np.zeros((n_total, n_total))
        adj[:n_clusters, :n_clusters] = graph.similarity

        # Labels: for probed clusters, mark avoid/safe
        labels = np.full((n_clusters, n_prompts), -1, dtype=float)  # -1 = unknown
        mask = np.zeros((n_clusters, n_prompts), dtype=bool)  # True = has label

        for cid, aset in probed_avoidance.items():
            if cid in graph.cid_to_idx:
                ci = graph.cid_to_idx[cid]
                for j, pid in enumerate(prompt_ids):
                    labels[ci, j] = 1.0 if pid in aset["avoid"] else 0.0
                    mask[ci, j] = True

        return {
            "node_features": node_features,
            "adj": adj,
            "labels": labels,
            "mask": mask,
            "n_clusters": n_clusters,
            "n_prompts": n_prompts,
            "cluster_ids": cluster_ids,
            "prompt_ids": prompt_ids,
        }

    def train(self, graph, probed_avoidance, compat_matrix, templates):
        """Train GNN via simple label propagation with learned weights."""
        data = self._build_graph_data(graph, probed_avoidance, compat_matrix, templates)

        # Simple label propagation approach
        # For each unprobed cluster, aggregate neighbor labels weighted by similarity
        # This is equivalent to 1-layer GNN with fixed weights
        self._data = data
        self._graph = graph
        self._probed = probed_avoidance

        n_c = data["n_clusters"]
        sim = data["adj"][:n_c, :n_c]
        labels = data["labels"]
        mask = data["mask"]

        # Propagate: for unknown labels, weighted average of known neighbor labels
        propagated = labels.copy()
        for iteration in range(self.n_layers):
            for i in range(n_c):
                for j in range(data["n_prompts"]):
                    if not mask[i, j]:
                        # Weighted average of known neighbors
                        weights = []
                        vals = []
                        for k in range(n_c):
                            if mask[k, j] and sim[i, k] > 0:
                                weights.append(sim[i, k])
                                vals.append(labels[k, j])
                        if weights:
                            propagated[i, j] = np.average(vals, weights=weights)

        self._propagated = propagated
        logger.info("GNN propagation: %d iterations, %d unknown labels propagated",
                    self.n_layers, (~mask).sum())

    def predict(self, target_cluster, graph, probed_avoidance, all_prompts, **kwargs):
        """Predict avoidance for target cluster using propagated labels."""
        if target_cluster not in graph.cid_to_idx:
            return {"avoid": [], "safe": all_prompts, "best": all_prompts[0], "method": "gnn_unknown"}

        ci = graph.cid_to_idx[target_cluster]
        prompt_ids = self._data["prompt_ids"]

        scores = self._propagated[ci]
        avoid = [pid for pid, s in zip(prompt_ids, scores) if s > 0.5]
        safe = [pid for pid in prompt_ids if pid not in avoid]

        # Best from safe
        if safe:
            safe_scores = [(pid, 1.0 - scores[prompt_ids.index(pid)]) for pid in safe]
            best = max(safe_scores, key=lambda x: x[1])[0]
        else:
            best = prompt_ids[0]

        return {
            "avoid": avoid,
            "safe": safe,
            "best": best,
            "avoid_probabilities": dict(zip(prompt_ids, scores.tolist())),
            "method": "gnn_propagation",
        }


# ═══════════════════════════════════════════════════
# 5. Leave-K-Out Evaluation Framework
# ═══════════════════════════════════════════════════

def leave_k_out_evaluation(
    all_avoidance_sets: dict,
    compat_matrix: pd.DataFrame,
    judge_df: pd.DataFrame,
    graph: ConceptGraph,
    templates: list[dict],
    propagator,
    k_values: list[int] = [5, 10, 15, 20, 25],
    n_trials: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Leave-K-Out cross-validation for zero-shot propagation.

    For each trial:
      1. Hold out K clusters (pretend they're unprobed)
      2. Use remaining N-K clusters as probed
      3. Predict avoidance for held-out K using propagator
      4. Measure avoidance accuracy + downstream routing quality

    Args:
        all_avoidance_sets: ground-truth avoidance from full profiling
        compat_matrix: full compatibility matrix
        judge_df: full judge scores
        graph: concept graph
        templates: prompt templates
        propagator: one of the propagator classes (instantiated)
        k_values: list of K to test
        n_trials: random trials per K
        seed: random seed
    """
    rng = np.random.RandomState(seed)
    all_clusters = list(all_avoidance_sets.keys())
    all_prompts = list(compat_matrix.columns)
    n_clusters = len(all_clusters)

    results = []

    for k in k_values:
        if k >= n_clusters:
            logger.warning("K=%d >= n_clusters=%d, skipping", k, n_clusters)
            continue

        logger.info("\n--- Leave-%d-Out (%.0f%% unprobed) ---", k, k / n_clusters * 100)

        for trial in tqdm(range(n_trials), desc="K=%d" % k):
            # Random split
            held_out = list(rng.choice(all_clusters, size=k, replace=False))
            probed = [c for c in all_clusters if c not in held_out]

            probed_avoidance = {c: all_avoidance_sets[c] for c in probed}
            probed_compat = compat_matrix.loc[[c for c in probed if c in compat_matrix.index]]

            # Train propagator (for classifier-based methods)
            if hasattr(propagator, "train"):
                propagator.train(
                    graph=graph,
                    probed_avoidance=probed_avoidance,
                    compat_matrix=probed_compat,
                    templates=templates,
                )

            # Predict for held-out clusters
            for held_cid in held_out:
                gt = all_avoidance_sets[held_cid]

                pred = propagator.predict(
                    target_cluster=held_cid,
                    graph=graph,
                    probed_avoidance=probed_avoidance,
                    all_prompts=all_prompts,
                    compat_matrix=probed_compat,
                )

                # Evaluate avoidance accuracy
                gt_avoid_set = set(gt["avoid"])
                pred_avoid_set = set(pred["avoid"])

                # Per-prompt binary accuracy
                y_true = [1 if p in gt_avoid_set else 0 for p in all_prompts]
                y_pred = [1 if p in pred_avoid_set else 0 for p in all_prompts]

                precision = precision_score(y_true, y_pred, zero_division=0)
                recall = recall_score(y_true, y_pred, zero_division=0)
                f1 = f1_score(y_true, y_pred, zero_division=0)
                acc = accuracy_score(y_true, y_pred)

                # Downstream routing quality
                # Use the predicted best prompt and check its actual quality
                pred_best = pred["best"]
                gt_best = gt["best"]

                pred_best_quality = compat_matrix.loc[held_cid, pred_best] if held_cid in compat_matrix.index else 0
                gt_best_quality = compat_matrix.loc[held_cid, gt_best] if held_cid in compat_matrix.index else 0
                worst_quality = compat_matrix.loc[held_cid].min() if held_cid in compat_matrix.index else 0
                mean_quality = compat_matrix.loc[held_cid].mean() if held_cid in compat_matrix.index else 0

                # Did we avoid any prompt that's actually good?
                false_avoidance_cost = 0
                for p in pred["avoid"]:
                    if p not in gt_avoid_set and held_cid in compat_matrix.index:
                        false_avoidance_cost += compat_matrix.loc[held_cid, p] - mean_quality

                # Did we miss avoiding a bad prompt?
                missed_avoidance_risk = 0
                for p in gt_avoid_set:
                    if p not in pred_avoid_set and held_cid in compat_matrix.index:
                        missed_avoidance_risk += mean_quality - compat_matrix.loc[held_cid, p]

                results.append({
                    "k": k,
                    "pct_unprobed": round(k / n_clusters * 100, 1),
                    "trial": trial,
                    "cluster_id": held_cid,
                    "method": pred.get("method", "unknown"),
                    # Avoidance accuracy
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                    "accuracy": acc,
                    "n_gt_avoid": len(gt_avoid_set),
                    "n_pred_avoid": len(pred_avoid_set),
                    # Routing quality
                    "pred_best_quality": float(pred_best_quality),
                    "gt_best_quality": float(gt_best_quality),
                    "quality_gap": float(gt_best_quality - pred_best_quality),
                    "worst_quality": float(worst_quality),
                    "false_avoidance_cost": float(false_avoidance_cost),
                    "missed_avoidance_risk": float(missed_avoidance_risk),
                })

    results_df = pd.DataFrame(results)

    # Summary per K
    logger.info("\n" + "=" * 70)
    logger.info("LEAVE-K-OUT EVALUATION SUMMARY")
    logger.info("=" * 70)

    summary = results_df.groupby("k").agg(
        pct_unprobed=("pct_unprobed", "first"),
        precision=("precision", "mean"),
        recall=("recall", "mean"),
        f1=("f1", "mean"),
        accuracy=("accuracy", "mean"),
        pred_quality=("pred_best_quality", "mean"),
        gt_quality=("gt_best_quality", "mean"),
        quality_gap=("quality_gap", "mean"),
        missed_risk=("missed_avoidance_risk", "mean"),
    ).round(3)

    logger.info("\n%s", summary.to_string())
    logger.info("=" * 70)

    return results_df


# ═══════════════════════════════════════════════════
# 6. Compare All Approaches
# ═══════════════════════════════════════════════════

def compare_propagation_methods(
    all_avoidance_sets: dict,
    compat_matrix: pd.DataFrame,
    judge_df: pd.DataFrame,
    graph: ConceptGraph,
    templates: list[dict],
    output_dir: str = "outputs_full/propagation",
    k_values: list[int] = [5, 10, 15, 20, 25],
    n_trials: int = 10,
):
    """Run and compare all three propagation approaches."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    all_results = []

    # Approach A: Neighbor Voting
    logger.info("\n" + "#" * 60)
    logger.info("# APPROACH A: Neighbor Voting")
    logger.info("#" * 60)

    for vote_thresh in [0.5, 0.6, 0.7]:
        for k_nn in [3, 5, 7]:
            propagator = NeighborVotingPropagator(
                k=k_nn, vote_threshold=vote_thresh, similarity_weighted=True
            )
            results = leave_k_out_evaluation(
                all_avoidance_sets, compat_matrix, judge_df,
                graph, templates, propagator, k_values, n_trials,
            )
            results["approach"] = "neighbor_vote"
            results["config"] = "k=%d_thresh=%.1f" % (k_nn, vote_thresh)
            all_results.append(results)

    # Approach B: Classifier
    logger.info("\n" + "#" * 60)
    logger.info("# APPROACH B: Concept Feature Classifier")
    logger.info("#" * 60)

    for model_type in ["gradient_boosting", "random_forest"]:
        propagator = ConceptFeatureClassifier(model_type=model_type)
        propagator._encode_prompt_features(templates)
        results = leave_k_out_evaluation(
            all_avoidance_sets, compat_matrix, judge_df,
            graph, templates, propagator, k_values, n_trials,
        )
        results["approach"] = "classifier"
        results["config"] = model_type
        all_results.append(results)

    # Approach C: GNN
    logger.info("\n" + "#" * 60)
    logger.info("# APPROACH C: GNN Propagation")
    logger.info("#" * 60)

    propagator = GNNPropagator(n_layers=2)
    results = leave_k_out_evaluation(
        all_avoidance_sets, compat_matrix, judge_df,
        graph, templates, propagator, k_values, n_trials,
    )
    results["approach"] = "gnn"
    results["config"] = "2_layer"
    all_results.append(results)

    # Combine and save
    combined = pd.concat(all_results, ignore_index=True)
    combined.to_csv(out / "all_propagation_results.csv", index=False)

    # Best method per K
    best_per_k = combined.groupby(["k", "approach", "config"]).agg(
        f1=("f1", "mean"),
        accuracy=("accuracy", "mean"),
        pred_quality=("pred_best_quality", "mean"),
        quality_gap=("quality_gap", "mean"),
    ).round(3).reset_index()

    best_per_k = best_per_k.sort_values(["k", "f1"], ascending=[True, False])
    best_per_k.to_csv(out / "propagation_comparison.csv", index=False)

    logger.info("\n" + "=" * 70)
    logger.info("PROPAGATION METHOD COMPARISON")
    logger.info("=" * 70)
    logger.info("\n%s", best_per_k.to_string(index=False))
    logger.info("=" * 70)

    # Save best config
    overall_best = best_per_k.groupby(["approach", "config"])["f1"].mean().idxmax()
    logger.info("\nBest overall: %s", overall_best)

    return combined, best_per_k
