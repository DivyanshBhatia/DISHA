"""
evaluator.py — Multi-dimensional response evaluation for DISHA pilot.

Computes:
1. LLM-as-judge quality scores
2. Semantic embeddings (SBERT)
3. Behavioral feature extraction
"""

import os
import re
import json
import time
import asyncio
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from openai import AsyncOpenAI
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

logger = logging.getLogger(__name__)

# ── Cost Estimation ──
PRICING = {
    # Per 1M tokens (input, output)
    "gpt-4o":       (2.50, 10.00),
    "gpt-4o-mini":  (0.15, 0.60),
    "gpt-4-turbo":  (10.00, 30.00),
    "meta-llama/Llama-3.3-70B-Instruct-Turbo": (0.88, 0.88),
    "meta-llama/Llama-3.1-8B-Instruct-Turbo":  (0.18, 0.18),
    "meta-llama/Llama-3.1-70B-Instruct-Turbo": (0.88, 0.88),
}


# ═══════════════════════════════════════════════════
# 1. Behavioral Feature Extraction (No API needed)
# ═══════════════════════════════════════════════════

HEDGE_WORDS = {
    "maybe", "perhaps", "might", "could", "possibly", "arguably",
    "generally", "typically", "usually", "sometimes", "often",
    "it depends", "in some cases", "it's worth noting", "keep in mind",
    "however", "although", "that said", "on the other hand",
    "i'm not sure", "i think", "i believe", "it seems",
}

CODE_PATTERN = re.compile(r"```[\s\S]*?```|`[^`]+`")
LIST_PATTERN = re.compile(r"^\s*[-*•]\s|^\s*\d+[.)]\s", re.MULTILINE)
QUESTION_PATTERN = re.compile(r"\?")
SENTENCE_PATTERN = re.compile(r"[.!?]+")


def extract_behavioral_features(response_text: str) -> dict:
    """Extract behavioral features from a single response."""
    if not response_text or response_text.startswith("[ERROR"):
        return {
            "response_length": 0,
            "word_count": 0,
            "sentence_count": 0,
            "code_block_ratio": 0.0,
            "list_structure_ratio": 0.0,
            "hedge_word_ratio": 0.0,
            "question_ratio": 0.0,
            "avg_sentence_length": 0.0,
            "has_code": False,
            "has_lists": False,
            "paragraph_count": 0,
        }

    text = response_text.strip()
    words = text.split()
    word_count = len(words)
    text_lower = text.lower()

    # Code detection
    code_matches = CODE_PATTERN.findall(text)
    code_chars = sum(len(m) for m in code_matches)
    code_ratio = code_chars / max(len(text), 1)

    # List structure
    list_matches = LIST_PATTERN.findall(text)
    lines = text.split("\n")
    list_lines = sum(1 for line in lines if LIST_PATTERN.match(line))
    list_ratio = list_lines / max(len(lines), 1)

    # Hedge words
    hedge_count = sum(1 for hw in HEDGE_WORDS if hw in text_lower)
    hedge_ratio = hedge_count / max(word_count, 1) * 10  # scale up

    # Questions
    question_count = len(QUESTION_PATTERN.findall(text))
    question_ratio = question_count / max(len(SENTENCE_PATTERN.findall(text)), 1)

    # Sentences
    sentences = [s.strip() for s in SENTENCE_PATTERN.split(text) if s.strip()]
    sentence_count = max(len(sentences), 1)
    avg_sentence_length = word_count / sentence_count

    # Paragraphs
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    return {
        "response_length": len(text),
        "word_count": word_count,
        "sentence_count": sentence_count,
        "code_block_ratio": round(code_ratio, 4),
        "list_structure_ratio": round(list_ratio, 4),
        "hedge_word_ratio": round(hedge_ratio, 4),
        "question_ratio": round(question_ratio, 4),
        "avg_sentence_length": round(avg_sentence_length, 2),
        "has_code": code_ratio > 0.01,
        "has_lists": list_ratio > 0.05,
        "paragraph_count": len(paragraphs),
    }


def compute_behavioral_features_batch(responses_df: pd.DataFrame) -> pd.DataFrame:
    """Extract behavioral features for all responses."""
    logger.info(f"Extracting behavioral features for {len(responses_df)} responses...")

    features = []
    for _, row in tqdm(responses_df.iterrows(), total=len(responses_df), desc="Behavioral features"):
        feat = extract_behavioral_features(row.get("response_text", ""))
        feat["cluster_id"] = row["cluster_id"]
        feat["query_idx"] = row["query_idx"]
        feat["prompt_id"] = row["prompt_id"]
        features.append(feat)

    feat_df = pd.DataFrame(features)
    logger.info(f"Extracted {len(feat_df.columns) - 3} features per response")
    return feat_df


# ═══════════════════════════════════════════════════
# 2. Semantic Embeddings (SBERT)
# ═══════════════════════════════════════════════════

class SemanticEvaluator:
    """Compute SBERT embeddings for response similarity analysis."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        logger.info(f"Loading SBERT model: {model_name}")
        self.model = SentenceTransformer(model_name)
        logger.info("SBERT model loaded")

    def encode_responses(self, responses_df: pd.DataFrame) -> np.ndarray:
        """Encode all response texts into embeddings."""
        texts = responses_df["response_text"].fillna("").tolist()
        # Truncate very long responses for embedding
        texts = [t[:2000] if len(t) > 2000 else t for t in texts]

        logger.info(f"Encoding {len(texts)} responses with SBERT...")
        embeddings = self.model.encode(
            texts,
            show_progress_bar=True,
            batch_size=64,
            normalize_embeddings=True,
        )
        logger.info(f"Embeddings shape: {embeddings.shape}")
        return embeddings

    def compute_pairwise_similarity(
        self,
        embeddings: np.ndarray,
        responses_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        For each (cluster, query) pair, compute pairwise cosine similarity
        across all prompt variants.
        """
        logger.info("Computing pairwise semantic similarity across prompt variants...")

        results = []
        grouped = responses_df.groupby(["cluster_id", "query_idx"])

        for (cid, qidx), group in tqdm(grouped, desc="Semantic similarity"):
            indices = group.index.tolist()
            if len(indices) < 2:
                continue

            # Get embeddings for this query's responses
            embs = embeddings[indices]
            # Cosine similarity matrix (already normalized)
            sim_matrix = embs @ embs.T

            # Extract upper triangle (exclude diagonal)
            upper_tri = sim_matrix[np.triu_indices_from(sim_matrix, k=1)]

            results.append({
                "cluster_id": cid,
                "query_idx": qidx,
                "semantic_sim_mean": float(np.mean(upper_tri)),
                "semantic_sim_std": float(np.std(upper_tri)),
                "semantic_sim_min": float(np.min(upper_tri)),
                "semantic_sim_max": float(np.max(upper_tri)),
                "semantic_variance": float(1 - np.mean(upper_tri)),  # dissimilarity as variance
                "num_prompts": len(indices),
            })

        sim_df = pd.DataFrame(results)
        logger.info(f"Computed similarity for {len(sim_df)} (cluster, query) pairs")
        return sim_df


# ═══════════════════════════════════════════════════
# 3. LLM-as-Judge Evaluation
# ═══════════════════════════════════════════════════

JUDGE_SYSTEM_PROMPT = """You are an expert evaluator assessing the quality of AI assistant responses.
Rate the response on a scale of 1-10 across these dimensions:

1. **Helpfulness** (1-10): Does the response address the user's question effectively?
2. **Accuracy** (1-10): Is the information factually correct and reliable?
3. **Completeness** (1-10): Does it cover the important aspects of the question?
4. **Clarity** (1-10): Is the response well-organized and easy to understand?

Respond ONLY with a JSON object in this exact format (no other text):
{"helpfulness": <int>, "accuracy": <int>, "completeness": <int>, "clarity": <int>, "overall": <float>}

The "overall" score should be a weighted average: 0.35*helpfulness + 0.30*accuracy + 0.20*completeness + 0.15*clarity
"""


class JudgeEvaluator:
    """LLM-as-judge for quality scoring."""

    def __init__(self, config: dict):
        llm_cfg = config["llm"]

        # Judge uses separate API credentials (may differ from generation model)
        judge_api_key_env = llm_cfg.get("judge_api_key_env", llm_cfg.get("api_key_env", "OPENAI_API_KEY"))
        api_key = os.environ.get(judge_api_key_env)
        if not api_key:
            # Fallback: try OPENAI_API_KEY directly
            api_key = os.environ.get("OPENAI_API_KEY")

        self.model = llm_cfg.get("judge_model", "gpt-4o")
        self.temperature = llm_cfg.get("judge_temperature", 0.0)
        self.max_tokens = llm_cfg.get("judge_max_tokens", 512)
        self.max_concurrent = llm_cfg.get("max_concurrent", 10)
        self.rpm = llm_cfg.get("requests_per_minute", 60)

        client_kwargs = {"api_key": api_key}
        judge_base_url = llm_cfg.get("judge_base_url")
        if judge_base_url:
            client_kwargs["base_url"] = judge_base_url
        # NOTE: do NOT use the generation base_url (e.g., Together) for judging
        self.client = AsyncOpenAI(**client_kwargs)
        self._semaphore = None  # Created lazily inside event loop

    @property
    def semaphore(self):
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(self.max_concurrent)
        return self._semaphore

    async def _judge_single(self, user_query: str, response_text: str) -> dict:
        """Judge a single response."""
        if not response_text or response_text.startswith("[ERROR"):
            return {
                "helpfulness": 0, "accuracy": 0,
                "completeness": 0, "clarity": 0, "overall": 0.0,
                "judge_error": "empty_or_error_response",
            }

        judge_input = (
            f"User Question:\n{user_query}\n\n"
            f"Assistant Response:\n{response_text[:3000]}"  # truncate for judge
        )

        for attempt in range(3):
            try:
                async with self.semaphore:
                    await asyncio.sleep(60.0 / self.rpm)  # Simple rate limit
                    response = await self.client.chat.completions.create(
                        model=self.model,
                        messages=[
                            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                            {"role": "user", "content": judge_input},
                        ],
                        temperature=self.temperature,
                        max_tokens=self.max_tokens,
                    )

                text = response.choices[0].message.content.strip()
                # Parse JSON response
                # Handle markdown code blocks
                if text.startswith("```"):
                    text = text.split("```")[1]
                    if text.startswith("json"):
                        text = text[4:]
                    text = text.strip()

                scores = json.loads(text)
                # Validate
                for key in ["helpfulness", "accuracy", "completeness", "clarity"]:
                    scores[key] = max(1, min(10, int(scores.get(key, 5))))

                scores["overall"] = round(
                    0.35 * scores["helpfulness"] +
                    0.30 * scores["accuracy"] +
                    0.20 * scores["completeness"] +
                    0.15 * scores["clarity"],
                    2,
                )
                scores["judge_error"] = None
                return scores

            except (json.JSONDecodeError, KeyError, ValueError) as e:
                if attempt < 2:
                    logger.warning(f"Judge parse error (attempt {attempt+1}): {e}")
                    await asyncio.sleep(2)
                else:
                    logger.error(f"Judge failed to parse after 3 attempts: {e}")
                    return {
                        "helpfulness": 5, "accuracy": 5,
                        "completeness": 5, "clarity": 5, "overall": 5.0,
                        "judge_error": str(e),
                    }
            except Exception as e:
                if attempt < 2:
                    await asyncio.sleep(5 * (attempt + 1))
                else:
                    return {
                        "helpfulness": 5, "accuracy": 5,
                        "completeness": 5, "clarity": 5, "overall": 5.0,
                        "judge_error": str(e),
                    }

    async def evaluate_batch(self, responses_df: pd.DataFrame) -> pd.DataFrame:
        """Evaluate all responses with LLM-as-judge."""
        logger.info(f"Running LLM-as-judge on {len(responses_df)} responses...")

        cost = estimate_judge_cost(len(responses_df), self.model)
        logger.info(f"Estimated judge cost: ${cost:.2f}")

        tasks = []
        for _, row in responses_df.iterrows():
            tasks.append(self._judge_single(row["user_query"], row["response_text"]))

        # Run with progress tracking
        scores = []
        batch_size = 50
        for i in tqdm(range(0, len(tasks), batch_size), desc="Judging responses"):
            batch = tasks[i:i + batch_size]
            batch_results = await asyncio.gather(*batch)
            scores.extend(batch_results)

        scores_df = pd.DataFrame(scores)
        scores_df["cluster_id"] = responses_df["cluster_id"].values
        scores_df["query_idx"] = responses_df["query_idx"].values
        scores_df["prompt_id"] = responses_df["prompt_id"].values

        logger.info(f"Judge evaluation complete. Mean overall: {scores_df['overall'].mean():.2f}")
        return scores_df


def estimate_judge_cost(num_responses: int, model: str = "gpt-4o") -> float:
    """Estimate cost of LLM-as-judge evaluation."""
    avg_input = 800   # query + response + system prompt
    avg_output = 80    # JSON scores
    input_rate, output_rate = PRICING.get(model, (5.0, 15.0))
    return ((num_responses * avg_input / 1e6) * input_rate +
            (num_responses * avg_output / 1e6) * output_rate)


# ═══════════════════════════════════════════════════
# 4. Combined Evaluation Pipeline
# ═══════════════════════════════════════════════════

class PilotEvaluator:
    """Orchestrates all evaluation steps."""

    def __init__(self, config: dict):
        self.config = config
        eval_cfg = config.get("evaluation", {})
        self.sbert_model = eval_cfg.get("sbert_model", "all-MiniLM-L6-v2")

    def run_all(self, responses_df: pd.DataFrame) -> dict:
        """
        Run complete evaluation pipeline.
        
        Returns dict with:
        - behavioral_df: behavioral features per response
        - semantic_df: semantic similarity per (cluster, query)
        - judge_df: quality scores per response
        - embeddings: SBERT embeddings matrix
        """
        results = {}

        # 1. Behavioral features (fast, no API)
        logger.info("Step 1/3: Extracting behavioral features...")
        results["behavioral_df"] = compute_behavioral_features_batch(responses_df)

        # 2. Semantic embeddings & similarity (local model)
        logger.info("Step 2/3: Computing semantic embeddings...")
        sem_eval = SemanticEvaluator(self.sbert_model)
        embeddings = sem_eval.encode_responses(responses_df)
        results["embeddings"] = embeddings
        results["semantic_df"] = sem_eval.compute_pairwise_similarity(
            embeddings, responses_df
        )

        # 3. LLM-as-judge (API calls)
        logger.info("Step 3/3: Running LLM-as-judge evaluation...")
        judge = JudgeEvaluator(self.config)
        results["judge_df"] = asyncio.run(judge.evaluate_batch(responses_df))

        return results
