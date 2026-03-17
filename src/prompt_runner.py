from __future__ import annotations
"""
prompt_runner.py — Async LLM generation for DISHA pilot test.

Handles:
- Async API calls with concurrency control
- Rate limiting (RPM)
- Automatic retries with exponential backoff
- Progress tracking and checkpointing
- Cost estimation
"""

import os
import json
import time
import asyncio
import logging
from pathlib import Path
from typing import Optional

import tiktoken
import pandas as pd
from openai import AsyncOpenAI
from tenacity import (
    retry, stop_after_attempt, wait_exponential,
    retry_if_exception_type, before_sleep_log
)
from tqdm.asyncio import tqdm as atqdm

logger = logging.getLogger(__name__)


# ── Cost Estimation ──

PRICING = {
    # Per 1M tokens (input, output)
    "gpt-4o":       (2.50, 10.00),
    "gpt-4o-mini":  (0.15, 0.60),
    "gpt-4-turbo":  (10.00, 30.00),
    # Together API / Llama models
    "meta-llama/Llama-3.3-70B-Instruct-Turbo": (0.88, 0.88),
    "meta-llama/Llama-3.1-8B-Instruct-Turbo":  (0.18, 0.18),
    "meta-llama/Llama-3.1-70B-Instruct-Turbo": (0.88, 0.88),
}


def estimate_cost(
    num_queries: int,
    num_prompts: int,
    avg_prompt_tokens: int = 200,
    avg_system_tokens: int = 80,
    avg_output_tokens: int = 500,
    model: str = "gpt-4o",
) -> dict:
    """Estimate total API cost for the pilot."""
    total_calls = num_queries * num_prompts
    total_input = total_calls * (avg_prompt_tokens + avg_system_tokens)
    total_output = total_calls * avg_output_tokens

    input_rate, output_rate = PRICING.get(model, (5.0, 15.0))
    input_cost = (total_input / 1_000_000) * input_rate
    output_cost = (total_output / 1_000_000) * output_rate
    total_cost = input_cost + output_cost

    return {
        "total_calls": total_calls,
        "total_input_tokens": total_input,
        "total_output_tokens": total_output,
        "input_cost_usd": round(input_cost, 2),
        "output_cost_usd": round(output_cost, 2),
        "total_cost_usd": round(total_cost, 2),
        "model": model,
    }


# ── Rate Limiter ──

class RateLimiter:
    """Token-bucket rate limiter for API requests."""

    def __init__(self, requests_per_minute: int = 60):
        self.rpm = requests_per_minute
        self.interval = 60.0 / requests_per_minute
        self._last_request = 0.0
        self._lock = None  # Created lazily inside event loop

    async def acquire(self):
        if self._lock is None:
            self._lock = asyncio.Lock()
        async with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_request
            if elapsed < self.interval:
                await asyncio.sleep(self.interval - elapsed)
            self._last_request = time.monotonic()


# ── Checkpoint Manager ──

class CheckpointManager:
    """Save/load progress to resume interrupted runs."""

    def __init__(self, checkpoint_path: str):
        self.path = Path(checkpoint_path)
        self.completed: set[str] = set()
        self._load()

    def _load(self):
        if self.path.exists():
            with open(self.path) as f:
                for line in f:
                    rec = json.loads(line.strip())
                    key = f"{rec['cluster_id']}_{rec['query_idx']}_{rec['prompt_id']}"
                    self.completed.add(key)
            logger.info(f"Loaded checkpoint: {len(self.completed)} completed tasks")

    def is_done(self, cluster_id: str, query_idx: int, prompt_id: str) -> bool:
        return f"{cluster_id}_{query_idx}_{prompt_id}" in self.completed

    def mark_done(self, record: dict):
        key = f"{record['cluster_id']}_{record['query_idx']}_{record['prompt_id']}"
        self.completed.add(key)
        with open(self.path, "a") as f:
            f.write(json.dumps(record) + "\n")


# ── Main Runner ──

class PromptRunner:
    """Async runner for generating responses across all (query, prompt) pairs."""

    def __init__(self, config: dict, templates: list[dict]):
        llm_cfg = config["llm"]
        self.model = llm_cfg["model"]
        self.temperature = llm_cfg.get("temperature", 0.7)
        self.max_tokens = llm_cfg.get("max_tokens", 1024)
        self.max_concurrent = llm_cfg.get("max_concurrent", 10)
        self.rpm = llm_cfg.get("requests_per_minute", 60)
        self.max_retries = llm_cfg.get("max_retries", 3)

        api_key = os.environ.get(llm_cfg.get("api_key_env", "OPENAI_API_KEY"))
        if not api_key:
            raise ValueError(
                f"API key not found. Set {llm_cfg.get('api_key_env', 'OPENAI_API_KEY')} env var."
            )

        client_kwargs = {"api_key": api_key}
        if llm_cfg.get("base_url"):
            client_kwargs["base_url"] = llm_cfg["base_url"]

        self.client = AsyncOpenAI(**client_kwargs)
        self.templates = templates
        self.rate_limiter = RateLimiter(self.rpm)
        self._semaphore = None  # Created lazily inside event loop

        # Stats
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_calls = 0
        self.errors = 0

    @property
    def semaphore(self):
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(self.max_concurrent)
        return self._semaphore

    async def _call_llm(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> dict:
        """Make a single LLM API call with retry logic."""
        await self.rate_limiter.acquire()

        for attempt in range(self.max_retries):
            try:
                async with self.semaphore:
                    response = await self.client.chat.completions.create(
                        model=self.model,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        temperature=self.temperature,
                        max_tokens=self.max_tokens,
                    )

                choice = response.choices[0]
                usage = response.usage

                self.total_input_tokens += usage.prompt_tokens
                self.total_output_tokens += usage.completion_tokens
                self.total_calls += 1

                return {
                    "response_text": choice.message.content,
                    "finish_reason": choice.finish_reason,
                    "input_tokens": usage.prompt_tokens,
                    "output_tokens": usage.completion_tokens,
                    "model": response.model,
                }

            except Exception as e:
                self.errors += 1
                if attempt < self.max_retries - 1:
                    wait_time = (2 ** attempt) * 5
                    logger.warning(f"API error (attempt {attempt+1}): {e}. Retrying in {wait_time}s...")
                    await asyncio.sleep(wait_time)
                else:
                    logger.error(f"API call failed after {self.max_retries} attempts: {e}")
                    return {
                        "response_text": f"[ERROR: {str(e)}]",
                        "finish_reason": "error",
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "model": self.model,
                        "error": str(e),
                    }

    async def _process_single(
        self,
        cluster_id: str,
        query_idx: int,
        prompt_text: str,
        template: dict,
        checkpoint: CheckpointManager,
    ) -> Optional[dict]:
        """Process a single (query, prompt) pair."""
        prompt_id = template["id"]

        if checkpoint.is_done(cluster_id, query_idx, prompt_id):
            return None  # Already completed

        result = await self._call_llm(
            system_prompt=template["system_prompt"],
            user_prompt=prompt_text,
        )

        record = {
            "cluster_id": cluster_id,
            "query_idx": query_idx,
            "prompt_id": prompt_id,
            "prompt_name": template["name"],
            "prompt_category": template["category"],
            "user_query": prompt_text,
            "system_prompt": template["system_prompt"],
            **result,
            "timestamp": time.time(),
        }

        checkpoint.mark_done(record)
        return record

    async def run(
        self,
        queries_df: pd.DataFrame,
        output_dir: str = "outputs",
    ) -> pd.DataFrame:
        """
        Run all (query, prompt) combinations.
        
        Args:
            queries_df: DataFrame with columns [cluster_id, query_idx, prompt, concepts]
            output_dir: Directory for checkpoints and results
            
        Returns:
            DataFrame with all responses
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        checkpoint_file = output_path / "checkpoint_responses.jsonl"
        checkpoint = CheckpointManager(str(checkpoint_file))

        # Build task list
        tasks = []
        for _, row in queries_df.iterrows():
            for template in self.templates:
                if not checkpoint.is_done(row["cluster_id"], row["query_idx"], template["id"]):
                    tasks.append((row, template))

        total_tasks = len(queries_df) * len(self.templates)
        already_done = total_tasks - len(tasks)

        # Cost estimate
        cost = estimate_cost(
            num_queries=len(queries_df),
            num_prompts=len(self.templates),
            model=self.model,
        )

        logger.info(f"═══ DISHA Pilot Run Summary ═══")
        logger.info(f"  Queries: {len(queries_df)}")
        logger.info(f"  Prompts: {len(self.templates)}")
        logger.info(f"  Total tasks: {total_tasks}")
        logger.info(f"  Already completed: {already_done}")
        logger.info(f"  Remaining: {len(tasks)}")
        logger.info(f"  Model: {self.model}")
        logger.info(f"  Estimated cost: ${cost['total_cost_usd']}")
        logger.info(f"  Estimated time: {len(tasks) / self.rpm:.0f} minutes at {self.rpm} RPM")
        logger.info(f"═════════════════════════")

        if not tasks:
            logger.info("All tasks already completed! Loading from checkpoint.")
            return self._load_results(str(checkpoint_file))

        # Confirm before spending money
        if len(tasks) > 100:
            print(f"\n{'='*60}")
            print(f"  COST ESTIMATE: ${cost['total_cost_usd']}")
            print(f"  Remaining tasks: {len(tasks)}")
            print(f"  Model: {self.model}")
            print(f"{'='*60}")
            confirm = input("  Proceed? [y/N]: ").strip().lower()
            if confirm != "y":
                logger.info("Aborted by user.")
                raise SystemExit("Aborted by user.")

        # Run with progress bar
        results = []
        pbar = atqdm(total=len(tasks), desc="Generating responses")

        # Process in batches to control concurrency
        batch_size = self.max_concurrent * 2

        for i in range(0, len(tasks), batch_size):
            batch = tasks[i:i + batch_size]
            coros = [
                self._process_single(
                    cluster_id=str(row["cluster_id"]),
                    query_idx=int(row["query_idx"]),
                    prompt_text=row["prompt"],
                    template=template,
                    checkpoint=checkpoint,
                )
                for row, template in batch
            ]
            batch_results = await asyncio.gather(*coros)

            for r in batch_results:
                if r is not None:
                    results.append(r)
            pbar.update(len(batch))

        pbar.close()

        # Final stats
        logger.info(f"═══ Run Complete ═══")
        logger.info(f"  Total API calls: {self.total_calls}")
        logger.info(f"  Total input tokens: {self.total_input_tokens:,}")
        logger.info(f"  Total output tokens: {self.total_output_tokens:,}")
        logger.info(f"  Errors: {self.errors}")
        input_cost = (self.total_input_tokens / 1e6) * PRICING.get(self.model, (5, 15))[0]
        output_cost = (self.total_output_tokens / 1e6) * PRICING.get(self.model, (5, 15))[1]
        logger.info(f"  Actual cost: ~${input_cost + output_cost:.2f}")
        logger.info(f"═══════════════════")

        return self._load_results(str(checkpoint_file))

    def _load_results(self, checkpoint_file: str) -> pd.DataFrame:
        """Load all results from checkpoint file."""
        records = []
        with open(checkpoint_file) as f:
            for line in f:
                records.append(json.loads(line.strip()))
        return pd.DataFrame(records)


# ── Synchronous wrapper ──

def run_pilot_generation(
    config: dict,
    queries_df: pd.DataFrame,
    templates: list[dict],
) -> pd.DataFrame:
    """Synchronous wrapper for the async runner."""
    runner = PromptRunner(config, templates)
    output_dir = config.get("output", {}).get("dir", "outputs")
    return asyncio.run(runner.run(queries_df, output_dir))
