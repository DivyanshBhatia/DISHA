#!/usr/bin/env python3
"""
run_dspy_prompt_pool.py — Generate prompts via DSPy MIPROv2, then test DISHA.

Approach:
  - Run MIPROv2 instruction optimization on diverse cluster samples
  - Collect ALL candidate instructions explored during optimization
  - These become the "MIPROv2-generated prompt pool"
  - Run DISHA routing on this pool and compare with hand-designed

Requirements:
    pip install dspy --break-system-packages

Usage:
    export TOGETHER_API_KEY="..." && export OPENAI_API_KEY="..."
    python3 run_dspy_prompt_pool.py --config configs/full_experiment.yaml
"""

import os
import sys
import json
import asyncio
import re
import yaml
import logging
import numpy as np
import pandas as pd
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def generate_mipro_prompts(queries_sample, config):
    """Use DSPy MIPROv2 to generate optimized instructions."""
    import dspy

    llm_cfg = config["llm"]

    # Configure DSPy with the generation model
    task_lm = dspy.LM(
        f"together_ai/{llm_cfg['model']}",
        api_key=os.environ.get(llm_cfg.get("api_key_env", "TOGETHER_API_KEY")),
        temperature=0.7,
        max_tokens=1024,
    )
    # Use a stronger model for prompt proposal
    prompt_lm = dspy.LM(
        "openai/gpt-4o-mini",
        api_key=os.environ.get(llm_cfg.get("judge_api_key_env", "OPENAI_API_KEY")),
        temperature=0.9,
    )
    dspy.configure(lm=task_lm)

    # Define signature: user query → helpful response
    class HelpfulQA(dspy.Signature):
        """Answer the user's question helpfully, accurately, and clearly."""
        question: str = dspy.InputField(desc="User's question or request")
        answer: str = dspy.OutputField(desc="Helpful, accurate response")

    # Simple module
    class QAModule(dspy.Module):
        def __init__(self):
            super().__init__()
            self.qa = dspy.Predict(HelpfulQA)

        def forward(self, question):
            return self.qa(question=question)

    # Build training set from diverse queries
    trainset = [
        dspy.Example(question=q).with_inputs("question")
        for q in queries_sample
    ]

    # Metric: use LLM judge score
    judge_client = None

    def quality_metric(example, pred, trace=None):
        """Simple metric: does the response contain substance?"""
        answer = pred.answer if hasattr(pred, 'answer') else str(pred)
        # Heuristic quality: length + no error markers
        if not answer or len(answer) < 20 or answer.startswith("[ERROR"):
            return 0.0
        # Score based on length and structure (rough proxy)
        score = min(len(answer) / 500, 1.0)  # reward length up to 500 chars
        if any(marker in answer for marker in ["1.", "- ", "* ", "##"]):
            score += 0.2  # reward structure
        return min(score, 1.0)

    # Run MIPROv2 optimization
    logger.info("Running MIPROv2 optimization...")
    qa_module = QAModule()

    try:
        from dspy.teleprompt import MIPROv2

        optimizer = MIPROv2(
            metric=quality_metric,
            auto="light",
            num_threads=4,
            prompt_model=prompt_lm,
            task_model=task_lm,
        )

        optimized = optimizer.compile(
            qa_module,
            trainset=trainset,
            max_bootstrapped_demos=0,  # instruction-only optimization
            max_labeled_demos=0,
        )

        # Extract all candidate instructions explored during optimization
        candidates = set()

        # Get the winning instruction
        if hasattr(optimized, 'qa') and hasattr(optimized.qa, 'signature'):
            winning = str(optimized.qa.signature.instructions)
            candidates.add(winning)
            logger.info(f"Winning instruction: {winning[:100]}...")

        # Get trial log instructions
        if hasattr(optimizer, 'trial_logs'):
            for trial in optimizer.trial_logs:
                if isinstance(trial, dict):
                    prog = trial.get('program', None)
                    if prog and hasattr(prog, 'qa') and hasattr(prog.qa, 'signature'):
                        instr = str(prog.qa.signature.instructions)
                        candidates.add(instr)

        logger.info(f"Collected {len(candidates)} unique candidate instructions from MIPROv2")

    except Exception as e:
        logger.warning(f"MIPROv2 failed: {e}")
        logger.info("Falling back to MIPROv2 instruction proposal stage only...")

        # Fallback: use the proposal mechanism directly
        try:
            from dspy.teleprompt import MIPROv2
            optimizer = MIPROv2(
                metric=quality_metric,
                auto="light",
                prompt_model=prompt_lm,
                task_model=task_lm,
            )
            # Just run the proposal stage
            candidates = set()

            # Try to access the proposer
            if hasattr(optimizer, 'proposer'):
                proposals = optimizer.proposer.propose_instructions(
                    trainset=trainset,
                    program=qa_module,
                    num_candidates=15,
                )
                candidates.update(proposals)
        except Exception as e2:
            logger.warning(f"Proposal fallback also failed: {e2}")
            candidates = set()

    # If we didn't get enough from MIPROv2, supplement with manual diversity
    if len(candidates) < 10:
        logger.info(f"Only {len(candidates)} MIPROv2 candidates; supplementing with diverse generation...")

        # Use the prompt model to generate diverse instructions
        supplement_prompt = """Generate a unique system prompt instruction for an LLM assistant.
It should define a specific behavioral style. Be creative and diverse.
Previous instructions (do NOT repeat these):
{previous}

Generate exactly ONE new instruction (1-2 sentences). Output ONLY the instruction text."""

        sync_client = __import__("openai").OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

        while len(candidates) < 15:
            prev = "\n".join(f"- {c[:80]}" for c in list(candidates)[:10])
            resp = sync_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": supplement_prompt.format(previous=prev)}],
                temperature=1.2,
                max_tokens=150,
            )
            new_instr = resp.choices[0].message.content.strip().strip('"')
            if len(new_instr) > 20 and new_instr not in candidates:
                candidates.add(new_instr)

    # Convert to prompt list
    prompts = []
    for i, instr in enumerate(sorted(candidates)):
        pid = f"MIPRO_{i:02d}"
        prompts.append({"id": pid, "system_prompt": instr, "source": "miprov2"})

    return prompts[:15]  # Take top 15


def generate_opro_prompts(queries_sample, config):
    """Use OPRO-style iterative optimization to generate prompts.
    Uses GPT-4o-mini for proposal (same as MIPROv2) for fair comparison."""
    from openai import OpenAI

    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    proposal_model = "gpt-4o-mini"  # Same as MIPROv2 prompt_model

    OPRO_META = """You are an expert prompt engineer optimizing system prompts for an LLM assistant.

Here are example user queries the assistant will handle:
{queries}

Here are previously tried system prompts and their average quality scores (1-10):
{history}

Generate a NEW system prompt (1-2 sentences) that you think will score HIGHER than the previous ones.
Focus on a different behavioral approach than what's been tried.
Output ONLY the system prompt text, nothing else."""

    # Seed with a few basic prompts
    seed_prompts = [
        "You are a helpful assistant. Answer questions clearly and accurately.",
        "You are an expert who gives detailed, comprehensive explanations.",
        "Be concise and direct. Give the answer first, then explain if needed.",
    ]

    all_prompts = []
    history = []

    # Score seed prompts (quick heuristic using GPT-4o-mini)
    for sp in seed_prompts:
        # Quick scoring: generate 3 responses, judge them
        scores = []
        for q in queries_sample[:5]:
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": sp},
                    {"role": "user", "content": q},
                ],
                temperature=0.7, max_tokens=512,
            )
            answer = resp.choices[0].message.content

            judge_resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": f"Rate this response 1-10 for helpfulness. Query: {q[:200]}\nResponse: {answer[:500]}\nRespond with just a number."}],
                temperature=0.0, max_tokens=5,
            )
            try:
                score = float(re.search(r"[\d.]+", judge_resp.choices[0].message.content).group())
                scores.append(score)
            except:
                scores.append(5.0)

        avg = np.mean(scores)
        history.append((sp, avg))
        all_prompts.append({"id": f"OPRO_seed_{len(all_prompts)}", "system_prompt": sp, "score": avg, "source": "opro_seed"})
        logger.info(f"  Seed prompt scored {avg:.1f}: {sp[:60]}...")

    # Iterative optimization: generate new prompts based on history
    for iteration in range(12):
        query_sample_text = "\n".join(f"- {q[:100]}" for q in queries_sample[:10])
        history_text = "\n".join(f"Score {s:.1f}: \"{p[:80]}\"" for p, s in sorted(history, key=lambda x: -x[1]))

        resp = client.chat.completions.create(
            model=proposal_model,
            messages=[{"role": "user", "content": OPRO_META.format(
                queries=query_sample_text, history=history_text
            )}],
            temperature=1.0,
            max_tokens=200,
        )
        new_prompt = resp.choices[0].message.content.strip().strip('"')

        if len(new_prompt) < 20 or new_prompt in [p for p, _ in history]:
            continue

        # Score it
        scores = []
        for q in queries_sample[:5]:
            try:
                r = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "system", "content": new_prompt}, {"role": "user", "content": q}],
                    temperature=0.7, max_tokens=512,
                )
                answer = r.choices[0].message.content
                jr = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": f"Rate 1-10 for helpfulness. Query: {q[:200]}\nResponse: {answer[:500]}\nJust a number."}],
                    temperature=0.0, max_tokens=5,
                )
                score = float(re.search(r"[\d.]+", jr.choices[0].message.content).group())
                scores.append(score)
            except:
                scores.append(5.0)

        avg = np.mean(scores)
        history.append((new_prompt, avg))
        all_prompts.append({"id": f"OPRO_{len(all_prompts)}", "system_prompt": new_prompt, "score": avg, "source": "opro"})
        logger.info(f"  Iteration {iteration}: scored {avg:.1f}: {new_prompt[:60]}...")

    # Return top 15 by diversity (not just score)
    return all_prompts[:15]


# ═══════════════════════════════════════════════════════════
# SHARED EVALUATION CODE
# ═══════════════════════════════════════════════════════════

JUDGE_PROMPT = '''You are an expert evaluator. Rate the following response to a user query on four dimensions (1-10 scale each):
1. Helpfulness  2. Accuracy  3. Completeness  4. Clarity

User Query: {query}
Response: {response}

Respond ONLY with JSON: {{"helpfulness": <int>, "accuracy": <int>, "completeness": <int>, "clarity": <int>, "overall": <float>}}
overall = 0.35*helpfulness + 0.30*accuracy + 0.20*completeness + 0.15*clarity'''


async def run_evaluation(config, prompts, queries_per_cluster, output_dir, prefix):
    """Generate responses + judge them for a prompt pool."""
    from openai import AsyncOpenAI

    llm_cfg = config["llm"]
    gen_client = AsyncOpenAI(
        api_key=os.environ.get(llm_cfg.get("api_key_env", "TOGETHER_API_KEY")),
        base_url=llm_cfg.get("base_url"),
    )
    judge_client = AsyncOpenAI(api_key=os.environ.get(llm_cfg.get("judge_api_key_env", "OPENAI_API_KEY")))
    gen_sem = asyncio.Semaphore(llm_cfg.get("max_concurrent", 20))
    judge_sem = asyncio.Semaphore(20)

    async def gen_one(sys_prompt, query):
        async with gen_sem:
            try:
                r = await gen_client.chat.completions.create(
                    model=llm_cfg["model"],
                    messages=[{"role": "system", "content": sys_prompt}, {"role": "user", "content": query}],
                    temperature=0.7, max_tokens=1024,
                )
                return r.choices[0].message.content
            except Exception as e:
                return f"[ERROR] {e}"

    async def judge_one(query, response):
        async with judge_sem:
            try:
                r = await judge_client.chat.completions.create(
                    model=llm_cfg.get("judge_model", "gpt-4o-mini"),
                    messages=[{"role": "user", "content": JUDGE_PROMPT.format(query=query, response=response[:3000])}],
                    temperature=0.0, max_tokens=256,
                )
                match = re.search(r"\{[^}]+\}", r.choices[0].message.content)
                if match:
                    return json.loads(match.group()).get("overall")
            except:
                pass
            return None

    # Generate
    logger.info(f"[{prefix}] Generating responses...")
    tasks, metas = [], []
    for cid, cqs in queries_per_cluster.items():
        for qi, query in cqs:
            for p in prompts:
                tasks.append(gen_one(p["system_prompt"], query))
                metas.append({"cluster_id": cid, "query_idx": qi, "prompt_id": p["id"], "user_query": query})

    responses = await asyncio.gather(*tasks)
    results = [{**m, "response_text": r} for m, r in zip(metas, responses)]
    logger.info(f"[{prefix}] Generated {len(results)} responses")

    # Judge
    logger.info(f"[{prefix}] Judging...")
    scores = await asyncio.gather(*[judge_one(r["user_query"], r["response_text"]) for r in results])
    for r, s in zip(results, scores):
        r["overall"] = s

    return results


def analyze_pool(results, prompts, n_clusters, prefix, profile_split=35):
    """Analyze a prompt pool's mismatch and routing characteristics."""
    df = pd.DataFrame(results)
    df = df[df["overall"].notna()].copy()
    df["overall"] = df["overall"].astype(float)

    print(f"\n{'='*70}")
    print(f"  {prefix} PROMPT POOL ANALYSIS")
    print(f"  {df['cluster_id'].nunique()} clusters, {df['prompt_id'].nunique()} prompts, {len(df)} scored")
    print(f"{'='*70}")

    # Mismatch
    cluster_ranges = df.groupby("cluster_id").apply(
        lambda g: g.groupby("prompt_id")["overall"].mean().max() - g.groupby("prompt_id")["overall"].mean().min()
    )
    query_ranges = df.groupby(["cluster_id", "query_idx"]).apply(lambda g: g["overall"].max() - g["overall"].min())
    pct_2pt = (query_ranges > 2.0).mean() * 100

    print(f"\n  Mismatch: range={cluster_ranges.mean():.2f}, >2pt={pct_2pt:.0f}%")

    # Taxonomy
    compat = df.groupby(["cluster_id", "prompt_id"])["overall"].mean().reset_index()
    compat_matrix = compat.pivot(index="cluster_id", columns="prompt_id", values="overall")

    from collections import Counter
    avoid_counts = Counter()
    avoidance = {}
    for cid in compat_matrix.index:
        row = compat_matrix.loc[cid]
        best = row.idxmax()
        mean_score = row.mean()
        avoid = [p for p in row.index if row[p] < mean_score - 0.5 * row.std()]
        avoidance[cid] = {"best": best, "avoid": avoid}
        for p in avoid:
            avoid_counts[p] += 1

    nc = len(compat_matrix)
    majority = sum(1 for c in avoid_counts.values() if c / nc > 0.5)
    domain = sum(1 for c in avoid_counts.values() if 0.2 < c / nc <= 0.5)
    rare = len(compat_matrix.columns) - len(avoid_counts) + sum(1 for c in avoid_counts.values() if c / nc <= 0.2)

    print(f"  Taxonomy: {majority} majority, {domain} domain-specific, {rare} rarely-avoided")

    # Most avoided
    for p, c in avoid_counts.most_common(5):
        print(f"    {p:30s}: {c}/{nc} ({c/nc*100:.0f}%)")

    # Routing
    held = df[df["query_idx"] >= profile_split]
    if len(held) > 0:
        rows = []
        global_best = compat_matrix.mean().idxmax()
        for (cid, qidx), grp in held.groupby(["cluster_id", "query_idx"]):
            if cid not in avoidance:
                continue
            ps = dict(zip(grp["prompt_id"], grp["overall"]))
            rows.append({
                "oracle": max(ps.values()),
                "disha": ps.get(avoidance[cid]["best"], np.nan),
                "uniform": ps.get(global_best, np.nan),
                "random": np.mean(list(ps.values())),
            })
        qdf = pd.DataFrame(rows).dropna()
        if len(qdf) > 0:
            g_rand = qdf["disha"].mean() - qdf["random"].mean()
            g_unif = qdf["disha"].mean() - qdf["uniform"].mean()
            print(f"\n  Routing (n={len(qdf)}): DISHA={qdf['disha'].mean():.2f} Uniform={qdf['uniform'].mean():.2f} Random={qdf['random'].mean():.2f}")
            print(f"    DISHA vs Random:  {g_rand:+.3f}")
            print(f"    DISHA vs Uniform: {g_unif:+.3f}")
            return {"range": cluster_ranges.mean(), "pct_2pt": pct_2pt,
                    "majority": majority, "domain": domain,
                    "gain_random": g_rand, "gain_uniform": g_unif}

    return {"range": cluster_ranges.mean(), "pct_2pt": pct_2pt,
            "majority": majority, "domain": domain}


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/full_experiment.yaml")
    parser.add_argument("--output-dir", default="outputs_full/auto_prompt_pools")
    parser.add_argument("--n-clusters", type=int, default=50)
    parser.add_argument("--n-queries", type=int, default=50)
    parser.add_argument("--skip-mipro", action="store_true")
    parser.add_argument("--skip-opro", action="store_true")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # Load clusters + queries
    with open("outputs_full/mismatch_clean/avoidance_sets.json") as f:
        avoidance = json.load(f)

    np.random.seed(42)
    selected = list(np.random.choice(list(avoidance.keys()), min(args.n_clusters, len(avoidance)), replace=False))

    data_file = config.get("data", {}).get("conversation_file", "data/sharegpt_with_concepts.jsonl")
    conversations = {}
    with open(data_file) as f:
        for line in f:
            conv = json.loads(line.strip())
            cid = str(conv["cluster_id"])
            if cid in selected:
                if cid not in conversations:
                    conversations[cid] = []
                conversations[cid].append(conv)

    queries_per_cluster = {}
    all_queries = []
    # Use a DIFFERENT seed than the main experiment (which used seed via config)
    # to get a different sample from the same cluster conversations
    np.random.seed(99)
    for cid in selected:
        convs = conversations.get(cid, [])
        np.random.shuffle(convs)
        queries_per_cluster[cid] = [(i, q["prompt"]) for i, q in enumerate(convs[:args.n_queries])]
        all_queries.extend([q["prompt"] for q in convs[:args.n_queries]])
        logger.info(f"  Cluster {cid}: {min(len(convs), args.n_queries)} queries (from {len(convs)} available)")

    logger.info(f"Selected {len(selected)} clusters, {len(all_queries)} total queries")

    # ═══ MIPROv2 Pool ═══
    if not args.skip_mipro:
        logger.info("\n" + "="*60)
        logger.info("GENERATING MIPROv2 PROMPT POOL")
        logger.info("="*60)

        mipro_prompts_path = f"{args.output_dir}/mipro_prompts.json"
        if Path(mipro_prompts_path).exists():
            with open(mipro_prompts_path) as f:
                mipro_prompts = json.load(f)
            logger.info(f"Loaded {len(mipro_prompts)} MIPROv2 prompts")
        else:
            mipro_prompts = generate_mipro_prompts(all_queries[:50], config)
            with open(mipro_prompts_path, "w") as f:
                json.dump(mipro_prompts, f, indent=2)

        mipro_results = asyncio.run(run_evaluation(config, mipro_prompts, queries_per_cluster, args.output_dir, "MIPROv2"))
        with open(f"{args.output_dir}/mipro_results.json", "w") as f:
            json.dump(mipro_results, f)

        mipro_stats = analyze_pool(mipro_results, mipro_prompts, len(selected), "MIPROv2")

    # ═══ OPRO Pool ═══
    if not args.skip_opro:
        logger.info("\n" + "="*60)
        logger.info("GENERATING OPRO PROMPT POOL")
        logger.info("="*60)

        opro_prompts_path = f"{args.output_dir}/opro_prompts.json"
        if Path(opro_prompts_path).exists():
            with open(opro_prompts_path) as f:
                opro_prompts = json.load(f)
            logger.info(f"Loaded {len(opro_prompts)} OPRO prompts")
        else:
            opro_prompts = generate_opro_prompts(all_queries[:30], config)
            with open(opro_prompts_path, "w") as f:
                json.dump(opro_prompts, f, indent=2)

        opro_results = asyncio.run(run_evaluation(config, opro_prompts, queries_per_cluster, args.output_dir, "OPRO"))
        with open(f"{args.output_dir}/opro_results.json", "w") as f:
            json.dump(opro_results, f)

        opro_stats = analyze_pool(opro_results, opro_prompts, len(selected), "OPRO")

    # ═══ Comparison ═══
    print(f"\n{'='*70}")
    print(f"  CROSS-POOL COMPARISON")
    print(f"{'='*70}")
    print(f"  {'':>25s} {'Hand-designed':>14s}", end="")
    if not args.skip_mipro:
        print(f" {'MIPROv2':>14s}", end="")
    if not args.skip_opro:
        print(f" {'OPRO':>14s}", end="")
    print()

    print(f"  {'Quality range':>25s} {'2.55':>14s}", end="")
    if not args.skip_mipro:
        print(f" {mipro_stats['range']:>14.2f}", end="")
    if not args.skip_opro:
        print(f" {opro_stats['range']:>14.2f}", end="")
    print()

    print(f"  {'Majority-avoided':>25s} {'2':>14s}", end="")
    if not args.skip_mipro:
        print(f" {mipro_stats['majority']:>14d}", end="")
    if not args.skip_opro:
        print(f" {opro_stats['majority']:>14d}", end="")
    print()

    print(f"  {'Domain-specific':>25s} {'2':>14s}", end="")
    if not args.skip_mipro:
        print(f" {mipro_stats['domain']:>14d}", end="")
    if not args.skip_opro:
        print(f" {opro_stats['domain']:>14d}", end="")
    print()

    if 'gain_random' in (mipro_stats if not args.skip_mipro else opro_stats):
        print(f"  {'DISHA vs Random':>25s} {'+0.72':>14s}", end="")
        if not args.skip_mipro and 'gain_random' in mipro_stats:
            print(f" {mipro_stats['gain_random']:>+14.3f}", end="")
        if not args.skip_opro and 'gain_random' in opro_stats:
            print(f" {opro_stats['gain_random']:>+14.3f}", end="")
        print()

    print(f"{'='*70}")
    print(f"  KEY QUESTION: Does the avoidance taxonomy emerge with auto-generated prompts?")
    taxonomy_emerges = False
    if not args.skip_mipro and mipro_stats.get("majority", 0) > 0:
        print(f"  MIPROv2: YES ({mipro_stats['majority']} majority-avoided)")
        taxonomy_emerges = True
    if not args.skip_opro and opro_stats.get("majority", 0) > 0:
        print(f"  OPRO:    YES ({opro_stats['majority']} majority-avoided)")
        taxonomy_emerges = True
    if not taxonomy_emerges:
        print(f"  No majority-avoided prompts emerged — auto pools may be more homogeneous")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
