"""GRPO: RL post-training with the execution-based verifier as reward.

Warm-starts from the SFT LoRA adapter and optimizes the composite reward
from regexforge.verifier: compile gate + held-out test pass fraction +
brevity bonus, with a hard penalty for catastrophic backtracking.

VRAM: ~5GB at 1.5B with 4-bit weights, short completions (96 tokens), and
8 rollouts per prompt. Default path uses vLLM rollouts (fast_inference) as
in Unsloth's official GRPO notebooks; pass --no-vllm to fall back to
Unsloth's own inference if vLLM is unavailable or VRAM is too tight.

Usage (GPU required, run after train_sft):
    python -m regexforge.train_grpo --data-dir data --output-dir outputs/grpo
"""

from __future__ import annotations

# UNSLOTH_VLLM_STANDBY must be set before *any* unsloth import.
import os

os.environ.setdefault("UNSLOTH_VLLM_STANDBY", "1")

import argparse
import json
from pathlib import Path

from .data import read_jsonl
from .prompts import build_messages, parse_completion
from .verifier import (
    REWARD_BREVITY,
    REWARD_COMPILE,
    REWARD_PASS,
    REWARD_TIMEOUT_PENALTY,
    TestSuite,
    compiles_in_re,
    score_candidate,
)

# ---------------------------------------------------------------------------
# Reward functions (TRL GRPOTrainer signature).
#
# With a conversational "prompt" column, `completions[i]` is a list of
# message dicts: the generated text is completions[i][0]["content"]. Extra
# dataset columns ("gold", "tests_json") arrive as same-order lists via
# named kwargs. Two functions instead of one composite so the compile rate
# and the functional reward show up as separate training curves; TRL sums
# them, reproducing regexforge.verifier.reward exactly.
# ---------------------------------------------------------------------------


def _candidates(completions) -> list[str]:
    return [parse_completion(c[0]["content"]) for c in completions]


def reward_compiles(completions, **kwargs) -> list[float]:
    return [REWARD_COMPILE if compiles_in_re(c) else 0.0 for c in _candidates(completions)]


def reward_functional(completions, gold, tests_json, **kwargs) -> list[float]:
    out = []
    for cand, g, tj in zip(_candidates(completions), gold, tests_json):
        suite = TestSuite.from_dict(json.loads(tj))
        score = score_candidate(cand, suite)
        if not score.compiled:
            out.append(0.0)
            continue
        if score.n_timeouts > 0:
            # ReDoS: pattern hit the match timeout. Compile bonus comes from
            # reward_compiles, so cancel it and land at the documented
            # penalty overall.
            out.append(REWARD_TIMEOUT_PENALTY - REWARD_COMPILE)
            continue
        r = REWARD_PASS * score.balanced_rate
        if score.perfect:
            r += REWARD_BREVITY * min(1.0, len(g) / max(len(cand), 1))
        out.append(r)
    return out


def build_rl_dataset(data_dir: Path, tokenizer, max_prompt_length: int):
    from datasets import Dataset

    rows, dropped = [], 0
    for ex in read_jsonl(data_dir / "processed" / "train.jsonl"):
        suite = ex.suite()
        prompt = build_messages(ex.description, suite.pos_shown, suite.neg_shown)
        n_tokens = len(tokenizer.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True))
        if n_tokens > max_prompt_length:
            dropped += 1
            continue
        rows.append(
            {
                "prompt": prompt,
                "gold": ex.gold,
                "tests_json": json.dumps(ex.tests),
            }
        )
    if dropped:
        print(f"dropped {dropped} prompts over {max_prompt_length} tokens")
    return Dataset.from_list(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/grpo"))
    parser.add_argument("--sft-adapter", type=Path, default=None,
                        help="SFT LoRA dir to warm-start from (default: outputs/sft/final if it "
                             "exists, else falls back to --base-model)")
    parser.add_argument("--base-model", default="unsloth/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--no-vllm", action="store_true",
                        help="use Unsloth inference for rollouts instead of vLLM")
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument("--max-prompt-length", type=int, default=384)
    parser.add_argument("--max-completion-length", type=int, default=96)
    parser.add_argument("--num-generations", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--save-steps", type=int, default=100)
    # generation_batch_size = per_device(1) * grad_accum must be divisible by
    # num_generations; 16 gives 2 unique prompts per generation batch.
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()

    # unsloth MUST be imported before trl: it patches TRL by reassigning
    # trl.GRPOTrainer/GRPOConfig; importing trl first binds the vanilla
    # classes, which would try to reach an external vLLM server and skip
    # every Unsloth memory optimization this 8GB config depends on.
    from unsloth import FastLanguageModel  # noqa: I001  (import order is load-bearing)

    from trl import GRPOConfig, GRPOTrainer

    # TRL requires the generation batch (per_device * grad_accum) to be an
    # exact multiple of num_generations; fail fast on bad CLI overrides.
    if (1 * args.grad_accum) % args.num_generations != 0:
        parser.error(
            f"--grad-accum ({args.grad_accum}) must be a multiple of "
            f"--num-generations ({args.num_generations})"
        )

    sft_adapter = args.sft_adapter or Path("outputs/sft/final")
    warm_start = (sft_adapter / "adapter_config.json").exists()
    if args.sft_adapter is not None and not warm_start:
        parser.error(
            f"--sft-adapter {args.sft_adapter} has no adapter_config.json; "
            "run train_sft first, or omit --sft-adapter to train from --base-model"
        )
    model_name = str(sft_adapter) if warm_start else args.base_model
    print(f"loading {'SFT adapter (warm start)' if warm_start else 'base model'}: {model_name}")

    load_kwargs = dict(
        model_name=model_name,
        max_seq_length=args.max_seq_length,
        load_in_4bit=True,
    )
    if not args.no_vllm:
        load_kwargs.update(
            fast_inference=True,
            max_lora_rank=args.lora_r,
            gpu_memory_utilization=args.gpu_memory_utilization,
        )
    model, tokenizer = FastLanguageModel.from_pretrained(**load_kwargs)

    if not warm_start:
        # Warm-started adapters are already PeftModels; never re-wrap.
        model = FastLanguageModel.get_peft_model(
            model,
            r=args.lora_r,
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
            lora_alpha=args.lora_r,
            use_gradient_checkpointing="unsloth",
            random_state=args.seed,
        )

    dataset = build_rl_dataset(args.data_dir, tokenizer, args.max_prompt_length)
    print(f"GRPO on {len(dataset)} prompts, {args.num_generations} rollouts each")

    config = GRPOConfig(
        use_vllm=not args.no_vllm,
        learning_rate=args.learning_rate,
        adam_beta1=0.9,
        adam_beta2=0.99,
        weight_decay=0.001,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        optim="adamw_8bit",
        logging_steps=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        num_generations=args.num_generations,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        max_steps=args.max_steps,
        save_steps=args.save_steps,
        max_grad_norm=0.1,
        seed=args.seed,
        report_to="none",
        output_dir=str(args.output_dir),
    )
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[reward_compiles, reward_functional],
        args=config,
        train_dataset=dataset,
    )
    trainer.train()

    final_dir = args.output_dir / "final"
    if hasattr(model, "save_lora"):
        model.save_lora(str(final_dir))
    else:
        model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"GRPO adapter saved to {final_dir}")


if __name__ == "__main__":
    main()
