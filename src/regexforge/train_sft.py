"""SFT warm-start: QLoRA fine-tune of Qwen2.5-Coder-1.5B-Instruct.

Teaches the base model the task format (description + examples -> one regex
line) so GRPO does not start from zero reward. Runs in ~2-3GB VRAM.

Usage (GPU required):
    python -m regexforge.train_sft --data-dir data --output-dir outputs/sft
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .data import read_jsonl
from .prompts import build_messages


def build_conversations(data_dir: Path, split: str) -> list[dict]:
    rows = []
    for ex in read_jsonl(data_dir / "processed" / f"{split}.jsonl"):
        suite = ex.suite()
        messages = build_messages(ex.description, suite.pos_shown, suite.neg_shown)
        messages.append({"role": "assistant", "content": ex.gold})
        rows.append({"conversations": messages})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/sft"))
    parser.add_argument("--model", default="unsloth/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--max-seq-length", type=int, default=768)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()

    # Heavy imports deferred so --help works on CPU-only machines.
    # unsloth MUST be imported before trl/transformers/datasets: it patches
    # TRL by reassigning trl.SFTTrainer, so importing trl first binds the
    # vanilla class (whose __init__ lacks tokenizer/dataset_text_field/
    # max_seq_length/packing) and the constructor below would TypeError.
    from unsloth import FastLanguageModel  # noqa: I001  (import order is load-bearing)
    from unsloth.chat_templates import get_chat_template, train_on_responses_only

    from datasets import Dataset
    from transformers import DataCollatorForSeq2Seq
    from trl import SFTConfig, SFTTrainer

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_seq_length,
        dtype=None,  # auto: bf16 on Ada (RTX 40-series)
        load_in_4bit=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=args.lora_r,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
    )
    tokenizer = get_chat_template(tokenizer, chat_template="qwen-2.5")

    def to_text(examples):
        texts = [
            tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=False)
            for c in examples["conversations"]
        ]
        return {"text": texts}

    train_ds = Dataset.from_list(build_conversations(args.data_dir, "train"))
    train_ds = train_ds.map(to_text, batched=True)
    print(f"SFT training on {len(train_ds)} examples")

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        dataset_text_field="text",
        max_seq_length=args.max_seq_length,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer),
        packing=False,
        args=SFTConfig(
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            num_train_epochs=args.epochs,
            warmup_steps=20,
            learning_rate=args.learning_rate,
            logging_steps=10,
            optim="paged_adamw_8bit",
            weight_decay=0.001,
            lr_scheduler_type="linear",
            seed=args.seed,
            output_dir=str(args.output_dir),
            save_strategy="epoch",
            report_to="none",
        ),
    )
    # Only learn from assistant tokens (the regex), not the prompt.
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )
    stats = trainer.train()
    print(stats)

    final_dir = args.output_dir / "final"
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"LoRA adapter saved to {final_dir}")


if __name__ == "__main__":
    main()
