"""Baseline: score any OpenRouter model on the same eval split, same metric.

OpenRouter (https://openrouter.ai) is an OpenAI-compatible gateway to many
open models — handy for comparing the fine-tuned 1.5B against general-purpose
models of various sizes ("does a task-specific 1.5B beat a bigger generalist?").

Uses the identical prompt, parser, and verifier as the local models, so the
row it appends to results/summary.md is directly comparable to base/sft/grpo.
Runs on CPU; no GPU needed. Reads the API key from the OPENROUTER variable in
.env (or the environment).

Usage:
    pip install openai
    python -m regexforge.openrouter_baseline --model meta-llama/llama-3.1-8b-instruct --split test --limit 50
"""

from __future__ import annotations

import argparse
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .data import Example, read_jsonl
from .evaluate import rebuild_summary, score_all
from .prompts import SYSTEM_PROMPT, build_user_message, parse_completion

OPENROUTER_BASE = "https://openrouter.ai/api/v1"


def load_key(env_path: Path = Path(".env")) -> str:
    """OPENROUTER key from the environment, else from a KEY=VALUE line in .env."""
    key = os.environ.get("OPENROUTER") or os.environ.get("OPENROUTER_API_KEY")
    if key:
        return key.strip().strip('"').strip("'")
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            m = re.match(r"\s*(OPENROUTER(?:_API_KEY)?)\s*=\s*(.+)", line)
            if m:
                return m.group(2).strip().strip('"').strip("'")
    raise SystemExit("No OpenRouter key found — set OPENROUTER in .env or the environment.")


def query_one(client, model: str, ex: Example) -> str:
    import openai

    suite = ex.suite()
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_message(ex.description, suite.pos_shown, suite.neg_shown)},
            ],
            max_tokens=256,
            temperature=0,
        )
    except openai.RateLimitError:
        return ""  # SDK retried; treat a final failure as a miss
    except openai.APIStatusError as e:
        if e.status_code and e.status_code >= 500:
            return ""  # transient server error
        raise  # 400/401/404 (bad model id, auth): fail fast, don't record a zero row
    except openai.APIConnectionError:
        return ""
    text = resp.choices[0].message.content or ""
    return parse_completion(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="OpenRouter model id, e.g. meta-llama/llama-3.1-8b-instruct")
    parser.add_argument("--split", default="test", choices=["val", "test", "ood"])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--limit", type=int, default=0, help="evaluate only the first N examples")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    from openai import OpenAI

    client = OpenAI(base_url=OPENROUTER_BASE, api_key=load_key())
    examples = read_jsonl(args.data_dir / "processed" / f"{args.split}.jsonl")
    if args.limit:
        examples = examples[: args.limit]
    print(f"querying {args.model} via OpenRouter on {args.split} ({len(examples)} examples)")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        candidates = list(pool.map(lambda ex: query_one(client, args.model, ex), examples))

    if not any(candidates):
        raise SystemExit("every request failed — check the model id / key; not recording an all-zero row")

    metrics, rows = score_all(examples, candidates)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    name = "or-" + args.model.replace("/", "-")
    out = args.results_dir / f"{name}_{args.split}.json"
    out.write_text(json.dumps(dict(metrics=metrics, rows=rows), indent=2))
    rebuild_summary(args.results_dir)
    print(json.dumps(metrics, indent=2))
    print(f"detail -> {out}")


if __name__ == "__main__":
    main()
