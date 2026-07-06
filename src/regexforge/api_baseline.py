"""Frontier-API baseline: score a Claude model on the same eval split.

Optional — needs Anthropic API credentials (ANTHROPIC_API_KEY or an
`ant auth login` profile) and the `anthropic` package (pip install anthropic).
Uses the exact same prompts, parser, and verifier as the local models, so the
summary-table rows are directly comparable. Runs on CPU; no GPU needed.

Usage:
    python -m regexforge.api_baseline --split test --limit 200
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .data import Example, read_jsonl
from .evaluate import rebuild_summary, score_all
from .prompts import SYSTEM_PROMPT, build_user_message, parse_completion

DEFAULT_MODEL = "claude-opus-4-8"


def query_one(client, model: str, ex: Example) -> str:
    import anthropic

    suite = ex.suite()
    try:
        response = client.messages.create(
            model=model,
            max_tokens=8192,
            thinking={"type": "adaptive"},
            system=SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": build_user_message(ex.description, suite.pos_shown, suite.neg_shown),
                }
            ],
        )
    except anthropic.RateLimitError:
        # SDK already retried with backoff; treat a final failure as a miss.
        return ""
    except anthropic.APIStatusError as e:
        if e.status_code and e.status_code >= 500:
            return ""  # transient server error after SDK retries
        raise  # 400/401/403/404: misconfiguration — fail fast, don't write a zero row
    except anthropic.APIConnectionError:
        return ""
    if response.stop_reason == "refusal":
        return ""
    text = next((b.text for b in response.content if b.type == "text"), "")
    return parse_completion(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--split", default="test", choices=["val", "test", "ood"])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--limit", type=int, default=0, help="evaluate only the first N examples")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    import anthropic

    client = anthropic.Anthropic()
    examples = read_jsonl(args.data_dir / "processed" / f"{args.split}.jsonl")
    if args.limit:
        examples = examples[: args.limit]
    print(f"querying {args.model} on {args.split} ({len(examples)} examples)")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        candidates = list(pool.map(lambda ex: query_one(client, args.model, ex), examples))

    if not any(candidates):
        raise SystemExit(
            "every request failed (connection/rate-limit) — refusing to record an all-zero baseline"
        )

    metrics, rows = score_all(examples, candidates)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    name = f"api-{args.model}"
    out = args.results_dir / f"{name}_{args.split}.json"
    import json

    out.write_text(json.dumps(dict(metrics=metrics, rows=rows), indent=2))
    rebuild_summary(args.results_dir)
    print(json.dumps(metrics, indent=2))
    print(f"detail -> {out}")


if __name__ == "__main__":
    main()
