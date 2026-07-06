"""Evaluation harness: score a checkpoint on a data split.

Metrics per split:
- compile_rate           candidate is a valid stdlib `re` pattern
- functional_accuracy    candidate passes ALL test strings (shown + held-out)
- mean_pass_fraction     graded credit across the suite
- timeout_rate           candidates that hit the catastrophic-backtracking guard
- exact_match            candidate string-equal to gold (loose lower bound)
- dfa_equivalence        semantic equality to gold via greenery, on the subset
                         of rows where both patterns are DFA-convertible
- mean_reward            the exact GRPO training reward

The same prompts are used for every checkpoint (base / SFT / GRPO), so rows
of results/summary.md are directly comparable.

Usage (GPU required):
    python -m regexforge.evaluate --checkpoint unsloth/Qwen2.5-Coder-1.5B-Instruct --name base --split test
    python -m regexforge.evaluate --checkpoint outputs/sft/final  --name sft  --split test
    python -m regexforge.evaluate --checkpoint outputs/grpo/final --name grpo --split test
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import Example, read_jsonl
from .prompts import build_messages, parse_completion
from .verifier import compiles_in_re, reward, score_candidate


DFA_TIMEOUT_S = 2.0


def dfa_equivalent(candidate: str, gold: str) -> bool | None:
    """Semantic equality via greenery; None when either side is unsupported
    (greenery covers a pure-DFA subset: no lookarounds, no ``\\b``) or when
    the check exceeds its time budget.

    The timeout matters: greenery's DFA construction blows up on counted
    repetitions (``([a-zA-Z0-9]{5,30}){2,8}`` takes ~20s; larger bounds take
    hours), and an untuned base model emits such patterns routinely — one
    unguarded row would stall the whole eval. Uses SIGALRM, so the guard is
    skipped (metric -> None) off the main thread or on non-POSIX platforms.
    """
    import signal

    try:
        from greenery import parse
    except ImportError:
        return None

    def _raise_timeout(signum, frame):
        raise TimeoutError

    try:
        old = signal.signal(signal.SIGALRM, _raise_timeout)
    except (ValueError, AttributeError):  # not main thread / no SIGALRM
        return None
    signal.setitimer(signal.ITIMER_REAL, DFA_TIMEOUT_S)
    try:
        return parse(candidate).equivalent(parse(gold))
    except Exception:  # parse failure, timeout, recursion blowup
        return None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def generate_candidates(checkpoint: str, examples: list[Example], max_new_tokens: int, batch_size: int) -> list[str]:
    # unsloth first so its transformers patches apply (import order matters).
    from unsloth import FastLanguageModel  # noqa: I001

    import torch

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=checkpoint,
        max_seq_length=768,
        dtype=None,
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)

    candidates: list[str] = []
    for start in range(0, len(examples), batch_size):
        batch = examples[start : start + batch_size]
        texts = []
        for ex in batch:
            suite = ex.suite()
            messages = build_messages(ex.description, suite.pos_shown, suite.neg_shown)
            texts.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
        inputs = tokenizer(texts, return_tensors="pt", padding=True, padding_side="left").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        for row in tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True):
            candidates.append(parse_completion(row))
        done = min(start + batch_size, len(examples))
        print(f"  generated {done}/{len(examples)}", flush=True)
    return candidates


def score_all(examples: list[Example], candidates: list[str]) -> tuple[dict, list[dict]]:
    n = len(examples)
    agg = dict(
        n=n, compiled=0, functional=0, pass_fraction=0.0, timeouts=0,
        exact=0, dfa_checked=0, dfa_equal=0, reward=0.0,
    )
    rows = []
    for ex, cand in zip(examples, candidates):
        suite = ex.suite()
        score = score_candidate(cand, suite)
        r = reward(cand, ex.gold, suite)
        eq = dfa_equivalent(cand, ex.gold) if score.compiled else None
        agg["compiled"] += score.compiled
        agg["functional"] += score.perfect
        agg["pass_fraction"] += score.pass_fraction
        agg["timeouts"] += score.n_timeouts > 0
        agg["exact"] += cand == ex.gold
        if eq is not None:
            agg["dfa_checked"] += 1
            agg["dfa_equal"] += eq
        agg["reward"] += r
        rows.append(
            dict(id=ex.id, description=ex.description, gold=ex.gold, candidate=cand,
                 compiled=score.compiled, pass_fraction=round(score.pass_fraction, 4),
                 perfect=score.perfect, timeouts=score.n_timeouts, dfa_equal=eq,
                 reward=round(r, 4))
        )
    metrics = dict(
        n=n,
        compile_rate=agg["compiled"] / n,
        functional_accuracy=agg["functional"] / n,
        mean_pass_fraction=agg["pass_fraction"] / n,
        timeout_rate=agg["timeouts"] / n,
        exact_match=agg["exact"] / n,
        dfa_checked=agg["dfa_checked"],
        dfa_equivalence=(agg["dfa_equal"] / agg["dfa_checked"]) if agg["dfa_checked"] else None,
        mean_reward=agg["reward"] / n,
    )
    return metrics, rows


def rebuild_summary(results_dir: Path) -> None:
    """Regenerate summary.md from the per-run JSONs.

    Rebuilding (rather than appending) keeps the table idempotent: rerunning
    an eval overwrites its JSON, and the table always shows exactly one row
    per (model, split) with no stale leftovers.
    """
    rows = []
    for path in sorted(results_dir.glob("*.json")):
        name, _, split = path.stem.rpartition("_")
        if split not in {"val", "test", "ood"} or not name:
            continue
        metrics = json.loads(path.read_text())["metrics"]
        rows.append((split, name, metrics))
    rows.sort()

    lines = [
        "| model | split | n | compile | functional acc | mean pass frac | "
        "timeout | exact | DFA equiv | mean reward |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for split, name, m in rows:
        dfa = f"{m['dfa_equivalence']:.3f} (n={m['dfa_checked']})" if m["dfa_equivalence"] is not None else "-"
        lines.append(
            f"| {name} | {split} | {m['n']} | {m['compile_rate']:.3f} "
            f"| {m['functional_accuracy']:.3f} | {m['mean_pass_fraction']:.3f} "
            f"| {m['timeout_rate']:.3f} | {m['exact_match']:.3f} "
            f"| {dfa} | {m['mean_reward']:.3f} |"
        )
    (results_dir / "summary.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="model name or adapter dir")
    parser.add_argument("--name", required=True, help="row label, e.g. base/sft/grpo")
    parser.add_argument("--split", default="test", choices=["val", "test", "ood"])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0, help="evaluate only the first N examples")
    args = parser.parse_args()

    examples = read_jsonl(args.data_dir / "processed" / f"{args.split}.jsonl")
    if args.limit:
        examples = examples[: args.limit]
    print(f"evaluating {args.name} on {args.split} ({len(examples)} examples)")

    candidates = generate_candidates(args.checkpoint, examples, args.max_new_tokens, args.batch_size)
    metrics, rows = score_all(examples, candidates)

    args.results_dir.mkdir(parents=True, exist_ok=True)
    out = args.results_dir / f"{args.name}_{args.split}.json"
    out.write_text(json.dumps(dict(metrics=metrics, rows=rows), indent=2))
    rebuild_summary(args.results_dir)
    print(json.dumps(metrics, indent=2))
    print(f"detail -> {out}")


if __name__ == "__main__":
    main()
