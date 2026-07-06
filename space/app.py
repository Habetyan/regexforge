"""Gradio demo: base model vs GRPO-tuned model, with live match verification.

Runs in three modes, auto-detected:
- Full (GPU or HF Spaces ZeroGPU): both models generate; strings are verified live.
- Verifier-only (no models found): paste any two regexes and test them —
  useful for demoing the reward function itself.

Environment variables:
    BASE_MODEL    default "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    TUNED_ADAPTER default "outputs/grpo/final" (path or HF hub id of the LoRA)
"""

from __future__ import annotations

import html
import os
import sys
from pathlib import Path

import gradio as gr

# Find the `regexforge` package: the local repo keeps it under ../src, a
# Hugging Face Space vendors it right next to app.py.
_here = Path(__file__).resolve().parent
for _cand in (_here.parent / "src", _here):
    if (_cand / "regexforge").is_dir():
        sys.path.insert(0, str(_cand))
        break

from regexforge.prompts import build_messages, parse_completion  # noqa: E402
from regexforge.verifier import (  # noqa: E402
    MATCH,
    NOMATCH,
    TIMEOUT,
    compiles_in_re,
    fullmatch_safe,
)

BASE_MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-Coder-1.5B-Instruct")
TUNED_ADAPTER = os.environ.get("TUNED_ADAPTER", "outputs/grpo/final")
# On a GPU-less hosted Space, custom input can't run the model, so serve the
# cached presets instantly and steer away from a slow/heavy live load. Auto-on
# when PyTorch isn't even installed (the lightweight CPU Space); overridable.
import importlib.util  # noqa: E402

PRESETS_ONLY = os.environ.get("PRESETS_ONLY") == "1" or importlib.util.find_spec("torch") is None

try:  # HF Spaces ZeroGPU decorator; harmless no-op elsewhere
    import spaces

    gpu = spaces.GPU
except ImportError:  # local run

    def gpu(fn):
        return fn


_models = None
_deps_missing = False  # torch/transformers absent: permanent for this process


def load_models():
    """Load base + tuned models; (None, None, None) means verifier-only mode.

    Transient failures (network hiccup, momentary OOM) are NOT cached — the
    next request retries. Only missing dependencies are treated as permanent.
    """
    global _models, _deps_missing
    if _models is not None:
        return _models
    if _deps_missing:
        return (None, None, None)

    have_adapter = Path(TUNED_ADAPTER).exists() or (isinstance(TUNED_ADAPTER, str) and "/" in TUNED_ADAPTER)

    # Preferred loader: Unsloth's FastLanguageModel — the exact path training
    # and evaluation use. It loads a 4-bit base + LoRA adapter in one call and
    # handles the bitsandbytes/torch kernel setup that stock transformers +
    # BitsAndBytesConfig does not (stock bnb needs torch >= 2.11). ONE model;
    # "base" behaviour comes from toggling the adapter off. Fits 8GB at ~2GB.
    try:
        from unsloth import FastLanguageModel

        checkpoint = TUNED_ADAPTER if have_adapter else BASE_MODEL
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=checkpoint, max_seq_length=768, load_in_4bit=True
        )
        FastLanguageModel.for_inference(model)
        _models = (tokenizer, model, have_adapter and hasattr(model, "disable_adapter"))
        return _models
    except ImportError:
        pass  # no unsloth (e.g. CPU box) — fall through to plain transformers
    except Exception as e:
        print(f"unsloth load failed, trying plain transformers: {e}")

    # Fallback: plain transformers + PEFT (works where bitsandbytes builds, or
    # CPU). bf16 so it doesn't need the bnb kernels.
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        _deps_missing = True
        return (None, None, None)
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
        base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype="auto").to(device)
        model, has_adapter = base, False
        if have_adapter:
            try:
                model = PeftModel.from_pretrained(base, TUNED_ADAPTER)
                has_adapter = True
            except Exception as e:
                print(f"adapter load failed, base-only mode: {e}")
        model.eval()
        _models = (tokenizer, model, has_adapter)
    except Exception as e:  # transient — leave _models unset so we retry
        print(f"model load failed (will retry on next request): {e}")
        return (None, None, None)
    return _models


# On HF Spaces, ZeroGPU requires models to be loaded in the main process at
# startup — lazy loading inside a request handler is unsupported there.
if os.environ.get("SPACE_ID"):
    load_models()


def parse_lines(text: str) -> list[str]:
    return [line for line in (text or "").splitlines() if line != ""]


def badge(outcome: str) -> str:
    color, label = {
        MATCH: ("#16a34a", "matched"),
        NOMATCH: ("#6b7280", "didn't match"),
        TIMEOUT: ("#d97706", "TIMED OUT"),
    }.get(outcome, ("#dc2626", "error"))
    return (
        f'<span style="background:{color};color:white;border-radius:4px;'
        f'padding:1px 7px;font-size:12px;white-space:nowrap">{label}</span>'
    )


def render_results(title: str, pattern: str, positives: list[str], negatives: list[str], extras: list[str]) -> str:
    head = f"<div style='font-weight:600;font-size:15px;margin-bottom:6px'>{title}</div>"
    if not pattern:
        return head + "<em>no regex produced</em>"
    esc = html.escape(pattern)
    regex_line = (
        "<div style='margin-bottom:8px'>The model wrote: "
        f"<code style='font-size:15px;background:#1113;padding:2px 6px;border-radius:4px'>{esc}</code></div>"
    )
    if not compiles_in_re(pattern):
        return (
            head + regex_line
            + "<div style='background:#dc2626;color:white;padding:8px 12px;border-radius:6px'>"
            "✗ That isn't a valid regular expression — it won't even compile.</div>"
        )

    rows, n_correct, n_total = [], 0, 0
    for s, want in [(s, MATCH) for s in positives] + [(s, NOMATCH) for s in negatives]:
        got = fullmatch_safe(pattern, s)
        ok = got == want
        n_total += 1
        n_correct += ok
        want_txt = "should match" if want == MATCH else "should NOT match"
        mark = "✅" if ok else "❌"
        bg = "#f0fdf4" if ok else "#fef2f2"
        rows.append(
            f"<tr style='background:{bg}'>"
            f"<td style='text-align:center'>{mark}</td>"
            f"<td><code>{html.escape(repr(s))}</code></td>"
            f"<td style='color:#555;font-size:12px'>{want_txt}</td>"
            f"<td>regex {badge(got)}</td></tr>"
        )
    for s in extras:  # user's own probe strings — no expected answer
        got = fullmatch_safe(pattern, s)
        rows.append(
            f"<tr><td style='text-align:center'>🔎</td>"
            f"<td><code>{html.escape(repr(s))}</code></td>"
            f"<td style='color:#555;font-size:12px'>your test</td>"
            f"<td>regex {badge(got)}</td></tr>"
        )

    if n_total:
        all_ok = n_correct == n_total
        color = "#16a34a" if all_ok else ("#d97706" if n_correct else "#dc2626")
        verdict = (
            f"<div style='background:{color};color:white;padding:8px 12px;border-radius:6px;"
            f"font-weight:600;margin-bottom:8px'>"
            f"{'✓ Correct on all' if all_ok else '≈ Correct on'} {n_correct} of {n_total} examples</div>"
        )
    else:
        verdict = ""
    table = (
        "<table style='width:100%;border-collapse:collapse'>"
        "<tr style='font-size:12px;color:#888;text-align:left'>"
        "<th></th><th>example line</th><th>you said</th><th>what the regex did</th></tr>"
        + "".join(rows) + "</table>"
    )
    return head + regex_line + verdict + table


@gpu
def generate(model_kind: str, description: str, positives: list[str], negatives: list[str]) -> str:
    import contextlib

    import torch

    tokenizer, model, has_adapter = load_models()
    if tokenizer is None:
        return ""
    messages = build_messages(description, positives[:3], negatives[:3])
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    # "base" = the same model with the LoRA adapter switched off.
    ctx = model.disable_adapter() if (model_kind == "base" and has_adapter) else contextlib.nullcontext()
    with torch.no_grad(), ctx:
        out = model.generate(
            **inputs,
            max_new_tokens=96,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    completion = tokenizer.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    return parse_completion(completion)


BASE_TITLE = "Before training (raw 1.5B model)"
TUNED_TITLE = "After training (same model, fine-tuned)"

# Curated presets a newcomer can click to see the win immediately. Columns
# match the gr.Examples `inputs` below: description, must-match, must-not-match,
# try-to-break. The first row is the default the page opens on — a clear win.
EXAMPLES = [
    ["lines that contain a vowel", "cat\nsky? no\nhi", "xyz\n123\nbrr", "queue"],
    ["lines that contain a 3-digit number", "abc 123 xyz\nid 007 ok", "12\nabcd\n1234x", "id 55"],
    ["lines that end with a digit", "abc9\ntest 42", "abc\n9abc\nhi!", "room 5"],
    ["lines that contain two or more digits in a row", "ab12\n007 x", "a1b2\nx1y\nabc", "id99"],
    ["lines that contain an uppercase letter", "aBc\nHI there", "abc\n123\n...", "xYz"],
]

# Pre-generated model outputs for the presets, so they render INSTANTLY with no
# GPU — the whole demo works on a free CPU Space. Custom input falls through to
# live generation (slow on CPU, fast on GPU). Keyed by description.
import json  # noqa: E402

_PRECOMP_PATH = Path(__file__).with_name("precomputed.json")
PRECOMPUTED = json.loads(_PRECOMP_PATH.read_text()) if _PRECOMP_PATH.exists() else {}


def _cached_regexes(description, pos_text, neg_text):
    """Return (base, tuned) if this exact preset was pre-generated, else None."""
    if description not in PRECOMPUTED:
        return None
    for desc, pos, neg, _ in EXAMPLES:  # only trust the cache for an unedited preset
        if desc == description and pos == pos_text.strip() and neg == neg_text.strip():
            c = PRECOMPUTED[description]
            return c["base"], c["tuned"]
    return None


def run(description, pos_text, neg_text, extra_text, manual_base, manual_tuned):
    positives, negatives, extras = parse_lines(pos_text), parse_lines(neg_text), parse_lines(extra_text)
    note = ""
    cached = _cached_regexes(description, pos_text, neg_text)
    if cached is not None:
        base_rx, tuned_rx = cached  # instant — no model needed
    elif manual_base or manual_tuned:
        base_rx, tuned_rx = manual_base, manual_tuned  # verifier-only: user pasted regexes
    elif PRESETS_ONLY:
        # Hosted free CPU Space: don't attempt a slow live load. Steer to presets.
        note = ("<p><em>This hosted demo runs the <b>example buttons instantly</b> from saved "
                "model outputs. Custom wording needs the model, which needs a GPU. Clone the "
                "repo and run locally with a GPU, or paste two regexes below to test them here.</em></p>")
        base_rx, tuned_rx = "", ""
    else:
        tokenizer, _, has_adapter = load_models()
        if tokenizer is not None:
            base_rx = generate("base", description, positives, negatives)
            tuned_rx = generate("tuned", description, positives, negatives) if has_adapter else ""
        else:
            base_rx, tuned_rx = "", ""
            note = "<p><em>Model unavailable. Paste two regexes in the box below to compare them.</em></p>"
    return (
        note + render_results(BASE_TITLE, base_rx, positives, negatives, extras),
        render_results(TUNED_TITLE, tuned_rx, positives, negatives, extras),
    )


with gr.Blocks(title="RegexForge — a model learning to write regexes") as demo:
    gr.Markdown(
        "# RegexForge\n"
        "### A small language model, before and after learning to write regular expressions\n"
        "A **regular expression** (regex) is a text pattern for matching strings. This page runs a "
        "**1.5-billion-parameter language model** that writes one from a plain-English description "
        "and a few examples.\n\n"
        "You see the **same model twice**: before any training, and after fine-tuning it on a laptop "
        "GPU. Both regexes are run against your examples live and marked right or wrong. The "
        "difference between the two panels is what the training changed."
    )
    with gr.Accordion("How to use this (30 seconds)", open=False):
        gr.Markdown(
            "1. **Describe** the kind of text lines you want to match, in plain English.\n"
            "2. Give a few **example lines that should match**, and a few that **should not**.\n"
            "3. Click **Write the regex and check it**.\n"
            "4. Each panel shows the regex the model wrote, then runs it on your examples:\n"
            "   - ✅ the regex did the right thing on that line &nbsp; ❌ it got that line wrong\n"
            "   - *matched* = the regex accepted the whole line &nbsp; *didn't match* = it rejected it\n\n"
            "The panel on the right (after training) should get more lines right than the one on the "
            "left. Try the example buttons below, or write your own."
        )

    gr.Markdown("#### 1. Describe what you want to match")
    description = gr.Textbox(
        label="Plain-English description",
        value=EXAMPLES[0][0],
    )
    gr.Markdown("#### 2. Give examples (one per line)")
    with gr.Row():
        pos_text = gr.Textbox(label="✅ Lines that SHOULD match", value=EXAMPLES[0][1], lines=4)
        neg_text = gr.Textbox(label="❌ Lines that should NOT match", value=EXAMPLES[0][2], lines=4)
    extra_text = gr.Textbox(
        label="🔎 Optional: extra lines to test (no right answer — just see what each regex does)",
        value=EXAMPLES[0][3], lines=1,
    )

    gr.Markdown("**Click an example (these run instantly):**")
    gr.Examples(
        examples=EXAMPLES,
        inputs=[description, pos_text, neg_text, extra_text],
        label=None,
    )

    btn = gr.Button("Write the regex and check it", variant="primary", size="lg")
    gr.Markdown("#### 3. Compare — same model, before vs after training")
    with gr.Row():
        out_base = gr.HTML()
        out_tuned = gr.HTML()

    with gr.Accordion("No-GPU mode: paste two regexes to compare them directly", open=False):
        gr.Markdown("If the model isn't loaded, type any two regexes here and they'll be checked against your examples above.")
        manual_base = gr.Textbox(label="Regex A (shown on the left)")
        manual_tuned = gr.Textbox(label="Regex B (shown on the right)")

    gr.Markdown(
        "---\n"
        "*The model is [Qwen2.5-Coder-1.5B](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct), "
        "fine-tuned with SFT + GRPO (reinforcement learning) on one 8GB laptop GPU. "
        'Regexes are checked with Python `re.fullmatch` under a catastrophic-backtracking guard. '
        "On the held-out test set the trained model gets **71% of descriptions fully correct, up from 2%**.*"
    )
    btn.click(run, [description, pos_text, neg_text, extra_text, manual_base, manual_tuned], [out_base, out_tuned])

if __name__ == "__main__":
    # SHARE=1 asks Gradio for a public *.gradio.live tunnel URL (free, ~72h),
    # so you get a link you can open from any device or send to someone.
    # Without it, the demo is local-only at http://127.0.0.1:7860.
    demo.launch(share=os.environ.get("SHARE") == "1")
