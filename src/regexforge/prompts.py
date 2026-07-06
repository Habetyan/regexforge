"""Prompt construction and completion parsing.

One prompt format shared by SFT, GRPO, evaluation, and the demo, so every
stage of the pipeline sees byte-identical conditioning.
"""

from __future__ import annotations

import json
import re

SYSTEM_PROMPT = (
    "You are a regular-expression synthesizer. Given a description and "
    "example strings, reply with a single Python regular expression and "
    "nothing else: no explanation, no quotes, no code fences. The regex "
    "must FULLY match every positive example (Python re.fullmatch) and "
    "must not fully match any negative example."
)

USER_TEMPLATE = """Description: {description}

Strings the regex must fully match:
{positives}

Strings the regex must NOT match:
{negatives}"""


def _bullet(strings: list[str]) -> str:
    # json.dumps makes whitespace and escapes visible to the model.
    return "\n".join(f"- {json.dumps(s)}" for s in strings)


def build_user_message(description: str, pos_shown: list[str], neg_shown: list[str]) -> str:
    return USER_TEMPLATE.format(
        description=description.strip(),
        positives=_bullet(pos_shown),
        negatives=_bullet(neg_shown),
    )


def build_messages(description: str, pos_shown: list[str], neg_shown: list[str]) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_message(description, pos_shown, neg_shown)},
    ]


_FENCED_BLOCK = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
_FENCE = re.compile(r"^```[ \t]*[\w.+-]*[ \t]*\n?|```$", re.MULTILINE)
_LABEL = re.compile(r"^(?:regex|pattern|answer)\s*[:=]\s*", re.IGNORECASE)


def parse_completion(text: str) -> str:
    """Extract the regex from a model completion.

    Tolerates code fences (with or without a language tag, preceded by
    explanation text or not), a leading "regex:" label — same line or its
    own line — surrounding backticks or quotes, and trailing chatter.
    Returns "" when nothing usable remains.
    """
    if not text:
        return ""
    # A fenced block, wherever it appears, is the strongest signal: prefer
    # its contents over any prose before it ("Here is your regex:\n```...").
    m = _FENCED_BLOCK.search(text)
    if m and m.group(1).strip():
        text = m.group(1)
    else:
        text = _FENCE.sub("", text)
    lines = [line.strip() for line in text.strip().splitlines()]
    for i, line in enumerate(lines):
        if not line:
            continue
        line = _LABEL.sub("", line).strip()
        if not line:
            continue  # label on its own line ("Regex:\n[a-z]+") — keep going
        # Prose preamble ("Sure! Here is the regex:") — natural language ends
        # with ':' and contains spaces; a real regex ending in ':' without
        # spaces (e.g. "\d+:") is kept.
        if line.endswith(":") and " " in line and any(rest for rest in lines[i + 1 :]):
            continue
        if len(line) >= 2 and line[0] == line[-1] and line[0] in {"`", '"', "'"}:
            line = line[1:-1]
        return line.strip()
    return ""
