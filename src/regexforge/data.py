"""Dataset pipeline: download, filter, self-verify, split, and serialize.

Sources (Locascio et al. 2016, "deep-regex"):
- NL-RX-Turk (~10k crowdsourced description/regex pairs) -> train/val/test
- KB13 (Kushman & Barzilay 2013, ~824 pairs)             -> out-of-domain test

Both corpora write regexes in an academic DSL that is a superset of Python
`re`: it includes `&` (language intersection) and `~` (complement). Those
operators PARSE in Python — as literal characters — with silently wrong
semantics, so rows containing them are dropped explicitly rather than left
to poison training. Remaining rows must survive self-verification: the gold
regex has to compile, exrex has to sample positives from it, and it has to
definitively reject sampled negatives. Every drop is counted and reported;
nothing is filtered silently.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import string
import urllib.request
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from .verifier import TestSuite, generate_test_suite

RAW_BASE = "https://raw.githubusercontent.com/nicholaslocascio/deep-regex/master/datasets"
SOURCES = {
    "turk": f"{RAW_BASE}/NL-RX-Turk",
    "kb13": f"{RAW_BASE}/KB13",
}

# NL-RX-Turk is split by a hash of the GOLD REGEX, not the description: the
# corpus contains many paraphrased descriptions of the same regex, and since
# evaluation is execution-based against gold-derived suites, a gold shared
# between train and test would hand the test row to a memorizing model for
# free. Hashing the gold keeps every paraphrase group in one split.
# Descriptions are additionally deduplicated after punctuation-insensitive
# normalization, and KB13 rows overlapping Turk train are dropped from OOD.
VAL_FRACTION = 0.05
TEST_FRACTION = 0.05


@dataclass
class Example:
    id: str
    source: str  # "turk" | "kb13"
    split: str  # "train" | "val" | "test" | "ood"
    description: str
    gold: str
    tests: dict  # TestSuite.to_dict()

    def suite(self) -> TestSuite:
        return TestSuite.from_dict(self.tests)


def download_raw(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, base in SOURCES.items():
        for part in ("src", "targ"):
            dest = raw_dir / f"{name}_{part}.txt"
            if dest.exists():
                continue
            url = f"{base}/{part}.txt"
            print(f"downloading {url}")
            with urllib.request.urlopen(url, timeout=60) as resp:
                body = resp.read()
            if not body:
                raise ValueError(f"empty download from {url}")
            # Publish atomically so a kill/OOM/full-disk mid-write can't
            # leave a truncated file that the exists() check reuses forever.
            tmp = dest.with_name(dest.name + ".part")
            tmp.write_bytes(body)
            os.replace(tmp, dest)


def load_pairs(raw_dir: Path, name: str) -> list[tuple[str, str]]:
    src = (raw_dir / f"{name}_src.txt").read_text().splitlines()
    targ = (raw_dir / f"{name}_targ.txt").read_text().splitlines()
    if len(src) != len(targ):
        raise ValueError(
            f"{name}: src/targ line-count mismatch ({len(src)} vs {len(targ)}); "
            f"raw download may be corrupt — delete {raw_dir} and rerun"
        )
    return list(zip((s.strip() for s in src), (t.strip() for t in targ)))


def _stable_hash(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


_PUNCT_TABLE = str.maketrans(string.punctuation, " " * len(string.punctuation))


def _norm_desc(desc: str) -> str:
    # Punctuation-insensitive: 'lower-case letter' == 'lower case letter.'
    return " ".join(desc.lower().translate(_PUNCT_TABLE).split())


def assign_split(gold: str) -> str:
    u = (_stable_hash("split:" + gold) % 10_000) / 10_000
    if u < TEST_FRACTION:
        return "test"
    if u < TEST_FRACTION + VAL_FRACTION:
        return "val"
    return "train"


def build_examples(
    pairs: list[tuple[str, str]],
    source: str,
    exclude_golds: set[str] = frozenset(),
    exclude_descs: set[str] = frozenset(),
) -> tuple[list[Example], Counter]:
    """Filter + self-verify one corpus. Returns surviving examples and drop stats.

    ``exclude_golds`` / ``exclude_descs`` drop rows overlapping another
    corpus's training split (used to keep KB13 'ood' actually out-of-domain).
    """
    stats: Counter = Counter(total=len(pairs))
    examples: list[Example] = []
    seen_desc: set[str] = set()
    for i, (desc, gold) in enumerate(pairs):
        if not desc or not gold:
            stats["drop_empty"] += 1
            continue
        key = _norm_desc(desc)
        if key in seen_desc:
            stats["drop_duplicate_description"] += 1
            continue
        if "&" in gold or "~" in gold:
            # DSL intersection/complement: parses in Python as a literal
            # char, silently changing semantics. Refuse, don't repair.
            stats["drop_dsl_operator"] += 1
            continue
        if gold in exclude_golds or key in exclude_descs:
            stats["drop_overlap_with_train"] += 1
            continue
        suite = generate_test_suite(gold, seed=_stable_hash(f"{source}:{i}:{gold}"))
        if suite is None:
            stats["drop_self_verification"] += 1
            continue
        seen_desc.add(key)
        split = assign_split(gold) if source == "turk" else "ood"
        examples.append(
            Example(
                id=f"{source}-{i:05d}",
                source=source,
                split=split,
                description=desc,
                gold=gold,
                tests=suite.to_dict(),
            )
        )
    stats["kept"] = len(examples)
    return examples, stats


def write_jsonl(examples: list[Example], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for ex in examples:
            f.write(json.dumps(asdict(ex)) + "\n")


def read_jsonl(path: Path) -> list[Example]:
    out = []
    with path.open() as f:
        for line in f:
            d = json.loads(line)
            out.append(Example(**d))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()

    random.seed(args.seed)
    raw_dir = args.data_dir / "raw"
    out_dir = args.data_dir / "processed"
    download_raw(raw_dir)

    all_stats = {}
    by_split: dict[str, list[Example]] = {}

    # Turk first: its train split defines the exclusion sets that keep the
    # KB13 "ood" split genuinely out-of-domain.
    turk_examples, turk_stats = build_examples(load_pairs(raw_dir, "turk"), "turk")
    all_stats["turk"] = dict(turk_stats)
    for ex in turk_examples:
        by_split.setdefault(ex.split, []).append(ex)
    train_golds = {ex.gold for ex in turk_examples if ex.split == "train"}
    train_descs = {_norm_desc(ex.description) for ex in turk_examples if ex.split == "train"}

    kb13_examples, kb13_stats = build_examples(
        load_pairs(raw_dir, "kb13"), "kb13",
        exclude_golds=train_golds, exclude_descs=train_descs,
    )
    all_stats["kb13"] = dict(kb13_stats)
    for ex in kb13_examples:
        by_split.setdefault(ex.split, []).append(ex)

    for split, examples in sorted(by_split.items()):
        write_jsonl(examples, out_dir / f"{split}.jsonl")
        print(f"{split}: {len(examples)} examples -> {out_dir / f'{split}.jsonl'}")

    stats_path = out_dir / "build_stats.json"
    stats_path.write_text(json.dumps(all_stats, indent=2))
    print(f"drop statistics -> {stats_path}")
    for source, stats in all_stats.items():
        kept, total = stats["kept"], stats["total"]
        print(f"  {source}: kept {kept}/{total} ({100 * kept / total:.1f}%) | " + ", ".join(
            f"{k.removeprefix('drop_')}={v}" for k, v in sorted(stats.items()) if k.startswith("drop_")
        ))


if __name__ == "__main__":
    main()
