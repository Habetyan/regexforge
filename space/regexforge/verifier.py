"""Execution-based verification and reward for regex synthesis.

Design goals:
- Deterministic, milliseconds-fast, pure CPU: usable as a GRPO reward at
  rollout time and as the eval metric.
- Robust to adversarial/degenerate candidates: a compile gate (stdlib `re`
  semantics), a per-match timeout via the `regex` module to neutralize
  catastrophic backtracking (ReDoS), and a length cap on candidates.
- Anti-reward-hacking: the reward suite contains held-out test strings the
  model never sees in its prompt, so literal-alternation cheats that fit the
  shown examples fail on the held-out majority.

Matching semantics are `re.fullmatch` over the whole string, matching the
NL-RX / KB13 convention where a regex describes the entire line.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

import exrex
import regex as regex_mod

# Per-match timeout in seconds. Catastrophic backtracking on a 64-char string
# is caught well below this; honest patterns match in microseconds.
MATCH_TIMEOUT = 0.1
# Gold-regex checks during suite GENERATION get a much larger budget: a gold
# near the scoring timeout must not flip between TIMEOUT and NOMATCH across
# machines/load, or suites would not be reproducible from the same seed.
GEN_TIMEOUT = 1.0
# Test strings are capped so matching stays fast and prompts stay small.
MAX_TEST_LEN = 64
# Candidates longer than this are rejected outright (degenerate outputs).
MAX_PATTERN_LEN = 200

# Alphabet used for mutation/random probes. Mirrors the character
# distribution of the NL-RX datasets (letters, digits, light punctuation).
PROBE_ALPHABET = (
    "abcdefghijklmnopqrstuvwxyz"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "0123456789 .,-"
)
# Rarer characters mixed into a fraction of mutations and random probes.
# Without these, a candidate that over-accepts on characters outside
# PROBE_ALPHABET (the classic \w-vs-[a-zA-Z0-9] underscore confusion,
# punctuation, symbols) could never be caught by any negative probe.
RARE_ALPHABET = "_!?'\"@#$%&*+/:;<=>[]()|~^{}"
RARE_PROB = 0.25

MATCH = "match"
NOMATCH = "nomatch"
TIMEOUT = "timeout"
ERROR = "error"


def compiles_in_re(pattern: str) -> bool:
    """Gate: the candidate must be a valid *stdlib* `re` pattern.

    We gate on `re` (not the third-party `regex` module) so that shipped
    models emit patterns any Python user can paste into `re.compile`.
    """
    if not pattern or len(pattern) > MAX_PATTERN_LEN:
        return False
    try:
        re.compile(pattern)
    # ValueError is NOT a re.error: re.compile raises it bare for e.g.
    # incompatible global inline flags ("(?u)(?a)x"). A GRPO policy can emit
    # that, and an uncaught exception here would kill the training run.
    except (re.error, OverflowError, ValueError):
        return False
    return True


def fullmatch_safe(pattern: str, string: str, timeout: float = MATCH_TIMEOUT) -> str:
    """Timeout-guarded fullmatch. Returns MATCH / NOMATCH / TIMEOUT / ERROR.

    Matching runs under the `regex` module because stdlib `re` has no timeout
    mechanism. `regex` accepts a superset of `re` syntax, so anything that
    passed `compiles_in_re` compiles here too, with rare pathological
    exceptions mapped to ERROR.
    """
    try:
        matched = regex_mod.fullmatch(pattern, string, timeout=timeout)
    except TimeoutError:
        return TIMEOUT
    except (regex_mod.error, OverflowError, RecursionError, MemoryError, ValueError):
        return ERROR
    return MATCH if matched is not None else NOMATCH


# ---------------------------------------------------------------------------
# Test-suite generation from a gold regex
# ---------------------------------------------------------------------------


@dataclass
class TestSuite:
    """Positive/negative probe strings for one gold regex.

    ``*_shown`` go into the model prompt; ``*_held`` stay hidden and give the
    reward its anti-cheating teeth. Rewards and functional accuracy are
    computed over the full suite (shown + held), with held-out strings in the
    majority whenever the gold language is large enough.
    """

    pos_shown: list[str] = field(default_factory=list)
    neg_shown: list[str] = field(default_factory=list)
    pos_held: list[str] = field(default_factory=list)
    neg_held: list[str] = field(default_factory=list)

    @property
    def positives(self) -> list[str]:
        return self.pos_shown + self.pos_held

    @property
    def negatives(self) -> list[str]:
        return self.neg_shown + self.neg_held

    def to_dict(self) -> dict:
        return {
            "pos_shown": self.pos_shown,
            "neg_shown": self.neg_shown,
            "pos_held": self.pos_held,
            "neg_held": self.neg_held,
        }

    @staticmethod
    def from_dict(d: dict) -> "TestSuite":
        return TestSuite(
            pos_shown=list(d["pos_shown"]),
            neg_shown=list(d["neg_shown"]),
            pos_held=list(d["pos_held"]),
            neg_held=list(d["neg_held"]),
        )


# How many positives may come from deterministic (lexicographically-minimal)
# enumeration when the language is large. If enumeration were allowed to fill
# the whole quota, all positives would share a predictable prefix ('aaa',
# 'aab', ...) and a prefix-literal cheat like "aa[a-z]" would pass every
# held-out string — verified exploit, see tests/test_verifier.py.
MAX_ENUMERATED = 3


def _sample_positives(gold: str, rng: random.Random, want: int, max_len: int) -> list[str]:
    """Sample distinct strings the gold regex fully matches.

    exrex enumerates/samples from the pattern's language; every candidate is
    re-checked against the gold with `fullmatch_safe` because exrex has only
    partial support for zero-width assertions like ``\\b``. Rows whose gold
    exrex cannot handle simply yield too few positives and get dropped by the
    caller — a conservative failure mode.
    """
    found: list[str] = []
    seen: set[str] = set()

    def keep(s: str) -> bool:
        if s in seen or len(s) > max_len:
            return False
        if fullmatch_safe(gold, s, timeout=GEN_TIMEOUT) != MATCH:
            return False
        seen.add(s)
        found.append(s)
        return True

    # Deterministic enumeration, only to cover finite/tiny languages exactly.
    # Collect up to want+1 so exhaustion is detectable; the step cap is
    # essential for golds whose language contains only long strings
    # (e.g. \d{70}, all outputs > max_len) where enumeration would otherwise
    # spin through a combinatorial space collecting nothing.
    steps = 0
    exhausted = True
    try:
        for s in exrex.generate(gold, limit=3):
            keep(s)
            steps += 1
            if len(found) > want or steps >= 500:
                exhausted = False
                break
    except Exception:  # exrex parse failure on exotic syntax
        exhausted = False
    if exhausted and len(found) <= want:
        return found  # tiny finite language: enumeration IS the language

    # Large language: keep only a few enumerated strings and fill the rest by
    # randomized sampling, so positives are not a predictable minimal prefix.
    # exrex.getone uses the global `random` module; seed it for reproducibility.
    del found[MAX_ENUMERATED:]
    seen.intersection_update(found)
    state = random.getstate()
    random.seed(rng.random())
    try:
        for _ in range(want * 10):
            try:
                s = exrex.getone(gold, limit=8)
            except Exception:
                break
            keep(s)
            if len(found) >= want:
                break
    finally:
        random.setstate(state)
    return found


def _mutate(s: str, rng: random.Random) -> str:
    ops = ["del", "ins", "sub", "case", "dup"] if s else ["ins"]
    op = rng.choice(ops)
    i = rng.randrange(len(s)) if s else 0
    alphabet = RARE_ALPHABET if rng.random() < RARE_PROB else PROBE_ALPHABET
    c = rng.choice(alphabet)
    if op == "del":
        return s[:i] + s[i + 1 :]
    if op == "ins":
        return s[:i] + c + s[i:]
    if op == "sub":
        return s[:i] + c + s[i + 1 :]
    if op == "case":
        return s[:i] + s[i].swapcase() + s[i + 1 :]
    return s[:i] + s[i] * 2 + s[i:]  # dup


def _sample_negatives(
    gold: str, positives: list[str], rng: random.Random, want: int, max_len: int
) -> list[str]:
    """Strings the gold regex must reject.

    Negatives are mostly mutations of positives — near-misses are far more
    informative than random noise — topped up with random probes and a few
    fixed tricky strings. Only strings the gold *definitively* rejects
    (NOMATCH, not TIMEOUT/ERROR) are kept.
    """
    found: list[str] = []
    seen: set[str] = set()
    pool = list(positives) + ["", "the cat sat", "A1 b2", "dog", "123"]
    for _ in range(want * 12):
        if rng.random() < 0.8 and pool:
            s = _mutate(rng.choice(pool), rng)
        else:
            alphabet = RARE_ALPHABET if rng.random() < RARE_PROB else PROBE_ALPHABET
            s = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 16)))
        if s in seen or len(s) > max_len:
            continue
        if fullmatch_safe(gold, s, timeout=GEN_TIMEOUT) == NOMATCH:
            seen.add(s)
            found.append(s)
        if len(found) >= want:
            break
    return found


def generate_test_suite(
    gold: str,
    seed: int,
    n_pos: int = 12,
    n_neg: int = 12,
    n_shown: int = 3,
    min_pos: int = 2,
    min_neg: int = 6,
    max_len: int = MAX_TEST_LEN,
) -> TestSuite | None:
    """Build a shown/held test suite for one gold regex.

    Returns None when the row fails self-verification (gold that exrex cannot
    sample, near-universal languages with no reachable negatives, etc.).
    Finite tiny languages (e.g. a literal) keep at least one held-out
    positive whenever more than one distinct positive exists.
    """
    if not compiles_in_re(gold):
        return None
    rng = random.Random(seed)
    positives = _sample_positives(gold, rng, n_pos, max_len)
    if len(positives) < min_pos:
        return None
    negatives = _sample_negatives(gold, positives, rng, n_neg, max_len)
    if len(negatives) < min_neg:
        return None

    # Shuffle before the shown/held split so the shown examples reveal
    # nothing about generation order (negatives mutated from the earliest
    # positives would otherwise lead the list).
    rng.shuffle(positives)
    rng.shuffle(negatives)

    # Show up to n_shown positives but always hold at least one back.
    k_pos = min(n_shown, max(1, len(positives) - 1))
    k_neg = min(n_shown, max(1, len(negatives) - 3))
    return TestSuite(
        pos_shown=positives[:k_pos],
        neg_shown=negatives[:k_neg],
        pos_held=positives[k_pos:],
        neg_held=negatives[k_neg:],
    )


# ---------------------------------------------------------------------------
# Scoring and reward
# ---------------------------------------------------------------------------


@dataclass
class Score:
    compiled: bool
    n_tests: int = 0
    n_passed: int = 0
    n_timeouts: int = 0
    n_pos: int = 0
    n_pos_passed: int = 0
    n_neg: int = 0
    n_neg_passed: int = 0

    @property
    def pass_fraction(self) -> float:
        return self.n_passed / self.n_tests if self.n_tests else 0.0

    @property
    def balanced_rate(self) -> float:
        """Mean of the per-class pass rates. Suites are negative-heavy, so the
        pooled fraction would let a reject-everything candidate outscore an
        honest near-miss; class balancing caps both degenerate constants
        (match-all, match-nothing) at 0.5 regardless of suite composition."""
        pos_rate = self.n_pos_passed / self.n_pos if self.n_pos else 0.0
        neg_rate = self.n_neg_passed / self.n_neg if self.n_neg else 0.0
        return (pos_rate + neg_rate) / 2

    @property
    def perfect(self) -> bool:
        return self.compiled and self.n_tests > 0 and self.n_passed == self.n_tests


def score_candidate(candidate: str, suite: TestSuite, timeout: float = MATCH_TIMEOUT) -> Score:
    """Run a candidate against the full suite (shown + held)."""
    if not compiles_in_re(candidate):
        return Score(compiled=False)
    score = Score(compiled=True)
    for s in suite.positives:
        outcome = fullmatch_safe(candidate, s, timeout)
        score.n_tests += 1
        score.n_pos += 1
        if outcome == MATCH:
            score.n_passed += 1
            score.n_pos_passed += 1
        elif outcome == TIMEOUT:
            score.n_timeouts += 1
    for s in suite.negatives:
        outcome = fullmatch_safe(candidate, s, timeout)
        score.n_tests += 1
        score.n_neg += 1
        if outcome == NOMATCH:
            score.n_passed += 1
            score.n_neg_passed += 1
        elif outcome == TIMEOUT:
            score.n_timeouts += 1
    return score


# Reward shape: compile gate (0.2) + graded CLASS-BALANCED pass rate (0.7)
# + brevity bonus (0.1) reserved for fully-correct answers, so shorter garbage
# can never outscore a longer correct pattern. Any timeout means the model
# produced a catastrophically-backtracking pattern: hard penalty.
REWARD_COMPILE = 0.2
REWARD_PASS = 0.7
REWARD_BREVITY = 0.1
REWARD_TIMEOUT_PENALTY = -0.5


def reward(candidate: str, gold: str, suite: TestSuite) -> float:
    score = score_candidate(candidate, suite)
    if not score.compiled:
        return 0.0
    if score.n_timeouts > 0:
        return REWARD_TIMEOUT_PENALTY
    r = REWARD_COMPILE + REWARD_PASS * score.balanced_rate
    if score.perfect:
        r += REWARD_BREVITY * min(1.0, len(gold) / max(len(candidate), 1))
    return r
