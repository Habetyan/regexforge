import re

from regexforge.verifier import (
    MATCH,
    MAX_PATTERN_LEN,
    NOMATCH,
    RARE_ALPHABET,
    REWARD_TIMEOUT_PENALTY,
    TIMEOUT,
    Score,
    compiles_in_re,
    fullmatch_safe,
    generate_test_suite,
    reward,
    score_candidate,
)
from regexforge.verifier import TestSuite as Suite  # alias: keep pytest from collecting it

# The `regex` module optimizes away many classic ReDoS shapes ((a+)+$, (x+x+)+y),
# but overlapping alternation still backtracks exponentially — use that to
# exercise the timeout guard.
EVIL_PATTERN = r"(a|a)+$"
EVIL_INPUT = "a" * 35 + "b"


class TestCompileGate:
    def test_valid(self):
        assert compiles_in_re(r"[a-z]+\d*")

    def test_invalid_syntax(self):
        assert not compiles_in_re(r"[a-z")

    def test_empty(self):
        assert not compiles_in_re("")

    def test_too_long(self):
        assert not compiles_in_re("a" * (MAX_PATTERN_LEN + 1))


class TestFullmatchSafe:
    def test_match_is_full(self):
        assert fullmatch_safe(r"\d+", "123") == MATCH
        # fullmatch semantics: partial match is NOT a match
        assert fullmatch_safe(r"\d+", "a123") == NOMATCH

    def test_nomatch(self):
        assert fullmatch_safe(r"[a-z]+", "ABC") == NOMATCH

    def test_catastrophic_backtracking_times_out(self):
        assert fullmatch_safe(EVIL_PATTERN, EVIL_INPUT) == TIMEOUT


class TestSuiteGeneration:
    def test_simple_class(self):
        suite = generate_test_suite(r"[a-z]{3,8}", seed=1)
        assert suite is not None
        for s in suite.positives:
            assert fullmatch_safe(r"[a-z]{3,8}", s) == MATCH
        for s in suite.negatives:
            assert fullmatch_safe(r"[a-z]{3,8}", s) == NOMATCH
        # held-out strings must dominate the shown ones
        assert len(suite.pos_held) >= 1
        assert len(suite.neg_held) >= 1

    def test_finite_language_keeps_a_heldout_positive(self):
        # exactly two strings in the language
        suite = generate_test_suite(r"dog|cat", seed=2)
        assert suite is not None
        assert len(suite.pos_shown) == 1
        assert len(suite.pos_held) == 1

    def test_singleton_language_dropped(self):
        # only one distinct positive exists -> below min_pos, row dropped
        assert generate_test_suite(r"dog", seed=3) is None

    def test_near_universal_language_dropped(self):
        # matches everything: no negatives can be found
        assert generate_test_suite(r".*", seed=4) is None

    def test_deterministic(self):
        a = generate_test_suite(r"[0-9]+[a-z]+", seed=42)
        b = generate_test_suite(r"[0-9]+[a-z]+", seed=42)
        assert a is not None and a.to_dict() == b.to_dict()


def _suite() -> Suite:
    suite = generate_test_suite(r"[a-z]+ \d+", seed=7)
    assert suite is not None
    return suite


class TestScoring:
    def test_equivalent_candidate_is_perfect(self):
        score = score_candidate(r"[a-z]+ [0-9]+", _suite())
        assert score.perfect

    def test_noncompiling_candidate(self):
        score = score_candidate(r"[a-z", _suite())
        assert not score.compiled and score.pass_fraction == 0.0

    def test_universal_candidate_fails_negatives(self):
        score = score_candidate(r"(?s).*", _suite())
        assert score.compiled and not score.perfect
        assert score.pass_fraction < 1.0


class TestRewardHacking:
    """Regression tests for exploits found in review — each scored ~1.0 before."""

    def test_prefix_literal_cheat_fails_heldout(self):
        # Positives must not be a predictable lexicographic prefix ('aaa',
        # 'aab', ...), or literalizing the shown examples beats the gold.
        gold = r"[a-z]{3,8}"
        suite = generate_test_suite(gold, seed=1)
        assert suite is not None
        cheat = "|".join(re.escape(s) for s in suite.pos_shown)
        assert reward(cheat, gold, suite) < reward(gold, gold, suite)
        cheat_score = score_candidate(cheat, suite)
        assert cheat_score.n_pos_passed < cheat_score.n_pos

    def test_reject_all_capped(self):
        # Suites are negative-heavy; class balancing must cap a
        # never-matching candidate at 0.2 + 0.7*0.5 even when positives are scarce.
        suite = generate_test_suite(r"dog|cat", seed=2)  # 2 pos, ~12 neg
        assert suite is not None
        assert reward(r"(?!)", "dog|cat", suite) <= 0.55 + 1e-9

    def test_rare_characters_reach_negatives(self):
        # Over-accepting on characters outside the base alphabet (the classic
        # \w underscore confusion) must be catchable by some suite.
        caught = False
        for seed in range(8):
            suite = generate_test_suite(r"[a-z]+", seed=seed)
            if suite and any(set(s) & set(RARE_ALPHABET) for s in suite.negatives):
                caught = True
                break
        assert caught

    def test_incompatible_inline_flags_gated_not_raised(self):
        # re.compile raises bare ValueError (not re.error) for "(?u)(?a)x";
        # the gate must swallow it or a GRPO rollout would crash training.
        assert not compiles_in_re(r"(?u)(?a)x")
        assert reward(r"(?u)(?a)x", r"[a-z]+", _suite()) == 0.0


class TestReward:
    def test_ordering(self):
        suite = _suite()
        gold = r"[a-z]+ \d+"
        perfect = reward(r"[a-z]+ [0-9]+", gold, suite)
        partial = reward(r"(?s).*", gold, suite)
        broken = reward(r"[a-z", gold, suite)
        assert perfect > partial > broken == 0.0
        assert perfect > 0.9

    def test_timeout_penalty(self):
        suite = Suite(pos_shown=[EVIL_INPUT], neg_shown=[], pos_held=[], neg_held=["x"])
        assert reward(EVIL_PATTERN, "irrelevant", suite) == REWARD_TIMEOUT_PENALTY

    def test_brevity_bonus_only_when_perfect(self):
        suite = _suite()
        gold = r"[a-z]+ \d+"
        short = reward(gold, gold, suite)
        long_equiv = reward(r"[a-z]+ [0-9]+" + r"|" + r"[a-z]+ [0-9]+", gold, suite)
        assert short >= long_equiv

    def test_score_helper_properties(self):
        s = Score(compiled=True, n_tests=4, n_passed=4, n_pos=2, n_pos_passed=2, n_neg=2, n_neg_passed=2)
        assert s.perfect and s.pass_fraction == 1.0 and s.balanced_rate == 1.0

    def test_balanced_rate_class_weighting(self):
        # 0 of 2 positives, 12 of 12 negatives: pooled would be ~0.86,
        # balanced must be 0.5.
        s = Score(compiled=True, n_tests=14, n_passed=12, n_pos=2, n_pos_passed=0, n_neg=12, n_neg_passed=12)
        assert s.balanced_rate == 0.5
