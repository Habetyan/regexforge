from regexforge.data import assign_split, build_examples


class TestBuildExamples:
    def test_dsl_operators_dropped(self):
        pairs = [
            ("lines with a vowel and a capital", r"\b([A-Z])&([AEIOUaeiou])\b"),
            ("lines without the letter e", r"~(.*e.*)"),
            ("lowercase words then a number", r"[a-z]+ \d+"),
        ]
        examples, stats = build_examples(pairs, source="turk")
        assert stats["drop_dsl_operator"] == 2
        assert stats["kept"] == 1
        assert examples[0].gold == r"[a-z]+ \d+"

    def test_duplicate_descriptions_dropped(self):
        pairs = [
            ("lowercase words then a number", r"[a-z]+ \d+"),
            ("Lowercase  words then a number", r"[a-z]+ [0-9]+"),  # same after normalization
        ]
        _, stats = build_examples(pairs, source="turk")
        assert stats["drop_duplicate_description"] == 1

    def test_self_verification_drops_universal(self):
        pairs = [("anything at all", r".*")]
        examples, stats = build_examples(pairs, source="turk")
        assert stats["drop_self_verification"] == 1
        assert not examples

    def test_kb13_goes_to_ood(self):
        pairs = [("lowercase words then a number", r"[a-z]+ \d+")]
        examples, _ = build_examples(pairs, source="kb13")
        assert examples[0].split == "ood"

    def test_suites_survive_serialization(self):
        pairs = [("lowercase words then a number", r"[a-z]+ \d+")]
        examples, _ = build_examples(pairs, source="turk")
        suite = examples[0].suite()
        assert suite.positives and suite.negatives

    def test_overlap_with_train_dropped(self):
        pairs = [
            ("lowercase words then a number", r"[a-z]+ \d+"),   # gold overlap
            ("words made of vowels", r"[aeiou]+"),               # desc overlap
            ("three digits", r"\d{3}"),                          # clean
        ]
        examples, stats = build_examples(
            pairs, source="kb13",
            exclude_golds={r"[a-z]+ \d+"},
            exclude_descs={"words made of vowels"},
        )
        assert stats["drop_overlap_with_train"] == 2
        assert [ex.gold for ex in examples] == [r"\d{3}"]


class TestAssignSplit:
    def test_deterministic(self):
        assert assign_split(r"[a-z]+ \d+") == assign_split(r"[a-z]+ \d+")

    def test_paraphrases_share_split(self):
        # split is keyed on the GOLD, so paraphrased descriptions of the same
        # regex can never straddle train/test
        pairs = [
            ("lowercase then digits", r"[a-z]+\d+"),
            ("small letters followed by numbers", r"[a-z]+\d+"),
        ]
        examples, _ = build_examples(pairs, source="turk")
        assert len({ex.split for ex in examples}) == 1

    def test_roughly_balanced(self):
        splits = [assign_split(f"[a-z]{{{i}}}x{i}") for i in range(2000)]
        train = splits.count("train") / len(splits)
        assert 0.85 < train < 0.95


class TestNormDesc:
    def test_punctuation_insensitive(self):
        from regexforge.data import _norm_desc

        assert _norm_desc("lines with a lower-case letter.") == _norm_desc(
            "Lines with a lower case letter"
        )
