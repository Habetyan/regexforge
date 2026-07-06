from regexforge.prompts import build_messages, build_user_message, parse_completion


class TestParseCompletion:
    def test_plain(self):
        assert parse_completion(r"[a-z]+\d*") == r"[a-z]+\d*"

    def test_code_fence(self):
        assert parse_completion("```regex\n[a-z]+\n```") == "[a-z]+"

    def test_label_prefix(self):
        assert parse_completion("Regex: [a-z]+") == "[a-z]+"

    def test_backtick_wrapped(self):
        assert parse_completion("`[a-z]+`") == "[a-z]+"

    def test_first_line_only(self):
        assert parse_completion("[a-z]+\nThis matches lowercase words.") == "[a-z]+"

    def test_empty(self):
        assert parse_completion("") == ""
        assert parse_completion("\n\n") == ""

    def test_leading_blank_lines(self):
        assert parse_completion("\n\n[0-9]{3}") == "[0-9]{3}"

    # regression tests from review: layouts small models actually produce
    def test_preamble_then_fence(self):
        assert parse_completion("Here is your regex:\n```\n[a-z]+\n```") == "[a-z]+"

    def test_preamble_then_bare_regex(self):
        assert parse_completion("Sure! Here is the regex:\n[a-z]+") == "[a-z]+"

    def test_label_on_own_line(self):
        assert parse_completion("Regex:\n[a-z]+") == "[a-z]+"

    def test_fence_with_space_before_tag(self):
        assert parse_completion("``` regex\n[a-z]+\n```") == "[a-z]+"

    def test_regex_ending_in_colon_is_kept(self):
        # no space -> not a prose preamble, even with chatter after
        assert parse_completion("\\d+:\nThis matches digits then a colon.") == "\\d+:"


class TestPromptBuild:
    def test_examples_are_quoted(self):
        msg = build_user_message("desc", ['a "b"', "tab\there"], ["no"])
        assert '"a \\"b\\""' in msg
        assert "tab\\there" in msg

    def test_message_roles(self):
        messages = build_messages("d", ["x"], ["y"])
        assert [m["role"] for m in messages] == ["system", "user"]
