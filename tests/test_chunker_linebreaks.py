from backend.intelligence.chunker import take


def test_line_break_after_a_sentence_is_kept():
    piece, rest = take("Here is the plan for your Mac.\n- [ ] Connect a drive. And more", first=False)
    assert piece == "Here is the plan for your Mac.\n"
    assert rest.startswith("- [ ] Connect")


def test_plain_spaces_are_unchanged():
    piece, rest = take("Here is the plan for your Mac. Then more words", first=False)
    assert piece == "Here is the plan for your Mac."
    assert rest == "Then more words"


def test_a_blank_line_between_paragraphs_is_kept():
    piece, _ = take("Here is the plan for your Mac.\n\n```sh\nls\n```", first=False)
    assert piece == "Here is the plan for your Mac.\n\n"[:-0 or None].strip() + "\n\n"
