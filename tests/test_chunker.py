from backend.intelligence.chunker import take


def feed(text, step=5):
    """Stream `text` in small deltas the way Claude does; return (pieces, delta_index_of_each_piece)."""
    buf, out, first = "", [], True
    for i in range(0, len(text), step):
        buf += text[i:i + step]
        while (g := take(buf, first)) is not None:
            piece, buf = g
            out.append((piece, i)); first = False
    if buf.strip():
        out.append((buf.strip(), len(text)))
    return out


def test_short_opener_is_spoken_immediately():
    out = feed("Certainly. A VPN wraps your traffic in an encrypted tunnel to a server. That hides it.")
    assert out[0][0] == "Certainly." and out[0][1] <= 15              # not held until it reaches 25 characters
    assert out[1][0].startswith("A VPN wraps")


def test_first_long_sentence_is_cut_at_a_clause_instead_of_waiting():
    text = "Doom shall explain, for the injection happens when a web page pastes your words straight into a database query. Fix it."
    out = feed(text)
    assert out[0][0] == "Doom shall explain," or len(out[0][0]) < 60   # first audible piece does not wait for the full stop
    assert out[0][1] < text.index("database")


def test_no_punctuation_at_all_is_still_cut_at_a_word():
    out = feed("word " * 60)
    assert 20 < len(out[0][0]) <= 100 and not out[0][0].endswith("wor")


def test_later_pieces_stay_whole_sentences():
    out = feed("Okay. First point here is long enough to stand alone. Second: also fine here, yes. Third thing.")
    assert out[0][0] == "Okay."
    assert all(p.endswith((".", "!", "?")) for p, _ in out)
    assert "Yes." not in [p for p, _ in out]                          # 'Yes.' alone would be merged into the next piece


def test_short_address_after_comma_is_not_split_off():
    text = "Attackers smuggle commands through careless input fields, Master Vishnu. Validate everything you accept."
    out = feed(text)
    assert out[0][0] == "Attackers smuggle commands through careless input fields, Master Vishnu."
    assert out[1][0] == "Validate everything you accept."


def test_clause_cut_still_happens_when_more_than_three_words_follow():
    out = feed("Attackers smuggle commands through careless input fields, which then run with full privileges. Done.")
    assert out[0][0] == "Attackers smuggle commands through careless input fields,"


def test_nothing_is_lost_or_reordered():
    text = "Right away. This is a longer second sentence, with a comma, and more words after it to be sure. Done!"
    assert " ".join(p for p, _ in feed(text)).replace("  ", " ") == text
