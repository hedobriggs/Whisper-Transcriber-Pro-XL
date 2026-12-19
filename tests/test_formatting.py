import formatting


def seg(i, start, end, text, speaker=None):
    return {"id": i, "start": start, "end": end, "text": text, "speaker": speaker}


def test_clean_text():
    c = formatting.clean_text
    assert c("  so   we tried it ,  and  it was ok .") == "so we tried it, and it was ok."
    assert c("... and then") == "and then"
    assert c("it was fine.But salty") == "it was fine. But salty"
    assert c("costs 3.50 now") == "costs 3.50 now"
    assert c("wait...") == "wait..."
    assert c("really??") == "really?"
    assert c("i mean i'd try it", "en") == "I mean I'd try it"
    assert c("i mean", "pl") == "i mean"  # only English has the pronoun rule


def test_segments_join_into_sentences_not_lines():
    segs = [seg(0, 0, 2.5, " so the first thing I noticed was"),
            seg(1, 2.6, 5, " the packaging, it felt"),
            seg(2, 5.1, 7, " cheap."),
            seg(3, 7.2, 9, " honestly I'd still buy it.")]
    paras = formatting.paragraphs(segs)
    assert len(paras) == 1
    assert paras[0]["text"] == ("So the first thing I noticed was the packaging, it felt cheap. "
                                "Honestly I'd still buy it.")


def test_pause_mid_sentence_does_not_split():
    segs = [seg(0, 0, 2, "I think the price is"), seg(1, 4, 6, "too high.")]
    assert len(formatting.paragraphs(segs)) == 1


def test_pause_after_sentence_splits():
    segs = [seg(0, 0, 2, "That's my view."), seg(1, 4, 6, "Next question.")]
    assert [p["start"] for p in formatting.paragraphs(segs)] == [0, 4]


def test_trailing_ellipsis_is_not_a_sentence_end():
    segs = [seg(0, 0, 2, "We were thinking..."), seg(1, 2.1, 4, "about the price.")]
    assert formatting.paragraphs(segs)[0]["text"] == "We were thinking... about the price."


def test_long_monologue_is_broken_at_sentence_ends():
    sentence = "This is a sentence with exactly ten words in it."
    segs = [seg(i, i * 3, i * 3 + 2.9, sentence) for i in range(20)]
    paras = formatting.paragraphs(segs)
    assert len(paras) > 1
    assert all(p["text"].endswith(".") for p in paras)
    assert all(len(p["text"].split()) <= formatting.SOFT_MAX_WORDS + 10 for p in paras)


def test_speaker_turns_label_once():
    names = {"A": "Moderator", "B": "R1"}
    segs = [seg(0, 0, 2, "Welcome.", "A"),
            seg(1, 2, 4, "Hi.", "B"),
            seg(2, 9, 11, "Also this.", "B"),
            seg(3, 11, 12, "Thanks.", "A")]
    text = formatting.render_text(formatting.paragraphs(segs, names))
    assert text == ("[00:00:00] Moderator: Welcome.\n\n"
                    "[00:00:02] R1: Hi.\n\n"
                    "[00:00:09] Also this.\n\n"
                    "[00:00:11] Moderator: Thanks.")


def test_empty_segments_skipped():
    assert formatting.paragraphs([seg(0, 0, 1, "   ")]) == []
    assert formatting.render_text([]) == ""


def test_leading_punctuation_joins_previous_segment():
    segs = [seg(0, 0, 2, "the smell was strong"), seg(1, 2.1, 4, " , quite smoky")]
    assert formatting.paragraphs(segs)[0]["text"] == "The smell was strong, quite smoky"
