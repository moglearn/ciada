import csv
import json
import re

import pytest

from ciada import Alignment, Sound, Word, formats


def said(text, start, end):
    return Word(text, start, end, 0.01, 0.02, True, [Sound("a", start, end)])


def result(words, duration=60.0):
    return Alignment(words, [], duration)


def test_subtitles_break_at_sentences_pauses_and_length():
    words = [said("Hello", 0.1, 0.4), said("there.", 0.4, 0.8), said("How", 0.9, 1.1), said("are", 1.1, 1.3), said("you", 3.0, 3.2)]
    assert [formats.join([w.text for w in c]) for c in formats.captions(words)] == ["Hello there.", "How are", "you"]
    many = [said("word", i * 0.3, i * 0.3 + 0.3) for i in range(100)]
    for c in formats.captions(many):
        assert c[-1].end - c[0].start <= formats.LONGEST + 1e-6
        assert all(len(line) <= formats.LINE for line in formats._wrap(formats.join([w.text for w in c])).split("\n"))
    assert sum(map(len, formats.captions(many))) == 100


def test_srt_clock_and_numbering():
    text = result([said("one.", 0.0, 0.5), said("two.", 3661.0415, 3662.0)], 4000).to_srt()
    assert text.startswith("1\n00:00:00,000 --> 00:00:00,500\none.\n\n2\n01:01:01,0")
    assert "--> 01:01:02,000" in text


def test_words_that_were_not_said_are_left_out_of_subtitles_and_labels():
    words = [said("yes", 0.0, 0.5), Word("no", None, None, said=False), said("maybe", 0.5, 1.0)]
    a = result(words)
    assert "no" not in re.findall(r"\w+", a.to_srt()) and "no" not in re.findall(r"\w+", a.to_vtt())
    assert formats.labels(a) == "0.0000\t0.5000\tyes\n0.5000\t1.0000\tmaybe\n"
    rows = list(csv.DictReader(formats.table(a).splitlines()))
    assert [r["said"] for r in rows] == ["true", "false", "true"] and rows[1]["start"] == ""


def test_scripts_without_spaces_are_joined_without_spaces():
    assert formats.join(["今", "天", "很", "好"]) == "今天很好"
    assert formats.join(["用", "Python", "写"]) == "用 Python 写"
    vtt = result([said("今", 0, 0.2), said("天", 0.2, 0.4)]).to_vtt()
    assert "今<00:00:00.200>天" in vtt


def test_vtt_escapes_marks():
    assert "R&amp;D" in result([said("R&D", 0, 1)]).to_vtt()


def test_save_reads_the_kind_from_the_name(tmp_path):
    a = result([said("hola", 0.1, 0.5)], 1.0)
    for name, start in {"a.srt": "1\n", "a.vtt": "WEBVTT", "a.TextGrid": "File type", "a.csv": "word,", "a.txt": "0.1000"}.items():
        a.save(tmp_path / name)
        assert (tmp_path / name).read_text(encoding="utf-8").startswith(start)
    a.save(tmp_path / "a.json")
    assert json.loads((tmp_path / "a.json").read_text(encoding="utf-8"))["words"][0]["text"] == "hola"
    with pytest.raises(ValueError, match="end the name in"):
        a.save(tmp_path / "a.mp4")


def test_no_words():
    a = result([])
    assert a.to_srt() == "" and a.to_vtt().startswith("WEBVTT")


def test_command_refuses_an_unknown_kind_before_working(capsys):
    from ciada.__main__ import main

    assert main(["none.wav", "hola", "es", "-o", "x.docx"]) == 1
    assert "x.docx" in capsys.readouterr().err
