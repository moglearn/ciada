"""The `ciada` command: `ciada clip.wav "what was said" es`, or `python -m ciada` with the same words."""

from __future__ import annotations

import argparse
import os
import re
import sys

from . import __version__, align, languages
from .formats import WRITERS, plain_data, writer
from .models import ModelError


def read_text(path: str) -> str:
    """A text file in UTF-8, or in UTF-16 when it says so (as Windows Notepad may save it)."""
    with open(path, "rb") as f:
        data = f.read()
    code = "utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    try:
        return data.decode(code)
    except UnicodeDecodeError:
        raise ValueError(f"{path} is not UTF-8 text: save it as UTF-8") from None


def text_of(given: str) -> str:
    """The text itself, or what is in the file it names."""
    if given.startswith("@"):
        return read_text(given[1:])
    folder, name = os.path.split(given)
    if name.lower().endswith(".txt") and (folder or len(given.split()) == 1):  # also when there is no such file: better an error than its name read as speech
        return read_text(given)
    ending = os.path.splitext(name)[1]
    if os.path.exists(given) and not os.path.isdir(given) and (folder or ending):  # a pipe is a file too: <(cat script.txt)
        return read_text(given)
    if len(given.split()) == 1 and (folder and re.fullmatch(r"\.[A-Za-z]\w{1,9}", ending) and "://" not in given or ending.lower() in (".lab", ".md", ".srt", ".vtt", ".textgrid")):
        raise ValueError(f"there is no file {given} (to align these very words, end them with a space)")
    return given


def writable(path: str, inputs: list[str]) -> None:
    """Raises before the work, not after it, when a file could not be written or would replace one that is read."""
    folder = os.path.dirname(path) or "."
    if not os.path.isdir(folder):
        raise ValueError(f"cannot write {path}: there is no folder {folder}")
    if os.path.isdir(path):
        raise ValueError(f"cannot write {path}: it is a folder")
    if not os.access(path if os.path.exists(path) else folder, os.W_OK):
        raise ValueError(f"cannot write {path}: permission denied")
    if os.path.exists(path) and any(os.path.exists(i) and os.path.samefile(path, i) for i in inputs):
        raise ValueError(f"{path} is the file being read: give the output another name")


def shown(result) -> str:
    """One line per word for a person to read, and one for each piece of speech that the text does not have, where it was said."""
    wide = max([len(w.text) for w in result.words] + [4])
    rows = [f"{'word':<{wide}}   start     end   sounds"]
    more = {i: [x for x in result.extra if x.before == i] for i in range(len(result.words) + 1)}
    row = lambda x: f"{'...':<{wide}}  {x.start:6.2f}  {x.end:6.2f}   not in the text: {' '.join(x.sounds)}"
    for i, w in enumerate(result.words):
        rows += map(row, more[i])
        if w.said:
            rows.append(f"{w.text:<{wide}}  {w.start:6.2f}  {w.end:6.2f}   {' '.join(s.ipa for s in w.sounds)}")
        elif any(c.isalnum() for c in w.text):
            rows.append(f"{w.text:<{wide}}       -       -   not said")
    rows += map(row, more[len(result.words)])
    return "\n".join(rows) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="ciada", description="Find when each word and sound of a text was said in a recording.")
    p.add_argument("audio", help="a sound file")
    p.add_argument("text", help="the words that were said, or a text file that holds them (script.txt, or @file for any name)")
    p.add_argument("language", help="a language code: " + ", ".join(languages()))
    p.add_argument("-o", "--output", metavar="FILE", action="append", default=[], help="write a file, its kind read from the name: " + ", ".join(sorted(WRITERS)) + " (.txt is an Audacity label track). Can be given more than once")
    p.add_argument("--json", action="store_true", help="print JSON instead of a table")
    p.add_argument("--check", action="store_true", help="also look for single words that were never said, and for speech that is not in the text")
    p.add_argument("--textgrid", metavar="FILE", help="write a Praat TextGrid here")
    p.add_argument("--version", action="version", version=f"ciada {__version__}")
    args = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure") and not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")  # Windows would write a pipe in its own code page, which has no ə
    try:
        for o in args.output:
            writer(o)  # the same for a kind of file it cannot write
        outputs = [*args.output, *filter(None, [args.textgrid])]
        twice = [o for i, o in enumerate(outputs) if os.path.realpath(o) in map(os.path.realpath, outputs[:i])]
        if twice:
            raise ValueError(f"{twice[0]} is given twice as a file to write")
        for o in outputs:
            writable(o, [args.audio, args.text.removeprefix("@")])
        result = align(args.audio, text_of(args.text), args.language, check=args.check)
        for o in args.output:
            result.save(o)
        if args.textgrid:
            with open(args.textgrid, "w", encoding="utf-8") as f:
                f.write(result.to_textgrid())
    except (OSError, ValueError, ImportError, ModelError) as e:
        print(f"ciada: {e}", file=sys.stderr)
        return 1
    if result.warning:
        print(f"ciada: warning: {result.warning}", file=sys.stderr)
    real = [w for w in result.words if any(c.isalnum() for c in w.text)]
    missing = sum(not w.said for w in real)
    if missing and outputs:  # the table shows it, a file of subtitles does not
        print(f"ciada: {missing} of {len(real)} words were not found in the recording and are left out or have no times", file=sys.stderr)
    try:
        if args.json:
            sys.stdout.write(plain_data(result))
        elif not args.output and not args.textgrid:
            sys.stdout.write(shown(result))
        sys.stdout.flush()
    except BrokenPipeError:  # the program that was reading, such as head, has seen enough
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
