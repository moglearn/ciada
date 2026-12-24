"""The `ciada` command: `ciada clip.wav "what was said" es`, or `python -m ciada` with the same words."""

from __future__ import annotations

import argparse
import os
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
    if given.lower().endswith(".txt") and (os.path.isfile(given) or len(given.split()) == 1):
        return read_text(given)
    return given


def shown(result) -> str:
    """One line per word for a person to read."""
    wide = max([len(w.text) for w in result.words] + [4])
    rows = [f"{'word':<{wide}}   start     end   sounds"]
    for w in result.words:
        if w.said:
            rows.append(f"{w.text:<{wide}}  {w.start:6.2f}  {w.end:6.2f}   {' '.join(s.ipa for s in w.sounds)}")
        else:
            rows.append(f"{w.text:<{wide}}       -       -   not said")
    return "\n".join(rows) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="ciada", description="Find when each word and sound of a text was said in a recording.")
    p.add_argument("audio", help="a sound file")
    p.add_argument("text", help="the words that were said, or a text file that holds them (script.txt, or @file for any name)")
    p.add_argument("language", help="a language code: " + ", ".join(languages()))
    p.add_argument("-o", "--output", metavar="FILE", action="append", default=[], help="write a file, its kind read from the name: " + ", ".join(sorted(WRITERS)) + " (.txt is an Audacity label track). Can be given more than once")
    p.add_argument("--json", action="store_true", help="print JSON instead of a table")
    p.add_argument("--check", action="store_true", help="also look for single words that were never said")
    p.add_argument("--textgrid", metavar="FILE", help="write a Praat TextGrid here")
    p.add_argument("--version", action="version", version=f"ciada {__version__}")
    args = p.parse_args(argv)
    try:
        for o in args.output:
            writer(o)  # a name it cannot write is told before the work, not after it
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
    if args.json:
        sys.stdout.write(plain_data(result))
    elif not args.output and not args.textgrid:
        sys.stdout.write(shown(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
