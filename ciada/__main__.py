"""`python -m ciada clip.wav "what was said" es` prints the alignment as JSON."""

from __future__ import annotations

import argparse
import json
import sys

from . import align, languages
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


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="ciada", description="Find when each word and sound of a text was said in a recording.")
    p.add_argument("audio", help="a sound file")
    p.add_argument("text", help='the words that were said, or "@file" to read them from a text file')
    p.add_argument("language", help="one of: " + ", ".join(languages()))
    p.add_argument("--check", action="store_true", help="also look for single words that were never said")
    p.add_argument("--textgrid", metavar="FILE", help="write a Praat TextGrid here instead of printing JSON")
    args = p.parse_args(argv)
    try:
        text = read_text(args.text[1:]) if args.text.startswith("@") else args.text
        result = align(args.audio, text, args.language, check=args.check)
        if args.textgrid:
            with open(args.textgrid, "w", encoding="utf-8") as f:
                f.write(result.to_textgrid())
    except (OSError, ValueError, ImportError, ModelError) as e:
        print(f"ciada: {e}", file=sys.stderr)
        return 1
    if result.warning:
        print(f"ciada: warning: {result.warning}", file=sys.stderr)
    if not args.textgrid:
        json.dump(result.to_dict(), sys.stdout, ensure_ascii=False, indent=1)
        sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
