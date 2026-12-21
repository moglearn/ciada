"""`python -m ciada clip.wav "what was said" es` prints the alignment as JSON."""

from __future__ import annotations

import argparse
import json
import sys

from . import align, languages


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="ciada", description="Find when each word and sound of a text was said in a recording.")
    p.add_argument("audio", help="a sound file")
    p.add_argument("text", help='the words that were said, or "@file" to read them from a text file')
    p.add_argument("language", help="one of: " + ", ".join(languages()))
    p.add_argument("--check", action="store_true", help="also look for single words that were never said")
    p.add_argument("--textgrid", metavar="FILE", help="write a Praat TextGrid here instead of printing JSON")
    args = p.parse_args(argv)
    text = args.text
    if text.startswith("@"):
        with open(text[1:], encoding="utf-8") as f:
            text = f.read()
    result = align(args.audio, text, args.language, check=args.check)
    if args.textgrid:
        with open(args.textgrid, "w", encoding="utf-8") as f:
            f.write(result.to_textgrid())
    else:
        json.dump(result.to_dict(), sys.stdout, ensure_ascii=False, indent=1)
        sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
