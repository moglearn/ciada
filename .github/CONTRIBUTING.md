# Contributing to Ciada

Bug reports, corrections to a language's reader and documentation fixes are welcome. For a large change, open an issue first so we can agree on the approach.

## Setup

```bash
git clone https://github.com/moglearn/ciada
cd ciada
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all]" pytest
pytest -q
```

## Corrections to a language

If you read a language and Ciada gets its spelling wrong, tell us the word, how Ciada read it and how it is said. IPA is best, but a rhyme or a comparison with another word also helps. Most readers were written from published spelling rules by someone who does not speak the language, so this is the most useful thing you can send.

## Changes to accuracy

A pull request that changes where edges land needs a measurement on recordings with hand-placed edges that were not used to make the change: the set, the number of recordings and speakers, and the share of edges within 25 ms before and after.

## Generated pages

`docs/BENCHMARKS.md` and the pages under `site/` are written by scripts. Edit `docs/benchmarks.json` or `scripts/graphics/site.py`, then run `python scripts/benchmarks_page.py` or `python scripts/graphics/site.py`.

## Pull requests

- One change each, and `pytest -q` passes.
- Do not add recordings or third-party data. Point to the source and its license.
- Avoid new dependencies. The package needs numpy, onnxruntime and soundfile.

By contributing you agree that your contribution is licensed under Apache-2.0.
