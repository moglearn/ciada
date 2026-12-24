"""Writes docs/BENCHMARKS.md from docs/benchmarks.json.

    python scripts/benchmarks_page.py
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
B = json.loads((ROOT / "docs/benchmarks.json").read_text(encoding="utf-8"))

sets = sorted(B["sets"], key=lambda r: -r["ciada"])
main = "\n".join(f"| {r['language']} | {r['set']}, {r['what']} | {r['ciada']:.1f} | {r['mfa']:.1f} | {r['ciada'] - r['mfa']:+.1f} |" for r in sets)
avg = B["average"]
noise = "\n".join(f"| {n} | " + " | ".join(f"{v:.1f}" for v in row) + " |" for n, row in B["noise"]["sets"])
mean = " | ".join(f"**{r['ciada']:.1f}** | **{r['mfa']:.1f}**" for r in B["noise"]["rows"])
speed = "\n".join(f"| {r['name']} | {r['seconds']:.1f} s | {r['times']}× | {r['memory']} |" for r in B["speed"]["rows"])

(ROOT / "docs/BENCHMARKS.md").write_text(f"""# Benchmarks

Ciada against the Montreal Forced Aligner (MFA), the usual tool for this job, on recordings whose word edges were not made with either of them. The numbers are the share of word starts and ends within {B['within_ms']} ms of the reference, in percent.

| Language | Recordings | Ciada | MFA {B['mfa_version']} | Difference |
| --- | --- | ---: | ---: | ---: |
{main}
| **Average of {len(sets)}** | | **{avg['ciada']:.1f}** | **{avg['mfa']:.1f}** | **{avg['ciada'] - avg['mfa']:+.1f}** |

## In noise

{B['noise']['how']}

| Language | Clean, Ciada | MFA | People talking, Ciada | MFA | Hiss, Ciada | MFA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{noise}
| **Average of {len(sets)}** | {mean} |

## Speed

{B['speed']['how']}

| System | Time for {B['speed']['minutes']} minutes of speech | Times real time | Peak memory of one process |
| --- | ---: | ---: | ---: |
{speed}

## How it was measured

The average gives each language the same weight.

Both systems got the audio and the plain words. Ciada read the words with its own rules. MFA {B['mfa_version']} used its released model and dictionary for the language, and its own letter-to-sound model for words the dictionary did not have. Dutch has no such model, so there the missing words got Ciada's sounds. MFA was run with two speaker settings and the better one counts. It got each word of the reference as one word. Its own way of cutting Korean words into smaller parts was not used.

We chose sets that do not name MFA as the source of their marks. Some were marked by hand from the start. Waxholm, IFA, C-COST and the Seoul Corpus began with a different automatic aligner and were corrected by hand. MARC-Fr was marked by sound, and its word edges are probably derived from those. The maker of Databaker does not say how its marks were made, but their positions fit manual placement.

Edges marked within 5 ms of the start or end of a file are left out for both systems, because many of those are the file's limit. Clips with a word MFA could not pronounce are left out for both.

Mandarin is one speaker in a studio, and Dutch and Portuguese have two speakers each. The Dutch spelling rules were corrected on half of the IFA recordings. On the other half Ciada gets 82.0 and MFA 64.2. The marks of two of the four Italian speakers look unreliable, which lowers both systems. [Training data](TRAINING-DATA.md) says which of these sets played a part in choices.
""", encoding="utf-8")
