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
mean = " | ".join(f"**{r['ciada']:.1f}** | **{r['mfa']:.1f}** | **{r['mms']:.1f}**" for r in B["noise"]["rows"])
within = "\n".join(f"| {n}, {r['name'][0].lower() + r['name'][1:]} | " + " | ".join(f"{v:.1f}" for v in r["within"][k]) + " |" for r in B["noise"]["rows"] for k, n in (("ciada", "Ciada"), ("mfa", "MFA"), ("mms", "Meta MMS")))
unseen = "\n".join(f"| {n} | " + " | ".join(f"{v:.1f}" for v in B["unseen"]["within"][k]) + " |" for k, n in (("ciada", "Ciada, from spelling"), ("sounds", "Ciada, from linguists’ transcriptions"), ("mms", "Meta MMS")))
people = "\n".join(f"| {n} | " + " | ".join(f"{v:.1f}" for v in r) + " |" for n, r in B["people"]["rows"])
whisperx = "\n".join(f"| {n} | " + " | ".join(f"{a:.1f} | {b:.1f}" for a, b in zip(c, w)) + " |" for n, c, w in B["whisperx"]["rows"])
fa = "\n".join(f"| {n} | {c:.3f} | {q:.3f} |" for n, c, q in B["fa_bench"]["rows"])
fa_mean = B["fa_bench"]["mean"]
method = "\n\n".join(B["method"])
speed = "\n".join(f"| {r['name']} | {r['seconds']:.1f} s{r.get('of', '')} | {r['times']}× | {r['memory']} |" for r in B["speed"]["rows"])

(ROOT / "docs/BENCHMARKS.md").write_text(f"""# Benchmarks

Ciada and the Montreal Forced Aligner (MFA), on recordings whose word edges were made without either of them. The figures are the share of word starts and ends within {B['within_ms']} ms of the reference, in percent.

| Language | Recordings | Ciada | MFA {B['mfa_version']} | Difference |
| --- | --- | ---: | ---: | ---: |
{main}
| **Average of {len(sets)}** | | **{avg['ciada']:.1f}** | **{avg['mfa']:.1f}** | **{avg['ciada'] - avg['mfa']:+.1f}** |

## Noise

{B['noise']['how']}

{B['noise']['mms']}

| Language | Clean, Ciada | MFA | Meta | People talking, Ciada | MFA | Meta | Hiss, Ciada | MFA | Meta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{noise}
| **Average of {len(sets)}** | {mean} |

The same averages at three limits:

| | Within 25 ms | 50 ms | 100 ms |
| --- | ---: | ---: | ---: |
{within}

## Against people

{B['people']['how']}

| | Within 10 ms | 25 ms | 50 ms | 100 ms |
| --- | ---: | ---: | ---: | ---: |
{people}

## WhisperX

{B['whisperx']['how']}

| Recordings | Within 25 ms, Ciada | WhisperX | 50 ms, Ciada | WhisperX | 100 ms, Ciada | WhisperX |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{whisperx}

## FA-Bench

{B['fa_bench']['how']}

| Word timestamp F1 | Ciada 0.1.0 | Quebec, second place |
| --- | ---: | ---: |
{fa}
| **Average** | **{fa_mean[0]:.3f}** | **{fa_mean[1]:.3f}** |

{B['fa_bench']['score']} {B['fa_bench']['note']}

{B['fa_bench']['sizes_how']}

## Unseen languages

{B['unseen']['how']}

| | Within 25 ms | 50 ms | 100 ms |
| --- | ---: | ---: | ---: |
{unseen}

## Speed

{B['speed']['how']}

| System | Time for {B['speed']['minutes']} minutes of speech | RTFx | Peak memory of one process |
| --- | ---: | ---: | ---: |
{speed}

## Method

{method}

[Training data](TRAINING-DATA.md) lists the sets that influenced any choices.
""", encoding="utf-8")
