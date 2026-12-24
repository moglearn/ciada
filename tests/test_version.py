"""The version is written in seven places; they have to agree."""

import re
from pathlib import Path

import pytest

import ciada

ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize(
    "file, pattern",
    [
        ("pyproject.toml", r'^version = "(.+)"'),
        ("web/package.json", r'^\s*"version": "(.+)"'),
        ("web/index.js", r"ciada-([\d.]+)-py3-none-any\.whl"),
        ("site/index.html", r'"softwareVersion": ?"([\d.]+)"'),
        ("CITATION.cff", r"^version: (.+)"),
        ("packaging/conda/recipe.yaml", r'^  version: "(.+)"'),
    ],
)
def test_version(file, pattern):
    assert re.search(pattern, (ROOT / file).read_text(encoding="utf-8"), re.M).group(1) == ciada.__version__
