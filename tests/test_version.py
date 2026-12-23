import re
from pathlib import Path

import ciada


def test_version():
    text = (Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r'^version = "(.+)"', text, re.M).group(1) == ciada.__version__
