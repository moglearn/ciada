"""Put together what each place needs, in packaging/out: python packaging/build.py dist/ciada-X-py3-none-any.whl

    npm/       npm publish packaging/out/npm
    hf-model/  hf upload kimitonatsu/ciada packaging/out/hf-model
    hf-space/  hf upload kimitonatsu/ciada packaging/out/hf-space --repo-type space
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT, HF = ROOT / "packaging/out", ROOT / "packaging/huggingface"
ENGINE = [ROOT / "web" / f for f in ("index.js", "python.js", "models.js")]

if __name__ == "__main__":
    wheel = Path(sys.argv[1])
    version = re.search(r'^version = "(.+)"', (ROOT / "pyproject.toml").read_text(encoding="utf-8"), re.M).group(1)
    assert wheel.name == f"ciada-{version}-py3-none-any.whl", f"{wheel.name} is not version {version}"
    assert json.loads((ROOT / "web/package.json").read_text())["version"] == version, "web/package.json has another version"
    assert wheel.name in (ROOT / "web/index.js").read_text(), "web/index.js names another wheel"
    shutil.rmtree(OUT, ignore_errors=True)

    shutil.copytree(ROOT / "web", OUT / "npm", ignore=shutil.ignore_patterns("*.whl"))
    shutil.copy(wheel, OUT / "npm")
    for f in ("LICENSE", "NOTICE"):
        shutil.copy(ROOT / f, OUT / "npm")

    codes = json.loads((ROOT / "docs/languages.json").read_text(encoding="utf-8"))
    card = (HF / "model.md").read_text(encoding="utf-8")
    card = card.replace("@CODES@", json.dumps(["no" if c == "nb" else c for c in codes]))
    shutil.copytree(ROOT / "ciada/weights", OUT / "hf-model")
    (OUT / "hf-model/README.md").write_text(card, encoding="utf-8")
    for f in ("LICENSE", "NOTICE"):
        shutil.copy(ROOT / f, OUT / "hf-model")

    # A static Space serves one folder: the demo sits at its root, and every other page is on ciada.dev.
    space = OUT / "hf-space"
    for folder in ("assets", "samples"):
        shutil.copytree(ROOT / "site" / folder, space / folder)
    (space / "engine").mkdir()
    for f in (*ENGINE, wheel):
        shutil.copy(f, space / "engine")
    page = (ROOT / "site/demo/index.html").read_text(encoding="utf-8")
    page = re.sub(r'href="\.\./((?:demo|benchmarks|languages|docs)/)?(["#])', r'href="https://ciada.dev/\1\2', page)
    (space / "index.html").write_text(page.replace("../", ""), encoding="utf-8")
    (space / "demo.js").write_text((ROOT / "site/demo/demo.js").read_text(encoding="utf-8").replace("../", "./"), encoding="utf-8")
    shutil.copy(HF / "space.md", space / "README.md")
    print("npm, hf-model and hf-space are in", OUT.relative_to(ROOT))
