"""Put together what each place needs, in packaging/out: python packaging/build.py dist/ciada-X-py3-none-any.whl

    npm/       npm publish packaging/out/npm
    hf-model/  hf upload moglearn/ciada packaging/out/hf-model
    hf-space/  hf upload moglearn/ciada packaging/out/hf-space --repo-type space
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

    figures = json.loads((ROOT / "docs/benchmarks.json").read_text(encoding="utf-8"))["average"]
    codes = json.loads((ROOT / "docs/languages.json").read_text(encoding="utf-8"))
    card = (HF / "model.md").read_text(encoding="utf-8")
    for k, v in {"@CODES@": json.dumps(["no" if c == "nb" else c for c in codes]), "@CIADA@": str(figures["ciada"]), "@MFA@": str(figures["mfa"])}.items():
        card = card.replace(k, v)
    shutil.copytree(ROOT / "ciada/weights", OUT / "hf-model")
    (OUT / "hf-model/README.md").write_text(card, encoding="utf-8")
    for f in ("LICENSE", "NOTICE"):
        shutil.copy(ROOT / f, OUT / "hf-model")

    shutil.copytree(ROOT / "site", OUT / "hf-space", ignore=shutil.ignore_patterns("_headers", "robots.txt", "sitemap.xml"))
    (OUT / "hf-space/engine").mkdir(exist_ok=True)
    for old in (OUT / "hf-space/engine").iterdir():
        old.unlink()
    for f in (*ENGINE, wheel):
        shutil.copy(f, OUT / "hf-space/engine")
    shutil.copy(HF / "space.md", OUT / "hf-space/README.md")
    print("npm, hf-model and hf-space are in", OUT.relative_to(ROOT))
