"""The Python that the browser runs (web/python.js), with ONNX Runtime standing where the page's own workers do."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]

PAGE = """
import json, sys, types
import numpy as np
import onnxruntime as real
import soundfile

class Js:  # what Pyodide hands over
    def __init__(self, v): self.v = v
    def to_py(self): return self.v

sessions = []
def open_(data):
    sessions.append(real.InferenceSession(bytes(data), providers=["CPUExecutionProvider"]))
    return json.dumps({"id": len(sessions) - 1, "inputs": [i.name for i in sessions[-1].get_inputs()]})
def run(id, names, types_, shapes, datas, wanted):
    feed = {n: np.frombuffer(d, t).reshape(s) for n, t, s, d in zip(names, types_, shapes, datas)}
    return [(str(a.dtype), a.shape, Js(a.tobytes())) for a in sessions[id].run(wanted, feed)]
sys.modules["ciada_host"] = types.SimpleNamespace(open=open_, run=run)

import ciada
samples, rate = soundfile.read(sys.argv[2], dtype="float32")
text = json.load(open(sys.argv[3], encoding="utf-8"))["text"]
usual = ciada.align((samples, rate), text, "es").to_dict()
for name in [m for m in sys.modules if m.split(".")[0] in ("ciada", "onnxruntime")]:
    del sys.modules[name]

exec(open(sys.argv[1], encoding="utf-8").read())
got = json.loads(align(Js(samples), rate, text, "es", False))
near = all(abs(a["start"] - b["start"]) < 0.002 and abs(a["end"] - b["end"]) < 0.002 for a, b in zip(got["result"]["words"], usual["words"]))
print(json.dumps({"near": near, "words": [len(got["result"]["words"]), len(usual["words"])], "files": sorted(got["files"]), "known": known("zh-CN")}))
"""


def test_the_page_gives_the_same_alignment(tmp_path):
    setup = re.search(r"const SETUP = `\n(.*?)`;", (ROOT / "web/python.js").read_text(encoding="utf-8"), re.S).group(1)
    assert "${" not in setup and "\\" not in setup  # JavaScript would change either
    (tmp_path / "setup.py").write_text(setup, encoding="utf-8")
    (tmp_path / "page.py").write_text(PAGE, encoding="utf-8")
    samples = ROOT / "site/samples"
    run = subprocess.run([sys.executable, str(tmp_path / "page.py"), str(tmp_path / "setup.py"), str(samples / "es.mp3"), str(samples / "es.json")], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(ROOT)})
    assert run.returncode == 0, run.stderr
    got = json.loads(run.stdout.splitlines()[-1])
    assert got["near"] and got["words"][0] == got["words"][1] > 3
    assert got["files"] == [".csv", ".json", ".srt", ".textgrid", ".txt", ".vtt"] and got["known"] == "zh"
