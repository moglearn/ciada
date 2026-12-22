"""Where the model files live and how they get there.

Four files: the speech model (ZIPA small with 8-bit weights, 71 MB, CC BY 4.0), the two graphs
of the aligner itself (the first, `listen`, also with 8-bit weights), and the letter model that
reads English spelling. Setting CIADA_SPEECH=small picks a 52 MB copy of the speech model instead:
the same word times, slower. They are kept in one folder, `~/.cache/ciada` unless
CIADA_CACHE names another, and fetched on first use. Every download is checked against a recorded SHA-256.
"""

from __future__ import annotations

import hashlib
import os

# name: (file name, address or None while unpublished, SHA-256)
FILES = {
    # the model.int8.onnx of huggingface.co/anyspeech/zipa-small-crctc-500k with its front end also in 8 bits and its activations in fewer steps
    "speech": ("zipa-small-int8-2.onnx", None, "81cbae2c4ece1eb8c6bb6706bad434a27fb194715d03759967bdf8284d72c9f9"),
    "speech-small": (
        "zipa-small-q4.onnx",
        "https://huggingface.co/kimitonatsu/pronunciada/resolve/5859863ba5b627e5690c5ac707be723af2ea2f7f/"
        "zipa-small-crctc-500k/model.q4.onnx",
        "17156f4e9342140d795fc24f65637a51109a0c5f4958771801f5fbfa4dc042d5",
    ),
    "listen": ("c6/listen-int8.onnx", None, "a4dddd4841fd62014a15f08a221679c31472cfba0a6c5dfdf6bd864c0ac33755"),
    "pairs": ("c6/pairs.onnx", None, "1f0abe27d36e36883433e8b1fcc3e0c2343c678fd944599ae249b264fca97d00"),
    "letters": ("letters.onnx", None, "9bac9629d9a9a635c84397e40b369992ee67f99d48efcc9d1254581c2c18f04e"),
}
TRIES = 3
TIMEOUT = 60.0


class ModelError(RuntimeError):
    """A model file is missing and could not be fetched."""


def cache_dir() -> str:
    return os.environ.get("CIADA_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "ciada")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dest: str, digest: str) -> None:
    """Download to a temporary name beside `dest`, check it, then move it into place."""
    import time
    import urllib.request

    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part = f"{dest}.{os.getpid()}.part"
    last: Exception | None = None
    for attempt in range(TRIES):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ciada"})
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r, open(part, "wb") as f:
                for chunk in iter(lambda: r.read(1 << 20), b""):
                    f.write(chunk)
            last = None
            break
        except Exception as e:  # no network, a timeout, a cut connection
            last = e
            if attempt + 1 < TRIES:
                time.sleep(2.0 * (attempt + 1))
    try:
        if last is not None:
            raise ModelError(
                f"could not download {url} ({type(last).__name__}: {last}). "
                f"Without internet access, fetch that address elsewhere and save it as {dest}."
            ) from last
        if sha256(part) != digest:
            raise ModelError(f"{os.path.basename(dest)}: the download does not match its recorded SHA-256")
        os.replace(part, dest)
    finally:
        if os.path.exists(part):
            os.remove(part)


def path(name: str) -> str:
    """The local path of a model file, downloading it first if needed."""
    if name == "speech" and os.environ.get("CIADA_SPEECH", "").lower() in ("small", "q4"):
        name = "speech-small"
    file, url, digest = FILES[name]
    dest = os.path.join(cache_dir(), file)
    if os.path.isfile(dest):
        return dest
    if url is None:
        raise ModelError(f"{file} is not published yet. Put it at {dest}, or set CIADA_CACHE to the folder that holds it.")
    fetch(url, dest, digest)
    return dest


def session(model, threads: int | None = None):
    """An ONNX Runtime session for a model file (or its bytes), set up for calls that all differ in length."""
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.log_severity_level = 3
    # every clip length is a new shape: the planner and the arena would each keep a block per shape
    so.enable_mem_pattern = False
    so.enable_cpu_mem_arena = False
    # the models run one after another; threads left waiting by one would take cores from the next
    so.add_session_config_entry("session.force_spinning_stop", "1")
    if threads:
        so.intra_op_num_threads, so.inter_op_num_threads = int(threads), 1
    return ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])
