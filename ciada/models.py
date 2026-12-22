"""Where the model files live and how they get there.

Four files, 21 MB together: the speech model (cut down from ZIPA small, CC BY 4.0), the two graphs
of the aligner itself, and the letter model that reads English spelling. They are kept in one folder, `~/.cache/ciada` unless
CIADA_CACHE names another, and fetched on first use. Every download is checked against a recorded SHA-256.
"""

from __future__ import annotations

import hashlib
import os

# name: (file name, address or None while unpublished, SHA-256)
FILES = {
    "speech": ("small-1/speech.onnx", None, "40eb273068fd9977a509a2ee1a9c0b4eb95a236b7c754e53bae574f6dd77badb"),
    "listen": ("small-1/listen.onnx", None, "050df027877bd1a0b0042e7444d8e4dadead22c2052085b845333e92b9a29fb5"),
    "pairs": ("small-1/pairs.onnx", None, "676fb5aeaf856a57872716f37f6fd0736ec22b9f2bed7e080578ace8e579f0c3"),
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
