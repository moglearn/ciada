"""The model files, which come inside the package: nothing is downloaded, at install or later.

Four files, 21 MB together: the speech model (cut down from ZIPA small, CC BY 4.0), the two graphs
of the aligner itself, and the letter model that reads English spelling.
"""

from __future__ import annotations

import os

FILES = {"speech": "speech.onnx", "listen": "listen.onnx", "pairs": "pairs.onnx", "letters": "letters.onnx"}


class ModelError(RuntimeError):
    """A model file is missing or damaged."""


def folder() -> str:
    """Where the model files are: inside the package, unless CIADA_MODELS names another folder."""
    return os.environ.get("CIADA_MODELS") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights")


def path(name: str) -> str:
    file = os.path.join(folder(), FILES[name])
    if not os.path.isfile(file):
        raise ModelError(f"{file} is missing. Installing the package again puts it back: pip install --force-reinstall ciada")
    return file


def session(model, threads: int | None = None):
    """An ONNX Runtime session for a model file (or its bytes), set up for calls that all differ in length."""
    os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")  # its own builds report usage to Microsoft unless this is set before they load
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
    try:
        return ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])
    except Exception as e:
        name = model if isinstance(model, str) else "a model"
        raise ModelError(f"{name} could not be loaded; the file may be damaged. Installing the package again puts it back: pip install --force-reinstall ciada ({e})") from None
