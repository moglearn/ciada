"""The model files, which come inside the package: nothing is downloaded, at install or later.

Four files, 15 MB together: the speech model (cut down from ZIPA small, CC BY 4.0), the two graphs
of the aligner itself, and the letter model that reads English spelling.
"""

from __future__ import annotations

import os
import sys
import threading

FILES = {"speech": "speech.onnx", "listen": "listen.onnx", "pairs": "pairs.onnx", "letters": "letters.onnx"}


_POOL = threading.Lock()
_pooled = False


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


def _share_memory(ort) -> None:
    """One pool of working memory for all the models.

    macOS keeps the large blocks a program gives back, and every clip length asks for new sizes, so a
    process grew with each longer clip. The pool begins as one block with room for two windows of audio
    at once: only the part of it that was ever used takes memory, and every length fits into the same
    part. (With arena_extend_strategy 1 the first block is not made, and the pool grows without end.)

    It is made once, before the first model loads: a second one takes the place of the first, and a model that another
    thread is loading at that moment would be left without the pool it is using, which ends the program."""
    global _pooled
    with _POOL:
        if not _pooled:
            _make_pool(ort)
            _pooled = True


def _make_pool(ort) -> None:
    try:
        where = ort.OrtMemoryInfo("Cpu", ort.OrtAllocatorType.ORT_ARENA_ALLOCATOR, 0, ort.OrtMemType.DEFAULT)
        sizes = {"initial_chunk_size_bytes": 256 << 20, "initial_growth_chunk_size_bytes": 16 << 20, "max_dead_bytes_per_chunk": 1 << 20}
        ort.create_and_register_allocator(where, ort.OrtArenaCfg({"arena_extend_strategy": 0, **sizes}))
    except Exception:
        pass  # the program around us may have set up its own, which then serves


def session(model, threads: int | None = None):
    """An ONNX Runtime session for a model file (or its bytes), set up for calls that all differ in length."""
    os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")  # its own builds report usage to Microsoft unless this is set before they load
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.log_severity_level = 3
    # every clip length is a new shape: the planner and an arena per model would each keep a block per shape
    so.enable_mem_pattern = False
    so.enable_cpu_mem_arena = sys.platform == "darwin"
    if so.enable_cpu_mem_arena:
        _share_memory(ort)
        so.add_session_config_entry("session.use_env_allocators", "1")
    # the models run one after another; threads left waiting by one would take cores from the next
    so.add_session_config_entry("session.force_spinning_stop", "1")
    if threads:
        so.intra_op_num_threads, so.inter_op_num_threads = int(threads), 1
    try:
        return ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])
    except Exception as e:
        name = model if isinstance(model, str) else "a model"
        raise ModelError(f"{name} could not be loaded; the file may be damaged. Installing the package again puts it back: pip install --force-reinstall ciada ({e})") from None
