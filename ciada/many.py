"""Many recordings at once, each in a process of its own."""

from __future__ import annotations

import collections
import os
import pickle
import sys
from concurrent.futures import BrokenExecutor, Future
from typing import Iterable, Iterator

from . import letters, network, speech
from .aligner import Alignment, align

AHEAD = 2  # recordings handed out per worker: one to work on and one that waits, so that no worker is idle


def align_many(items: Iterable, language: str | None = None, *, check: bool = False, workers: int | None = None) -> list[Alignment | Exception]:
    """`align_each` as a list: everything at once when the last recording is done."""
    return list(align_each(list(items), language, check=check, workers=workers))


def align_each(items: Iterable, language: str | None = None, *, check: bool = False, workers: int | None = None) -> Iterator[Alignment | Exception]:
    """Align many recordings, each in one of `workers` processes (default: half the cores, at most 8), and give
    back each result as soon as it and those before it are done.

    items: (audio, text) pairs, or (audio, text, language) to mix languages. Paths are best as
        audio: arrays are copied to the worker. Items are taken a few at a time, so a generator
        over millions of them is fine.
    Yields one result per item, in order: an Alignment, or the exception that item raised. A bad file
    does not stop the rest, and neither does one that takes its process down with it: the processes
    are started again, and the recordings that were under way are tried once more, one at a time.

    Each process loads its own copy of the models, about 0.3 GB, and a long recording needs its own
    memory on top (about 0.7 GB for every hour), so keep `workers` small for long recordings.
    Call it under `if __name__ == "__main__":` in a script. With one worker (or one recording) the work is
    done in the calling process, which a recording that needs more memory than there is then ends.
    """
    if workers is None:
        workers = max(1, min(8, (os.cpu_count() or 2) // 2))
    if hasattr(items, "__len__"):
        workers = min(workers, len(items))
    if workers <= 1:
        for item in items:
            yield _one(item, language, check)
        return
    rest = iter(items)
    under_way: collections.deque[tuple[object, Future]] = collections.deque()
    pool, failed = _pool(workers), None
    try:
        while True:
            while failed is None and len(under_way) < workers * AHEAD:
                try:
                    item = next(rest)
                except StopIteration:
                    break
                except Exception as e:  # raised once the recordings already taken are given back
                    failed = e
                    break
                under_way.append((item, _submit(pool, item, language, check)))
            if not under_way:
                if failed is not None:
                    raise failed
                return
            try:
                result = under_way[0][1].result()
            except BrokenExecutor:
                _stop(pool)
                lost = [isinstance(job.exception(), BrokenExecutor) for _, job in under_way]
                again = iter(_one_at_a_time([item for (item, _), gone in zip(under_way, lost) if gone], language, check))
                under_way = collections.deque((item, _done(next(again)) if gone else job) for (item, job), gone in zip(under_way, lost))
                pool = _pool(workers)
                continue
            except Exception as e:  # the item could not be sent to a worker
                result = e
            under_way.popleft()
            yield result
    finally:
        _stop(pool)


def _pool(workers: int):
    import multiprocessing  # here, because a browser has neither
    from concurrent.futures import ProcessPoolExecutor

    return ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), initializer=_worker)


def _stop(pool) -> None:
    """Ends the pool's processes. When one has died, Python 3.10 and early 3.11 wait forever for the audio still
    on its way to it (python/cpython#94777). Closing the end nobody reads from lets go of it, as later versions do."""
    if sys.version_info >= (3, 12):
        return pool.shutdown(cancel_futures=True)
    waits, queue, unanswered = pool._executor_manager_thread, pool._call_queue, pool._pending_work_items
    pool.shutdown(wait=False, cancel_futures=True)
    while waits is not None and waits.is_alive():
        waits.join(0.05)
        if pool._broken and not unanswered:  # every recording has been told by now
            queue._reader.close()


def _worker():
    speech.THREADS = network.THREADS = letters.THREADS = 1  # one core per process
    speech.AT_ONCE = 1


def _submit(pool, item, language, check) -> Future:
    try:
        return pool.submit(_one, item, language, check)
    except BrokenExecutor as e:  # a worker died since the last look
        job: Future = Future()
        job.set_exception(e)
        return job


def _done(result) -> Future:
    job: Future = Future()
    job.set_result(result)
    return job


def _one_at_a_time(items: list, language, check) -> list:
    """The recordings that were under way when a process died, alone: the one to blame fails by itself, and one that only lacked memory has it all."""
    out, pool = [], None
    try:
        for item in items:
            if pool is None:
                pool = _pool(1)
                pool.submit(int).result()  # raises when no process can start at all: the caller's script starts itself again, or the models are missing
            try:
                out.append(pool.submit(_one, item, language, check).result())
            except BrokenExecutor:
                _stop(pool)
                pool = None
                out.append(RuntimeError("the process aligning this recording died (out of memory?)"))
            except Exception as e:  # the item could not be sent
                out.append(e)
    finally:
        if pool is not None:
            _stop(pool)
    return out


def _one(item, language, check):
    try:
        if not isinstance(item, (tuple, list)) or not 2 <= len(item) <= 3:
            raise ValueError("each item must be (audio, text) or (audio, text, language)")
        audio, text, *own = item
        return align(audio, text, own[0] if own else language, check=check)
    except Exception as e:  # handed back in place of the result
        return _portable(e)


def _portable(e: Exception) -> Exception:
    """The exception itself if it survives the way back to the caller's process; some libraries' own do not, and would take the pool down."""
    try:
        pickle.loads(pickle.dumps(e))
        return e
    except Exception:
        return RuntimeError(f"{type(e).__name__}: {e}")
