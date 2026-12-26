"""Many recordings at once, in processes that do several each."""

from __future__ import annotations

import collections
import os
import pickle
import queue
import signal
import threading
from concurrent.futures import BrokenExecutor, Future, ThreadPoolExecutor
from typing import Iterable, Iterator

from . import letters, network, speech
from .aligner import Alignment, align

AHEAD = 2  # recordings handed out per worker: one to work on and one that waits, so that no worker is idle
SHARE = 4  # recordings aligned side by side in one process, on one copy of the models: as fast as a process for each, in a third of the memory


def align_many(items: Iterable, language: str | None = None, *, check: bool = False, workers: int | None = None) -> list[Alignment | Exception]:
    """`align_each` as a list: everything at once when the last recording is done."""
    return list(align_each(list(items), language, check=check, workers=workers))


def align_each(items: Iterable, language: str | None = None, *, check: bool = False, workers: int | None = None) -> Iterator[Alignment | Exception]:
    """Align many recordings, `workers` of them at a time (default: two thirds of the cores, at most 16), and give
    back each result as soon as it and those before it are done.

    items: (audio, text) pairs, or (audio, text, language) to mix languages. Paths are best as
        audio: arrays are copied to the worker. Items are taken a few at a time, so a generator
        over millions of them is fine.
    Yields one result per item, in order: an Alignment, or the exception that item raised. A bad file
    does not stop the rest, and neither does one that takes its process down with it: the processes
    are started again, and the recordings that were under way are tried once more, one at a time.

    The work is done in processes of up to four recordings each, which grow to about 1 GB apiece, and a long
    recording needs its own memory on top (about 0.7 GB for every hour), so keep `workers` small for long recordings.
    Call it under `if __name__ == "__main__":` in a script. With one worker (or one recording) the work is
    done in the calling process, which a recording that needs more memory than there is then ends.
    """
    if workers is None:
        workers = max(1, min(16, (os.cpu_count() or 2) * 2 // 3))
    if hasattr(items, "__len__"):
        workers = min(workers, len(items))
    if workers <= 1:
        for item in items:
            yield _one(item, language, check)
        return
    rest = iter(items)
    under_way: collections.deque[tuple[object, Future]] = collections.deque()
    pool, failed = _Processes(workers), None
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
                under_way.append((item, pool.submit(item, language, check)))
            if not under_way:
                if failed is not None:
                    raise failed
                return
            try:
                result = under_way[0][1].result()
            except BrokenExecutor:
                pool.stop()
                lost = [isinstance(job.exception(), BrokenExecutor) for _, job in under_way]
                again = iter(_one_at_a_time([item for (item, _), gone in zip(under_way, lost) if gone], language, check))
                under_way = collections.deque((item, _done(next(again)) if gone else job) for (item, job), gone in zip(under_way, lost))
                pool = _Processes(workers)
                continue
            except Exception as e:  # the item could not be sent to a worker
                result = e
            under_way.popleft()
            yield result
    finally:
        pool.stop()


class _Processes:
    """Aligns `workers` recordings at a time, SHARE of them in each process. A thread here waits for each of them.

    Not a ProcessPoolExecutor, because that gives a process one thing to do at a time."""

    def __init__(self, workers: int):
        import multiprocessing  # here, because a browser has neither
        from multiprocessing.connection import wait

        spawn = multiprocessing.get_context("spawn")
        self._wait, self._broken = wait, False
        self._free: queue.SimpleQueue = queue.SimpleQueue()  # lines to a thread that has nothing to do, each with its process
        self._threads = ThreadPoolExecutor(workers)
        self._processes, self.started = [], []
        count = -(-workers // SHARE)
        for k in range(count):
            ours, theirs = zip(*(spawn.Pipe() for _ in range(k, workers, count)))
            process = spawn.Process(target=_serve, args=(theirs,), daemon=True)
            process.start()
            self._processes.append(process)
            for line in theirs:
                line.close()  # so that a process that dies closes its end
            self.started += [self._threads.submit(self._ask, line, process) for line in ours]

    def submit(self, *job) -> Future:
        """`_one` of these arguments in one of the processes. BrokenExecutor when a process died meanwhile."""
        return self._threads.submit(self._send, job)

    def _send(self, job):
        data = pickle.dumps(job)  # first: what cannot be sent leaves the line as it is
        return self._ask(*self._free.get(), data)

    def _ask(self, line, process, data: bytes | None = None):
        """The answer to `data`. A process that has started answers once without being asked."""
        try:
            if self._broken:
                raise EOFError
            if data is not None:
                line.send_bytes(data)
            if line not in self._wait([line, process.sentinel]):
                raise EOFError
            return line.recv()
        except (EOFError, OSError):
            self._broken = True
            raise BrokenExecutor("a process died") from None
        finally:
            self._free.put((line, process))

    def stop(self) -> None:
        """Ends the processes, whatever they are doing. What had not been answered yet gets a BrokenExecutor."""
        self._broken = True
        for process in self._processes:
            process.terminate()
        self._threads.shutdown()
        for process in self._processes:
            process.join()


def _serve(lines) -> None:
    """What a process does: one thread for each line, until the other end is closed."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl-C is for the caller, who then ends this process
    speech.THREADS = network.THREADS = letters.THREADS = 1  # one core per recording
    speech.AT_ONCE = 1
    threads = [threading.Thread(target=_answer, args=(line,), daemon=True) for line in lines]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def _answer(line) -> None:
    line.send(None)  # ready
    while True:
        try:
            job = line.recv()
        except (EOFError, OSError):
            return
        except Exception as e:  # the item could not be put together again on this side
            line.send(_portable(e))
            continue
        line.send(_one(*job))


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
                pool = _Processes(1)
                pool.started[0].result()  # raises when no process can start at all: the caller's script starts itself again, or the models are missing
            try:
                out.append(pool.submit(item, language, check).result())
            except BrokenExecutor:
                pool.stop()
                pool = None
                out.append(RuntimeError("the process aligning this recording died (out of memory?)"))
            except Exception as e:  # the item could not be sent
                out.append(e)
    finally:
        if pool is not None:
            pool.stop()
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
