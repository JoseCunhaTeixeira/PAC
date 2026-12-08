"""The run's lock between programs: one application writing a run at a time.

The lock is a lock file in the run's folder, `.run.lock`. A writer that must be alone holds it
exclusively; writers that may work beside each other hold it shared, so that they do not exclude
each other (a curve picked while the run is inverted) but exclude an exclusive one, which excludes
them. A writer that finds the run held waits up to `wait_s`, then is refused with who holds it. A
thread holding the run takes it again freely (a tool calling another that writes the same run).
PAC's pages and jobs hold it shared (`writing`)."""

import threading
import time
from collections.abc import Generator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import TextIO

from sigpipe.applications.line.folder import RunError
from sigpipe.running.locking import lock_file, unlock_file

RUN_LOCK = ".run.lock"
# How often a writer waiting for the run tries again.
_POLL_S = 0.1
# How long a page waits for a run another program writes, before it is refused.
WAIT_S = 5.0


class RunBusy(RunError):
    """Another application, or another task, writes the run."""


_held = threading.local()


@contextmanager
def run_lock(
    run_folder: Path, owner: str, *, shared: bool = False, wait_s: float = 0.0
) -> Generator[None]:
    """Run `run_folder` held for `owner` (who writes, named in RunBusy) while the block writes it:
    exclusively, or `shared` with the other shared writers. Raises RunBusy, naming the exclusive
    holder, when the run stays held otherwise past `wait_s` seconds."""
    holding: dict[Path, int] = getattr(_held, "runs", None) or {}
    _held.runs = holding
    key = run_folder.resolve()
    if holding.get(key):
        holding[key] += 1
        try:
            yield
        finally:
            holding[key] -= 1
        return
    with (run_folder / RUN_LOCK).open("a+", encoding="utf-8") as lock:
        deadline = time.monotonic() + wait_s
        while True:
            try:
                lock_file(lock, shared=shared, wait=False)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    lock.seek(0)
                    holder = lock.read().strip() or "another writer"
                    raise RunBusy(
                        f"Run {run_folder.name} is being written by {holder}: try again when "
                        "it ends."
                    ) from None
                time.sleep(_POLL_S)
        holding[key] = 1
        try:
            if not shared:
                _say(lock, owner)
            yield
        finally:
            holding.pop(key, None)
            if not shared:
                _say(lock, "")
            unlock_file(lock)


def _say(lock: TextIO, owner: str) -> None:
    """The exclusive holder named in the lock file, for the writers it refuses."""
    lock.seek(0)
    lock.truncate()
    lock.write(owner)
    lock.flush()


def writing(run_folder: Path) -> AbstractContextManager[None]:
    """`run_folder` held while PAC writes it: shared with PAC's other pages and jobs, a writer
    of its own kept out meanwhile (run_lock). Raises RunBusy, saying so, while one writes it."""
    return run_lock(run_folder, "PAC", shared=True, wait_s=WAIT_S)
