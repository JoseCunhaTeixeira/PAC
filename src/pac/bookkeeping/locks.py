"""The run's lock between programs, sigpipe's lock file in the run's folder (RUN_LOCK).

PAC's pages and jobs writing a run hold it shared (`writing`), keeping an exclusive holder out
(PAC's routes keep a page's change out while a job works on the run: pac.api.checks's
check_no_job). sigpipe's profile runner holds it exclusively while it computes the run (PAC's
processing job, PACo's workflow: sigpipe's computing), the upgrade script while it converts one
and PAC while it erases one (`erasing`); each keeps them out meanwhile. A run being computed
(sigpipe's being_computed) is read as it grows, its windows as they finish, and written by nothing
until it ends: a pick, a measure, an inversion or an erase is refused at once
(check_not_computed). A writer that finds the run held otherwise waits up to `wait_s`, then is
refused with the exclusive holder's name. A thread holding the run takes it again freely, in the
hold it has (a job's history written while the job holds the run)."""

import threading
import time
from collections.abc import Generator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Literal, TextIO

from paco.jobs import JOBS
from sigpipe.applications.profile.folder import RUN_LOCK, RunError, being_computed
from sigpipe.running.locking import lock_file, unlock_file

# How often a writer waiting for the run tries again.
_POLL_S = 0.1
# How long PAC waits for a run the upgrade script converts, before it is refused.
WAIT_S = 5.0


class RunBusy(RunError):
    """The run held by a writer that keeps this one out: the upgrade script converting it, or PAC
    writing it while the upgrade script asks."""


class RunBeingComputed(RunBusy):
    """Run `run_folder` (<profile>/<run_id>) being computed by sigpipe's profile runner
    (being_computed), or inverted by PACo's job holding it so (pacos_inversion): what changes it
    waits for the run's end, and what reads it for its run.json (none yet as it starts)."""

    def __init__(self, run_folder: Path) -> None:
        doing = (
            "being computed" if pacos_inversion(run_folder) is None else "being inverted by PACo"
        )
        super().__init__(
            f"Run {run_folder.parent.name}/{run_folder.name} is {doing}. Pick, measure or invert "
            "when it ends."
        )


def pacos_inversion(run_folder: Path) -> Literal["inversion", "petro_inversion"] | None:
    """What PACo's job going on run `run_folder` does with it where it inverts it (its curves,
    their soils): holding the run as sigpipe's profile runner does (being_computed), it is no
    computing; None otherwise."""
    job = JOBS.of_run(run_folder.name)
    if job is None or job.done.is_set() or job.profile != run_folder.parent.name:
        return None
    return None if job.kind == "profile" else job.kind


def computed_now(run_folder: Path) -> bool:
    """Whether run `run_folder` is being computed (sigpipe's being_computed), not held so by
    PACo's job inverting it (pacos_inversion)."""
    return being_computed(run_folder) and pacos_inversion(run_folder) is None


def check_not_computed(run_folder: Path) -> None:
    """Raises RunBeingComputed while sigpipe's profile runner computes run `run_folder`
    (being_computed)."""
    if being_computed(run_folder):
        raise RunBeingComputed(run_folder)


_held = threading.local()


@contextmanager
def run_lock(
    run_folder: Path, owner: str, *, shared: bool = False, wait_s: float = 0.0
) -> Generator[None]:
    """Run `run_folder` held for `owner` (who writes, named in RunBusy) while the block writes it:
    exclusively, or `shared` with the other shared writers; a thread holding it already takes it
    again in the hold it has, whatever `shared` asks. Raises RunBusy, naming the exclusive holder,
    when the run stays held otherwise past `wait_s` seconds."""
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
                        f"Run {run_folder.name} is being written by {holder}. Try again when it "
                        "ends."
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
    """`run_folder` held while PAC writes it: shared with PAC's other pages and jobs, the upgrade
    script kept out meanwhile (run_lock). Raises RunBeingComputed at once while sigpipe's profile
    runner computes the run (check_not_computed), RunBusy, naming it, while the upgrade script
    converts it past WAIT_S."""
    check_not_computed(run_folder)
    return run_lock(run_folder, "PAC", shared=True, wait_s=WAIT_S)


def erasing(run_folder: Path) -> AbstractContextManager[None]:
    """`run_folder` held while PAC erases it: exclusively, PAC's other pages and jobs and the
    upgrade script kept out (run_lock). Raises RunBeingComputed at once while sigpipe's profile
    runner computes the run (check_not_computed), RunBusy, naming its holder, while another
    writer holds it past WAIT_S."""
    check_not_computed(run_folder)
    return run_lock(run_folder, "PAC (erasing the run)", wait_s=WAIT_S)
