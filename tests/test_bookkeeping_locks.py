"""The run's lock between programs (masw.bookkeeping.locks): the upgrade script, its exclusive
holder, alone; PAC's pages and jobs, its shared holders, among themselves."""

import threading
from collections.abc import Callable
from pathlib import Path

from masw.bookkeeping.locks import RunBusy, run_lock


def _in_thread(work: Callable[[], object]) -> BaseException | None:
    """What `work` raised in another thread (another writer), or None."""
    raised: list[BaseException] = []

    def run() -> None:
        try:
            work()
        except BaseException as error:
            raised.append(error)

    thread = threading.Thread(target=run)
    thread.start()
    thread.join(timeout=30)
    return raised[0] if raised else None


def _hold(run: Path, owner: str, shared: bool, wait_s: float = 0.0) -> Callable[[], None]:
    def hold() -> None:
        with run_lock(run, owner, shared=shared, wait_s=wait_s):
            pass

    return hold


def test_one_writer_holds_a_run_exclusively(tmp_path: Path) -> None:
    with run_lock(tmp_path, "upgrade_runs.py"):
        refused = _in_thread(_hold(tmp_path, "PAC", shared=True))
        other = _in_thread(_hold(tmp_path, "upgrade_runs.py", shared=False))
        # The same thread takes it again freely: the script holding a run it converts.
        with run_lock(tmp_path, "upgrade_runs.py"):
            pass

    assert isinstance(refused, RunBusy) and isinstance(other, RunBusy)
    assert str(refused) == (
        f"Run {tmp_path.name} is being written by upgrade_runs.py: try again when it ends."
    )
    # Released: free again, the holder's name gone.
    assert _in_thread(_hold(tmp_path, "PAC", shared=True)) is None
    assert (tmp_path / ".run.lock").read_text(encoding="utf-8") == ""


def test_shared_writers_share_a_run_and_keep_an_exclusive_one_out(tmp_path: Path) -> None:
    with run_lock(tmp_path, "PAC", shared=True):
        assert _in_thread(_hold(tmp_path, "PAC", shared=True)) is None
        refused = _in_thread(_hold(tmp_path, "upgrade_runs.py", shared=False))

    assert isinstance(refused, RunBusy)
    # Shared writers leave no name: the one refused is told of another writer.
    assert "being written by another writer" in str(refused)


def test_a_writer_waits_for_the_run_up_to_its_limit(tmp_path: Path) -> None:
    held, release = threading.Event(), threading.Event()

    def holder() -> None:
        with run_lock(tmp_path, "PAC", shared=True):
            held.set()
            release.wait(timeout=10)

    thread = threading.Thread(target=holder)
    thread.start()
    assert held.wait(timeout=10)
    threading.Timer(0.3, release.set).start()

    # Released within the wait: taken.
    assert _in_thread(_hold(tmp_path, "upgrade_runs.py", shared=False, wait_s=5)) is None
    thread.join(timeout=10)
