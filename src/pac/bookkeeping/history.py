"""A window's history in a run: each stage's results at the top of its folder; the results of the
stage's earlier attempts in attempts/<n>_<stage>/ (an older agent's); and the changes made to
them, a line each in the window's own history.jsonl (`Change`). A stage done again starts the
window's history of it afresh: `forget` sets aside what came before, so that nothing of an older
result is left beside the new one, and nothing is lost; a change sets aside what it replaces
(sigpipe's set_aside).

A window's seismic or petrophysical inversion done again by hand in PAC replaces all it had of it
(`redone`). A curve changed in PAC keeps the window's picks, its history (pac.bookkeeping.origin
tells whose each curve is now), and sets aside what was made of the older curve, which the new one
makes wrong: the seismic inversion that inverted it and, the fundamental mode's, the soil column
(`curve_changed`); once the change is recorded, the profile is saved again (`profile_changed`)."""

import logging
import re
import shutil
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, ValidationError
from sigpipe.applications.profile.folder import STAGE_FILES, ProfileProduct, Stage, replaced_folder
from sigpipe.applications.profile.inversion import load_result
from sigpipe.applications.profile.products import save_profile_figures, save_profile_products
from sigpipe.objects.model import Model
from sigpipe.running.locking import lock_file, unlock_file

from pac.bookkeeping.locks import RunBusy, writing
from pac.io.paths import FileUnreadable

logger = logging.getLogger(__name__)

# The redraws of a profile's figures waiting to start, by run, each with the products it draws: a
# pick made meanwhile joins it (one redraw for them all), and one redraw of a run at a time.
_WAITING: dict[Path, set[type[ProfileProduct]]] = {}
_WAITING_LOCK = threading.Lock()
_DRAWING: dict[Path, threading.Lock] = {}

ATTEMPTS_FOLDER = "attempts"
# A unit's own record of the changes made to its results: one JSON line a change, in its folder.
CHANGES_FILE = "history.jsonl"


# How a change was made: a curve picked with the lasso, a box or automatically (the profile's
# labels: Auto-pick), or deleted; a model inverted; a soil column inverted from it. "tracker", an
# older agent's automatic picks, is read in runs from before, never written.
type Method = Literal["lasso", "box", "auto", "delete", "inversion", "petro", "tracker"]


class Change(Model):
    """One change of a unit's results: when, at which stage and how (its Method), a curve's mode
    (its number), what the method took (`inputs`), what it made (`result`, its summary), where the
    results it replaced were set aside (`aside`, in the unit's folder; None when it replaced none),
    and the later stages whose results, made of the older ones, were set aside with them
    (`later`). Whose a curve is, its origin says (pac.bookkeeping.origin)."""

    version: int = 2
    at: datetime
    stage: Stage
    how: Method
    mode: int | None = Field(default=None, ge=0)
    inputs: dict[str, Any] = Field(default_factory=dict[str, Any])
    result: dict[str, Any] = Field(default_factory=dict[str, Any])
    aside: str | None = None
    later: tuple[Stage, ...] = ()


def record_change(folder: Path, change: Change) -> None:
    """`change` appended to the record of the unit in `folder` (a window's, or a record's)."""
    with (folder / CHANGES_FILE).open("a", encoding="utf-8") as file:
        lock_file(file)
        try:
            file.write(change.model_dump_json() + "\n")
        finally:
            unlock_file(file)


def read_changes(folder: Path) -> tuple[Change, ...]:
    """The changes made to the results of the unit in `folder`, in order; a line that does not
    read (the last, while it is written) skipped."""
    path = folder / CHANGES_FILE
    if not path.exists():
        return ()
    changes: list[Change] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            changes.append(Change.model_validate_json(line))
        except ValidationError:
            continue
    return tuple(changes)


def forget(window: Path, stage: Stage, *, results: bool = True, into: Path | None = None) -> None:
    """Window folder `window`'s history at `stage` forgotten: the results of its earlier attempts
    (attempts/<n>_<stage>/) and with `results` the results at the top of its folder
    (STAGE_FILES) set aside in its replaced/<time>_<stage>/ (`into`: the folder a change set
    aside what it replaced in already). The profile's products made of them are no longer current
    (sigpipe.applications.profile.products saves them again)."""
    archives = window / ATTEMPTS_FOLDER
    aside = into if into is not None else replaced_folder(window, stage)
    attempt = re.compile(rf"\d+_{stage}")
    for archive in sorted(archives.glob(f"*_{stage}")):
        if attempt.fullmatch(archive.name):
            _set_aside(archive, aside / ATTEMPTS_FOLDER / archive.name)
    if results:
        for pattern in STAGE_FILES[stage]:
            for path in sorted(window.glob(pattern)):
                _set_aside(path, aside / path.name)
    if archives.is_dir() and not any(archives.iterdir()):
        archives.rmdir()


def _set_aside(path: Path, target: Path) -> None:
    """`path` moved to `target`, its folders made."""
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(path, target)


def redone(window: Path, stage: Stage, aside: str | None = None) -> None:
    """`window`'s `stage` done again by hand, its new result in place: its earlier attempts at
    it forgotten, their archived results set aside with the results it replaced (`aside`, in the
    window, when it replaced some)."""
    into = window / aside if aside is not None else None
    forget(window, stage, results=False, into=into)


def curve_changed(window: Path, mode: int) -> tuple[Stage, ...]:
    """`window`'s curve of mode `mode` picked again or deleted in PAC (by hand, or by PAC's
    automatic picking): what was made of the older curve forgotten, the seismic inversion that
    inverted that mode and the soil column (made of the fundamental mode); the window's picks kept,
    its history. The stages forgotten; the caller saves the profile once the change is recorded
    (profile_changed)."""
    later: list[Stage] = []
    if _inverted(window, mode):
        forget(window, "inversion")
        later.append("inversion")
    if mode == 0 and _holds(window, "petro_inversion"):
        forget(window, "petro_inversion")
        later.append("petro_inversion")
    return tuple(later)


def profile_changed(run_folder: Path) -> None:
    """Run `run_folder`'s profile saved again where its windows changed (sigpipe's
    save_profile_products), so a page's next read of it is current; its figures drawn from it in a
    thread, the answer not waiting for them, one redraw of the run at a time: a pick made while one
    waits joins it. A window's file from an earlier PAC, which sigpipe does not read, raises
    FileUnreadable; a profile that cannot be saved otherwise is logged: its pages say it is not
    saved."""
    try:
        saved = save_profile_products(run_folder)
    except ValidationError as exc:
        raise FileUnreadable(f"A window's {exc.title} file") from exc
    except Exception:
        logger.exception("Could not save the profile of %s", run_folder)
        return
    if not saved:
        return
    with _WAITING_LOCK:
        if run_folder in _WAITING:
            _WAITING[run_folder].update(saved)
            return
        _WAITING[run_folder] = set(saved)
        drawing = _DRAWING.setdefault(run_folder, threading.Lock())
    # Not a daemon, whichever thread answers the pick (the test client's workers are daemons,
    # uvicorn's are not): PAC's exit waits for the figures being drawn rather than cut them.
    threading.Thread(
        target=_draw,
        args=(run_folder, drawing),
        name=f"profile figures {run_folder.name}",
        daemon=False,
    ).start()


def _draw(run_folder: Path, drawing: threading.Lock) -> None:
    """The figures of the profile's products waiting to be drawn (_WAITING) drawn from them as saved
    (sigpipe's save_profile_figures), once the run's redraw before is done (`drawing`); not while
    another program writes the run: it draws them itself."""
    with drawing:
        with _WAITING_LOCK:
            kinds = tuple(sorted(_WAITING.pop(run_folder), key=lambda kind: kind.__name__))
        try:
            with writing(run_folder):
                save_profile_figures(run_folder, kinds)
        except RunBusy:
            logger.info("The profile's figures of %s left to its writer", run_folder)
        except Exception:
            logger.exception("Could not draw the profile's figures of %s", run_folder)


def _inverted(window: Path, mode: int) -> bool:
    """Whether `window`'s seismic inversion inverted mode `mode`'s curve: the curves its result
    says it inverted hold that mode; an inversion whose result cannot tell, as if it did."""
    if not _holds(window, "inversion"):
        return False
    try:
        result = load_result(window)
    except OSError, ValueError:
        return True
    return result is None or any(curve.mode == mode for curve in result.observed_curves)


def _holds(window: Path, stage: Stage) -> bool:
    """Whether `window` holds a file of `stage` (STAGE_FILES)."""
    return any(next(window.glob(pattern), None) is not None for pattern in STAGE_FILES[stage])
