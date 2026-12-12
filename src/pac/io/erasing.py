"""What the pages erase: a run of the processing folder, a drawing of the modeling folder with
what it made (its line's records, its shots' waves) and the files it keeps, a line a drawing made
(its records and its shots' waves, the drawing kept). Each loses last the file that makes it what
a page lists (a run's manifest, a drawing's own file, a made line's description): an erase that
fails midway (a file another program holds, a permission) leaves it listed, to be erased again."""

import contextlib
import shutil
from pathlib import Path

from sigpipe.applications.line.folder import RUN_LOCK
from sigpipe.applications.line.manifest import MANIFEST_FILE
from sigpipe.applications.line.modeling import DESCRIPTION_FILE

from pac.bookkeeping.locks import erasing
from pac.io.drawings import DRAWING_FILE, RECORDS_FOLDER, WAVEFIELDS_FOLDER
from pac.io.paths import run_path
from pac.io.quality.files import run_manifest


def erase_run(folder: str) -> None:
    """Run `folder` (<profile>/<run_id>) erased, a run PAC reads (run_manifest's errors: none, or
    one from an earlier PAC, converted first), under its lock (erasing's refusals: while it is
    computed, while another program writes it); its lock's file once let go, and its profile's
    folder where it held no other run."""
    run_manifest(folder)
    run_folder = run_path(folder)
    with erasing(run_folder):
        _emptied(run_folder, last=MANIFEST_FILE, kept=RUN_LOCK)
    shutil.rmtree(run_folder)
    with contextlib.suppress(OSError):  # its profile's folder holds other runs
        run_folder.parent.rmdir()


def erase_drawing(folder: Path) -> None:
    """Drawing `folder` erased: what it made and the files it keeps, then the drawing."""
    _emptied(folder, last=DRAWING_FILE)
    folder.rmdir()


def erase_line(folder: Path) -> None:
    """The line made in modeling folder `folder` erased: its shots' waves, then its records (the
    line's description the last to go: line_made), the drawing and the files it keeps staying;
    `folder` too where nothing else is left in it (a line made without a drawing, a library's)."""
    waves = folder / WAVEFIELDS_FOLDER
    if waves.is_dir():
        shutil.rmtree(waves)
    records = folder / RECORDS_FOLDER
    _emptied(records, last=DESCRIPTION_FILE)
    records.rmdir()
    with contextlib.suppress(OSError):  # its drawing and the files it keeps
        folder.rmdir()


def _emptied(folder: Path, last: str, kept: str | None = None) -> None:
    """`folder` emptied but of its entry `kept`, its entry `last` the last to go."""
    for entry in sorted(folder.iterdir(), key=lambda entry: entry.name == last):
        if entry.name == kept:
            continue
        if entry.is_dir() and not entry.is_symlink():
            shutil.rmtree(entry)
        else:
            entry.unlink()
