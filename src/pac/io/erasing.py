"""What the pages erase: a run of the processing folder, a drawing of the modeling folder with
what it made (its line's records, its shots' waves) and the files it keeps. Each loses last the
file that makes it what a page lists (a run's manifest, a drawing's own file): an erase that fails
midway (a file another program holds, a permission) leaves it listed, to be erased again."""

import contextlib
import shutil
from pathlib import Path

from sigpipe.applications.line.folder import RUN_LOCK
from sigpipe.applications.line.manifest import MANIFEST_FILE

from pac.bookkeeping.locks import erasing
from pac.io.drawings import DRAWING_FILE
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


def _emptied(folder: Path, last: str, kept: str | None = None) -> None:
    """`folder` emptied but of its entry `kept`, its entry `last` the last to go."""
    for entry in sorted(folder.iterdir(), key=lambda entry: entry.name == last):
        if entry.name == kept:
            continue
        if entry.is_dir() and not entry.is_symlink():
            shutil.rmtree(entry)
        else:
            entry.unlink()
