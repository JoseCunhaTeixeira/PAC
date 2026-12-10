"""The processing folder's runs (<profile>/<run_id>, newest first), its folders of an earlier
PAC's layout (a profile's windows straight in <profile>/, without run.json: listed to be
converted, read by nothing), and a run's windows that finished by their middle."""

import logging

from pac.io.paths import PROCESSING_DIR
from pac.io.quality.files import run_windows
from sigpipe.applications.line.folder import list_runs, window_folders, xmid_of

logger = logging.getLogger(__name__)


def run_folders() -> list[str]:
    """The processing folder's runs, newest first (sigpipe's list_runs)."""
    if not PROCESSING_DIR.exists():
        logger.warning(f"PROCESSING_DIR {PROCESSING_DIR} does not exist")
        return []
    return list_runs(PROCESSING_DIR)


def older_folders() -> list[str]:
    """The processing folder's folders of an earlier PAC's layout, by name: a profile's windows
    straight in its folder, without run.json."""
    if not PROCESSING_DIR.exists():
        return []
    return sorted(
        folder.name
        for folder in PROCESSING_DIR.iterdir()
        if folder.is_dir() and window_folders(folder)
    )


def window_positions_m(folder: str) -> list[float]:
    """The middles of run `folder`'s windows that finished (run_windows), in order (run_path's
    errors when it is none)."""
    return [xmid_of(name) for name in run_windows(folder)]
