"""The runs of the processing folder: runs (<profile>/<run_id>, newest first), then the folders
of the older layout (a profile's windows straight in <profile>/)."""

import logging

from masw.io.paths import PROCESSING_DIR, processing_folder
from sigpipe.applications.line.folder import list_runs, window_folders, xmid_of

logger = logging.getLogger(__name__)


def get_run_folders() -> list[str]:
    if not PROCESSING_DIR.exists():
        logger.warning(f"PROCESSING_DIR {PROCESSING_DIR} does not exist")
        return []
    older = sorted(
        folder.name
        for folder in PROCESSING_DIR.iterdir()
        if folder.is_dir() and window_folders(folder)
    )
    return [*list_runs(PROCESSING_DIR), *older]


def get_xmid_folders(folder: str) -> list[float]:
    """The window positions of folder `folder` of the processing folder: a run, or a folder of
    the older layout."""
    folder_path = processing_folder(folder)
    if not folder_path.is_dir():
        raise ValueError(f"Processing folder not found: {folder}")
    return [xmid_of(name) for name in window_folders(folder_path)]
