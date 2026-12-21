"""Where PAC keeps its data, a folder each: the records of the user's field profiles
(data/records, which PAC only reads), the runs its processing makes (data/processing), the Silex
models a site imports (data/silex_models), the Modeling app's drawings, each with the records
modeled from it (data/modeling), and the agent's settings (data/settings); or the folders
PAC_RECORDS_DIR, PAC_PROCESSING_DIR, PAC_SILEX_MODELS_DIR, PAC_MODELING_DIR and PAC_SETTINGS_DIR
name. A folder's variable under its name of before (RENAMED_VARIABLES) stops PAC at its start."""

import os
from pathlib import Path

from sigpipe.applications.profile.folder import (
    XMID_MARGIN_M,
    being_computed,
    held_windows,
    window_folders,
    xmid_of,
)
from sigpipe.applications.profile.manifest import MANIFEST_FILE

from pac.bookkeeping.locks import RunBeingComputed

# The folders' variables PAC read before it was named PAC alone (2026-12-09), each by its name
# since: one still set (an older docker compose file's) would leave PAC on folders it was not
# given.
RENAMED_VARIABLES = {
    "MASW_RECORDS_DIR": "PAC_RECORDS_DIR",
    "MASW_PROCESSING_DIR": "PAC_PROCESSING_DIR",
    "MASW_SILEX_MODELS_DIR": "PAC_SILEX_MODELS_DIR",
    "MASW_MODELING_DIR": "PAC_MODELING_DIR",
}


class RenamedVariable(RuntimeError):
    """A folder's variable set under its name of before (RENAMED_VARIABLES): PAC does not
    start."""


if renamed := [name for name in RENAMED_VARIABLES if name in os.environ]:
    raise RenamedVariable(
        "PAC does not start. "
        + ", ".join(f"{name} is now {RENAMED_VARIABLES[name]}" for name in renamed)
        + (
            ". Rename them where they are set (a docker compose file or the environment). Then "
            "start PAC again."
        )
    )

PROJECT_ROOT = Path(__file__).resolve().parents[3]

# The user's field profiles, a folder each: PAC never writes there.
RECORDS_DIR = Path(os.environ.get("PAC_RECORDS_DIR", PROJECT_ROOT / "data/records"))

# The runs of PAC's processing, by profile (<profile>/<run_id>).
PROCESSING_DIR = Path(os.environ.get("PAC_PROCESSING_DIR", PROJECT_ROOT / "data/processing"))

# The agent's settings (pac.agent_settings) and its conversations (pac.agent), its owner's alone.
SETTINGS_DIR = Path(os.environ.get("PAC_SETTINGS_DIR", PROJECT_ROOT / "data/settings"))

# A folder a model each, named by its card: those the petro page imports, beside the models
# sigpipe bundles.
SILEX_MODELS_DIR = Path(os.environ.get("PAC_SILEX_MODELS_DIR", PROJECT_ROOT / "data/silex_models"))

# The Modeling app's drawings, a folder each holding the records modeled from it
# (pac.io.drawings), beside the files a drawing begins from.
MODELING_DIR = Path(os.environ.get("PAC_MODELING_DIR", PROJECT_ROOT / "data/modeling"))

# Recorded in a run's manifest with sigpipe's version.
PACKAGES = ("PAC",)


class FileUnreadable(Exception):
    """A run's file that does not read: a run from an earlier PAC, which must be converted.
    `what` names it: the run's manifest (or its folder of an earlier PAC's layout, its windows
    without one), a window's file by its path in the run, or, read saving the run's profile or
    measuring the run, by the object it holds. Not a ValueError: the API answers it as itself, a
    409 (pac.api.main), not as a run or a unit missing."""

    def __init__(self, what: str) -> None:
        super().__init__(
            f"{what} cannot be read. This run is from an earlier PAC and must be converted."
        )


def run_path(folder: str) -> Path:
    """Run `folder` (<profile>/<run_id>) of the processing folder, one being computed too (read as
    it grows: its windows that finished, as its run.json lists them). Raises ValueError when it is
    none (no such folder, a path leading out of the processing folder, a folder holding no run),
    RunBeingComputed while sigpipe's profile runner starts it (being_computed: its run.json not yet
    written), FileUnreadable for a folder of an earlier PAC's layout (a profile's windows without
    run.json), which must be converted."""
    path = PROCESSING_DIR / folder
    if not path.resolve().is_relative_to(PROCESSING_DIR.resolve()) or not path.is_dir():
        raise ValueError(f"No such run: {folder}.")
    if not (path / MANIFEST_FILE).is_file():
        if being_computed(path):
            raise RunBeingComputed(path)
        if held_windows(path):
            raise FileUnreadable(f"The run's {MANIFEST_FILE}")
        raise ValueError(f"No such run: {folder}.")
    return path


def window_path(folder: str, xmid_m: float) -> Path:
    """The window of run `folder` (run_path's errors when it is none) whose middle lies within
    sigpipe's XMID_MARGIN_M of `xmid_m`; raises ValueError when it has none."""
    run_folder = run_path(folder)
    for name in window_folders(run_folder):
        if abs(xmid_of(name) - xmid_m) <= XMID_MARGIN_M:
            return run_folder / name
    raise ValueError(f"Run {folder} has no window at {xmid_m:g} m.")
