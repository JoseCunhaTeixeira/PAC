"""Where PAC keeps its data, a folder each: the records of the user's field profiles
(data/records, which PAC only reads), the runs its processing makes (data/processing), the Silex
models a site imports (data/silex_models) and the Modeling page's drawings, each with the records
made from it (data/modeling); or the folders MASW_RECORDS_DIR, MASW_PROCESSING_DIR,
MASW_SILEX_MODELS_DIR and MASW_MODELING_DIR name."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]

# The user's field profiles, a folder each: PAC never writes there.
RECORDS_DIR = Path(os.environ.get("MASW_RECORDS_DIR", PROJECT_ROOT / "data/records"))

# The runs of PAC's processing, by profile (<profile>/<run_id>), and the agent's logs.
PROCESSING_DIR = Path(os.environ.get("MASW_PROCESSING_DIR", PROJECT_ROOT / "data/processing"))

# A folder a model each, named by its card: those the petro page imports, beside the models
# sigpipe bundles.
SILEX_MODELS_DIR = Path(os.environ.get("MASW_SILEX_MODELS_DIR", PROJECT_ROOT / "data/silex_models"))

# The Modeling page's drawings, a folder each holding the records made from it
# (masw.io.drawings), beside the files a drawing begins from.
MODELING_DIR = Path(os.environ.get("MASW_MODELING_DIR", PROJECT_ROOT / "data/modeling"))

# Recorded in a run's manifest with sigpipe's version.
PACKAGES = ("PAC",)


def processing_folder(folder: str) -> Path:
    """Folder `folder` of the processing folder (a run, <profile>/<run_id>, or a folder of the
    older layout); raises ValueError for a path leading out of it."""
    path = PROCESSING_DIR / folder
    if not path.resolve().is_relative_to(PROCESSING_DIR.resolve()):
        raise ValueError(f"Processing folder not found: {folder}")
    return path


class FileUnreadable(ValueError):
    """A run's file that does not read: a run from an earlier PAC, which must be converted.
    `what` names it: the run's manifest, a window's file by its path in the run, or, read saving
    the run's line or measuring the run, by the object it holds."""

    def __init__(self, what: str) -> None:
        super().__init__(
            f"{what} does not read: a run from an earlier PAC, which must be converted"
        )
