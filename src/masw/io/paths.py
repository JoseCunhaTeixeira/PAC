"""Where PAC reads profiles, writes runs, keeps the Silex models a site imports and the Modelling
page's drawings: the project's data/input, data/output, data/silex_models and data/drawings, or
the folders MASW_INPUT_DIR, MASW_OUTPUT_DIR, MASW_SILEX_MODELS_DIR and MASW_DRAWINGS_DIR name."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]

INPUT_DIR = Path(os.environ.get("MASW_INPUT_DIR", PROJECT_ROOT / "data/input"))

OUTPUT_DIR = Path(os.environ.get("MASW_OUTPUT_DIR", PROJECT_ROOT / "data/output"))

# A folder a model each, named by its card: those the petro page imports, beside the models
# sigpipe bundles.
SILEX_MODELS_DIR = Path(os.environ.get("MASW_SILEX_MODELS_DIR", PROJECT_ROOT / "data/silex_models"))

# The Modelling page's drawings, a folder each, beside the files a drawing begins from
# (masw.io.drawings).
DRAWINGS_DIR = Path(os.environ.get("MASW_DRAWINGS_DIR", PROJECT_ROOT / "data/drawings"))

# Recorded in a run's manifest with sigpipe's version.
PACKAGES = ("PAC",)


def output_folder(folder: str) -> Path:
    """Output folder `folder` (a run, <profile>/<run_id>, or a folder of the older layout);
    raises ValueError for a path leading out of the output directory."""
    path = OUTPUT_DIR / folder
    if not path.resolve().is_relative_to(OUTPUT_DIR.resolve()):
        raise ValueError(f"Output folder not found: {folder}")
    return path


class FileUnreadable(ValueError):
    """A run's file that does not read: a run from an earlier PAC, which upgrade_runs.py
    converts. `what` names it: a window's file by its path in the run, or, read saving the
    run's line or measuring the run, by the object it holds."""

    def __init__(self, what: str) -> None:
        super().__init__(
            f"{what} does not read: a run from an earlier PAC, which upgrade_runs.py converts"
        )
