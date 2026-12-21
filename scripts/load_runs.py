"""Whether old runs still load: every run folder (one holding run.json) under some folders, read
with sigpipe's loaders and PAC's, and what fails, by folder.

    UV_NO_SYNC=1 uv run python scripts/load_runs.py ROOT...

prints {folder: "Type: message"} as sorted JSON (a folder's failures joined by "; "). A run's
record is read, then in each of its windows every file the loaders read: the image, the curves
and the changes (PAC's history), the inversion's result, and the petrophysical model, its curve
and its rock physics. A file a window lacks is skipped.
"""

import argparse
import json
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path

from sigpipe.applications.profile.folder import IMAGE_FILE, held_windows, load_image
from sigpipe.applications.profile.inversion import load_result
from sigpipe.applications.profile.manifest import MANIFEST_FILE, RunManifest
from sigpipe.applications.profile.petro import (
    load_modeled_curve,
    load_petro_model,
    load_rock_physics,
)
from sigpipe.applications.profile.picking import load_curves

from pac.bookkeeping.history import read_changes


def _window_loaders(folder: Path) -> list[Callable[[], object]]:
    """Each loader of window folder `folder`'s files, called as its signature asks."""
    loaders: list[Callable[[], object]] = [
        partial(load_curves, folder),
        partial(read_changes, folder),
        partial(load_result, folder),
        partial(load_petro_model, folder),
        partial(load_modeled_curve, folder),
        partial(load_rock_physics, folder),
    ]
    if (folder / IMAGE_FILE).exists():
        loaders.append(partial(load_image, folder))
    return loaders


def load_failures(roots: Sequence[Path]) -> dict[str, str]:
    """Per folder of a run under `roots` (the run's own, or one of its windows'), what failed to
    load, as "Type: message"; folders that load left out."""
    failures: dict[str, list[str]] = {}

    def attempt[T](folder: Path, load: Callable[[], T]) -> T | None:
        try:
            return load()
        except FileNotFoundError:
            return None
        except Exception as error:  # every failure is what this check reports
            failures.setdefault(str(folder), []).append(f"{type(error).__name__}: {error}")
            return None

    for root in roots:
        for run in sorted(manifest.parent for manifest in root.rglob(MANIFEST_FILE)):
            attempt(run, partial(RunManifest.load, run / MANIFEST_FILE))
            # Every window on disk, whatever the manifest says (it may not load, or not list
            # a window a killed run left unfinished).
            for name in held_windows(run):
                for load in _window_loaders(run / name):
                    attempt(run / name, load)
    return {folder: "; ".join(found) for folder, found in sorted(failures.items())}


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("roots", type=Path, nargs="+")
    arguments = parser.parse_args()
    print(json.dumps(load_failures(arguments.roots), indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
