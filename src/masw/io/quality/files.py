"""A run's files as the Quality views read them: its folder and manifest (run.json), the shots
its windows stack, each window's picked fundamental mode and window.json (the records it
stacks), the line's geometry (where every receiver and every shot of the profile lies), and the
line's products as sigpipe saved them."""

from dataclasses import dataclass
from pathlib import Path

from masw.io.paths import FileUnreadable, processing_folder
from sigpipe.applications.line.folder import LineProduct
from sigpipe.applications.line.manifest import RunManifest, WindowOutcome
from sigpipe.applications.line.picking import load_curves
from sigpipe.applications.line.products import load_product
from sigpipe.objects.acquisition.window import Window, Windowing
from sigpipe.objects.dispersion.dispersion import DispersionCurve

MANIFEST_FILE = "run.json"
WINDOW_FILE = "window.json"
NOT_SAVED = "Not saved: the run's Measure saves it."


class NeedsMeasuring(Exception):
    """What a view reads, not saved, that only the run's Measure saves: a line's product not saved
    since the run's windows changed (a run from before its line's products, or one another
    program wrote since), a window's chains or a record's spectra saved before they were. Not a
    ValueError: the API answers it as itself (masw.api.main), not as a run or a unit missing."""

    def __init__(self) -> None:
        super().__init__(NOT_SAVED)


def folder_path(folder: str) -> Path:
    """Folder `folder` of the processing folder; raises ValueError when there is none."""
    path = processing_folder(folder)
    if not path.is_dir():
        raise ValueError(f"Processing folder not found: {folder}")
    return path


def line_product[P: LineProduct](folder: str, kind: type[P]) -> P:
    """Run `folder`'s `kind` as sigpipe saved it (load_product); raises ValueError when there is
    no such run, NeedsMeasuring when its windows changed since."""
    product = load_product(folder_path(folder), kind)
    if product is None:
        raise NeedsMeasuring
    return product


def read_manifest(folder: Path) -> RunManifest | None:
    """The run's manifest; None for a folder of the older layout, which has none; FileUnreadable
    when it does not read (a run from an earlier PAC)."""
    path = folder / MANIFEST_FILE
    if not path.exists():
        return None
    try:
        return RunManifest.load(path)
    except ValueError as exc:
        raise FileUnreadable(f"The run's {MANIFEST_FILE}") from exc


def run_manifest(folder: str) -> RunManifest:
    """Run `folder`'s manifest (read_manifest); ValueError when `folder` is no run: no such
    folder, or one without a manifest."""
    manifest = read_manifest(folder_path(folder))
    if manifest is None:
        raise ValueError(f"Not a run: {folder}")
    return manifest


# The farthest distance older runs recorded for none (an older sigpipe's stand-in).
FORMER_UNBOUNDED_M = 1_000.0


def shot_distances(
    windowing: Windowing, window: Window | WindowOutcome | None = None
) -> tuple[float, float | None]:
    """The distances from a window's middle its shots lie within: the nearest (0 for none), the
    farthest (None for none, as an older run's 1000 m). The window's own range where it holds one
    (a bound of its own, as a workflow sets them window by window; None there: no bound), else
    the line's (`windowing`)."""
    if window is not None and (window.min_distance_m, window.max_distance_m) != (None, None):
        min_distance_m, max_distance_m = window.min_distance_m, window.max_distance_m
    else:
        min_distance_m, max_distance_m = windowing.min_distance_m, windowing.max_distance_m
    farthest_m = (
        None if max_distance_m is None or max_distance_m >= FORMER_UNBOUNDED_M else max_distance_m
    )
    return (0.0 if min_distance_m is None else min_distance_m), farthest_m


def fundamental(window: Path) -> DispersionCurve | None:
    """The window's picked fundamental mode, mode 0 of its wave; None when none is picked."""
    return next((curve for curve in load_curves(window) if curve.mode == 0), None)


def read_window(window: Path) -> Window | None:
    """The records window folder `window` stacks, as the run built it; None without its
    window.json."""
    path = window / WINDOW_FILE
    return Window.load(path) if path.exists() else None


@dataclass(frozen=True)
class Line:
    """The profile's geometry along the line."""

    receiver_positions_m: tuple[float, ...]  # every receiver's x, in order
    # Each record's source x, by file name; none for a passive line.
    source_positions_m: dict[str, float]


def line_geometry(manifest: RunManifest) -> Line:
    """The line of the run's profile, as the run read it (its run.json)."""
    profile = manifest.profile
    return Line(
        receiver_positions_m=tuple(receiver.x_m for receiver in profile.receivers),
        source_positions_m={
            record.name: record.source.x_m
            for record in profile.records
            if record.source is not None
        },
    )
