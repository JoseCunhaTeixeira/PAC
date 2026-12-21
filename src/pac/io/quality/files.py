"""A run's files as the Quality views read them: its manifest (run.json) and the windows it lists
as finished, the shots its windows stack, each window's picked fundamental mode and window.json
(the records it stacks, its receivers), the profile's geometry (where every receiver and every shot
of the profile lies), the profile's products as sigpipe saved them, and PACo's record of the run."""

import logging
from pathlib import Path

from paco.assistant.record import AssistantRun, read_assistant_record
from sigpipe.applications.profile.folder import WINDOW_FILE, ProfileProduct
from sigpipe.applications.profile.manifest import MANIFEST_FILE, RunManifest, WindowOutcome
from sigpipe.applications.profile.picking import load_curves
from sigpipe.applications.profile.products import load_product
from sigpipe.objects.acquisition.window import Window, Windowing
from sigpipe.objects.dispersion.dispersion import DispersionCurve

from pac.io.paths import FileUnreadable, run_path
from pac.models.visualization import ProfileGeometry

logger = logging.getLogger(__name__)

NOT_SAVED = "Not saved yet. Measure the run to save it."


def paco_record(run_folder: Path) -> AssistantRun | None:
    """PACo's record of the run in `run_folder` (read_assistant_record); None where PACo did not
    compute it, or where its record does not read (fields another PACo wrote): the run shown
    without PACo's part, logged."""
    try:
        return read_assistant_record(run_folder)
    except ValueError:  # pydantic's ValidationError among them
        logger.warning("PACo's record of %s does not read", run_folder, exc_info=True)
        return None


class NeedsMeasuring(Exception):
    """What a view reads, not saved, that only the run's Measure saves: a profile's product not
    saved since the run's windows changed (a run from before its profile's products, or one another
    program wrote since), a window's chains or a record's spectra saved before they were. Not a
    ValueError: the API answers it as itself (pac.api.main), not as a run or a unit missing."""

    def __init__(self) -> None:
        super().__init__(NOT_SAVED)


def profile_product[P: ProfileProduct](folder: str, kind: type[P]) -> P:
    """Run `folder`'s `kind` as sigpipe saved it (load_product); raises ValueError when there is
    no such run, NeedsMeasuring when its windows changed since."""
    product = load_product(run_path(folder), kind)
    if product is None:
        raise NeedsMeasuring
    return product


def run_manifest(folder: str) -> RunManifest:
    """Run `folder`'s manifest (run_path's errors when it is none); FileUnreadable when it does
    not read (a run from an earlier PAC)."""
    path = run_path(folder) / MANIFEST_FILE
    try:
        return RunManifest.load(path)
    except ValueError as exc:
        raise FileUnreadable(f"The run's {MANIFEST_FILE}") from exc


def run_windows(folder: str) -> list[str]:
    """Run `folder`'s windows that finished, by their middle (run_manifest's errors): those its
    run.json lists, sigpipe's profile runner listing each as it finishes (one it computes, or one a
    run whose process was killed left unfinished, is not read)."""
    return [window.folder for window in run_manifest(folder).windows]


def shot_distances(
    windowing: Windowing, window: Window | WindowOutcome | None = None
) -> tuple[float, float | None]:
    """The distances from a window's middle its shots lie within: the nearest (0 for none), the
    farthest (None for none). The window's own range where it holds one (a bound of its own, as
    PACo's old workflow set them window by window; None there: no bound), else the profile's
    (`windowing`)."""
    if window is not None and (window.min_distance_m, window.max_distance_m) != (None, None):
        min_distance_m, max_distance_m = window.min_distance_m, window.max_distance_m
    else:
        min_distance_m, max_distance_m = windowing.min_distance_m, windowing.max_distance_m
    return (0.0 if min_distance_m is None else min_distance_m), max_distance_m


def fundamental(window: Path) -> DispersionCurve | None:
    """The window's picked fundamental mode, mode 0 of its wave; None when none is picked."""
    return next((curve for curve in load_curves(window) if curve.mode == 0), None)


def read_window(window: Path) -> Window | None:
    """The records window folder `window` stacks, as the run built it; None without its
    window.json."""
    path = window / WINDOW_FILE
    return Window.load(path) if path.exists() else None


def window_ends(
    window: Window | None, xmid_m: float, receiver_positions_m: tuple[float, ...]
) -> tuple[float, float]:
    """The x of the first and last receivers of `window` (its window.json, read_window), among
    the profile's `receiver_positions_m`; its middle `xmid_m` for both without one (a window that
    failed before it was built)."""
    positions_m = [
        receiver_positions_m[index]
        for index in (window.receiver_indices if window is not None else ())
        if index < len(receiver_positions_m)
    ]
    return (min(positions_m), max(positions_m)) if positions_m else (xmid_m, xmid_m)


def profile_geometry(manifest: RunManifest) -> ProfileGeometry:
    """The profile of the run's profile, as the run read it (its run.json)."""
    profile = manifest.profile
    return ProfileGeometry(
        receiver_positions_m=tuple(receiver.x_m for receiver in profile.receivers),
        source_positions_m={
            record.name: record.source.x_m
            for record in profile.records
            if record.source is not None
        },
    )
