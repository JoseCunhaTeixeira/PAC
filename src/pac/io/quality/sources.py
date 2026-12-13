"""The shots a window stacks, and every other shot of the line with why the window leaves it out:
left out of every window, failed to preprocess, within the window, too near or too far from its
middle, or left with too few receivers once its bad traces were left out. From the window's
window.json (the records it stacks, as the run built it, and its own shot range where it holds
one) and the run's manifest (its exclusions, and the line's shot range); each place and distance
judged as sigpipe's window_shots judges it, within POSITION_MARGIN_M of another being it."""

import math
from functools import lru_cache
from pathlib import Path

from sigpipe.applications.line.folder import WINDOW_FILE, window_folders
from sigpipe.applications.line.manifest import RunManifest
from sigpipe.objects.acquisition.window import Window
from sigpipe.objects.coordinate import POSITION_MARGIN_M

from pac.io.paths import window_path
from pac.io.quality.files import (
    line_geometry,
    read_window,
    run_manifest,
    shot_distances,
    window_ends,
)
from pac.io.quality.view import number, plural, span
from pac.models.visualization import LineGeometry, Sentence, Shot, WindowSources


def window_sources(folder: str, xmid_m: float) -> WindowSources:
    unit_folder = window_path(folder, xmid_m)
    unit = unit_folder.name
    window = read_window(unit_folder)
    if window is None:
        raise ValueError(f"Run {folder} has no {WINDOW_FILE} for xmid {xmid_m} m.")
    manifest = run_manifest(folder)
    line = line_geometry(manifest)
    first_x_m, last_x_m = window_ends(window, xmid_m, line.receiver_positions_m)
    passive = manifest.profile.kind == "passive"
    shots = () if passive else _shots(manifest, window, line, first_x_m, last_x_m)
    return WindowSources(
        key=unit,
        xmid_m=xmid_m,
        first_x_m=first_x_m,
        last_x_m=last_x_m,
        receiver_count=len(window.receiver_indices),
        passive=passive,
        record_count=len(window.records),
        shots=shots,
        sentences=_sentences(manifest, window, shots),
    )


def _shots(
    manifest: RunManifest,
    window: Window,
    line: LineGeometry,
    first_x_m: float,
    last_x_m: float,
) -> tuple[Shot, ...]:
    near_m, farthest_m = shot_distances(manifest.processing.windowing, window)
    far_m = math.inf if farthest_m is None else farthest_m
    stacked = {name: index for index, name in enumerate(window.records)}
    width = len(window.receiver_indices)
    shots: list[Shot] = []
    for record in manifest.records:
        x_m = line.source_positions_m.get(record.name)
        if x_m is None:
            continue
        distance_m = abs(x_m - window.xmid_m)
        away = f"{number(distance_m, 4)} m from its center"
        if record.name in stacked:
            own = (
                window.receiver_indices_by_record[stacked[record.name]]
                if window.receiver_indices_by_record
                else None
            )
            given = len(own) if own is not None else width
            dropped = sorted(set(window.receiver_indices) - set(own or ()))
            if own is not None and dropped:
                why = (
                    f"used with {given} of the window's {width} receivers, {away}: "
                    + _traces_text(dropped, line)
                )
                shots.append(
                    Shot(name=record.name, x_m=x_m, use="part", why=why, receiver_count=given)
                )
            else:
                why = f"used, {away}"
                shots.append(
                    Shot(name=record.name, x_m=x_m, use="used", why=why, receiver_count=given)
                )
        elif record.name in manifest.exclusions.records:
            shots.append(
                Shot(name=record.name, x_m=x_m, use="excluded", why="left out of every window")
            )
        elif record.status == "failed":
            shots.append(
                Shot(
                    name=record.name,
                    x_m=x_m,
                    use="failed",
                    why=f"failed to preprocess ({record.error or 'no error saved'})",
                )
            )
        elif first_x_m + POSITION_MARGIN_M < x_m < last_x_m - POSITION_MARGIN_M:
            shots.append(Shot(name=record.name, x_m=x_m, use="inside", why="within the window"))
        elif distance_m <= near_m + POSITION_MARGIN_M:
            shots.append(
                Shot(
                    name=record.name,
                    x_m=x_m,
                    use="near",
                    why=f"{away}, too near (within {number(near_m, 4)} m)",
                )
            )
        elif distance_m >= far_m - POSITION_MARGIN_M:
            shots.append(
                Shot(
                    name=record.name,
                    x_m=x_m,
                    use="far",
                    why=f"{away}, too far (beyond {number(far_m, 4)} m)",
                )
            )
        else:
            shots.append(
                Shot(
                    name=record.name,
                    x_m=x_m,
                    use="traces",
                    why=f"{away}, but its left-out traces leave the window too few receivers",
                )
            )
    return tuple(sorted(shots, key=lambda shot: shot.x_m))


def _sentences(
    manifest: RunManifest,
    window: Window,
    shots: tuple[Shot, ...],
) -> tuple[Sentence, ...]:
    if manifest.profile.kind == "passive":
        return (
            Sentence(
                mark="info",
                text="Its dispersion image stacks the cross-correlations of "
                f"{plural(len(window.records), 'record')}.",
            ),
            Sentence(mark="info", text="In a passive profile, every record serves every window."),
        )
    used = [shot for shot in shots if shot.use in ("used", "part")]
    what = "correlation gathers" if manifest.processing.mode == "passive-active" else "images"
    said: list[Sentence] = []
    if used:
        distances_m = [abs(shot.x_m - window.xmid_m) for shot in used]
        left = sum(shot.x_m < window.xmid_m for shot in used)
        sides = (
            ("all on its left" if left else "all on its right")
            if left in (0, len(used))
            else f"{left} on its left, {len(used) - left} on its right"
        )
        said.append(
            Sentence(
                mark="info",
                text=f"Its dispersion image stacks the {what} of {plural(len(used), 'shot')}. "
                f"They lie {span(min(distances_m), max(distances_m), 'm', digits=4)} from its "
                f"center, {sides}.",
            )
        )
    part = [shot for shot in used if shot.use == "part"]
    if part:
        gives = "gives" if len(part) == 1 else "give"
        said.append(
            Sentence(
                mark="info",
                text=f"{plural(len(part), 'shot')} {gives} only some of the window's "
                f"{len(window.receiver_indices)} receivers. Their bad traces are left out.",
            )
        )
    near_m, far_m = shot_distances(manifest.processing.windowing, window)
    reasons = {
        "far": f"farther than {number(far_m, 4)} m" if far_m is not None else "too far",
        "near": f"within {number(near_m, 4)} m",
        "inside": "within the window",
        "excluded": "left out of every window",
        "failed": "failed to preprocess",
        "traces": "left with too few receivers",
    }
    left_out = [
        f"{count} {reason}"
        for use, reason in reasons.items()
        if (count := sum(shot.use == use for shot in shots))
    ]
    if left_out:
        said.append(Sentence(mark="info", text=f"Shots not used: {', '.join(left_out)}."))
    elif not used:
        said.append(Sentence(mark="fail", text="No shot used."))
    return tuple(said)


def _traces_text(dropped: list[int], line: LineGeometry) -> str:
    """The receivers a record's traces were left out at."""
    said = [
        f"{number(line.receiver_positions_m[index], 4)} m"
        if index < len(line.receiver_positions_m)
        else f"#{index}"
        for index in dropped
    ]
    return f"{'its trace' if len(said) == 1 else 'its traces'} at {', '.join(said)} left out"


def stacking_windows(run_folder: Path) -> dict[str, tuple[str, ...]]:
    """The windows that stack each record, by its file name, from their window.json."""
    units = window_folders(run_folder)
    files = [run_folder / unit / WINDOW_FILE for unit in units]
    stamp = max((path.stat().st_mtime_ns for path in files if path.exists()), default=0)
    return _stacking(str(run_folder), stamp)


@lru_cache(maxsize=8)
def _stacking(run_folder: str, stamp: int) -> dict[str, tuple[str, ...]]:
    """The windows of each record, kept while no window.json changes (`stamp`, the latest)."""
    del stamp
    found: dict[str, list[str]] = {}
    for unit in window_folders(Path(run_folder)):
        window = read_window(Path(run_folder) / unit)
        for name in window.records if window is not None else ():
            found.setdefault(name, []).append(unit)
    return {name: tuple(units) for name, units in found.items()}
