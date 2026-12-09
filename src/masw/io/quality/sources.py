"""The shots a window stacks, and every other shot of the line with why the window leaves it out:
left out of every window, failed to preprocess, within the window, too near or too far from its
middle, or left with too few receivers once its bad traces were left out. From the window's
window.json (the records it stacks, as the run built it, and its own shot range where it holds
one) and the run's manifest (its exclusions, and the line's shot range)."""

import math
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from masw.io.quality.files import (
    WINDOW_FILE,
    Line,
    folder_path,
    line_geometry,
    read_manifest,
    read_window,
    shot_distances,
)
from masw.io.quality.view import Sentence, number, plural, span
from sigpipe.applications.line.folder import window_folders
from sigpipe.applications.line.manifest import RunManifest
from sigpipe.objects.acquisition.window import Window

# How a window uses a shot: stacks it (with all its receivers, or with some left out), or not,
# and why.
type Use = Literal["used", "part", "excluded", "failed", "inside", "near", "far", "traces"]


class Shot(BaseModel):
    """A shot of the line, as the selected window uses it."""

    model_config = ConfigDict(frozen=True)

    name: str  # its record's file name
    x_m: float
    use: Use
    why: str
    receivers: int | None = None  # of the window's receivers, those it gives: when stacked


class WindowSources(BaseModel):
    """What the window's image stacks."""

    model_config = ConfigDict(frozen=True)

    key: str
    xmid_m: float
    first_x_m: float  # its first and last receivers
    last_x_m: float
    receivers: int
    passive: bool  # every record serves every window: no shot to choose
    stacked: int  # the records it stacks
    shots: tuple[Shot, ...]  # every shot of the line, by position
    sentences: tuple[Sentence, ...]


def window_sources(folder: str, xmid_m: float) -> WindowSources:
    run_folder = folder_path(folder)
    unit = f"xmid_{xmid_m:.2f}"
    window = read_window(run_folder / unit)
    manifest = read_manifest(run_folder)
    if window is None or manifest is None:
        raise ValueError(f"No window.json or run.json for folder={folder}, xmid={xmid_m}")
    line = line_geometry(manifest)
    receiver_positions_m = [
        line.receiver_positions_m[index]
        for index in window.receiver_indices
        if index < len(line.receiver_positions_m)
    ]
    first_x_m, last_x_m = (
        (min(receiver_positions_m), max(receiver_positions_m))
        if receiver_positions_m
        else (xmid_m, xmid_m)
    )
    passive = manifest.profile.kind == "passive"
    shots = () if passive else _shots(manifest, window, line, first_x_m, last_x_m)
    return WindowSources(
        key=unit,
        xmid_m=xmid_m,
        first_x_m=first_x_m,
        last_x_m=last_x_m,
        receivers=len(window.receiver_indices),
        passive=passive,
        stacked=len(window.records),
        shots=shots,
        sentences=_sentences(manifest, window, shots),
    )


def _shots(
    manifest: RunManifest,
    window: Window,
    line: Line,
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
        away = f"{number(distance_m, 4)} m from its middle"
        if record.name in stacked:
            own = (
                window.receiver_indices_by_record[stacked[record.name]]
                if window.receiver_indices_by_record
                else None
            )
            given = len(own) if own is not None else width
            dropped = sorted(set(window.receiver_indices) - set(own or ()))
            if own is not None and dropped:
                why = f"used with {given} of its {width} receivers, {away}: " + _traces_text(
                    dropped, line
                )
                shots.append(Shot(name=record.name, x_m=x_m, use="part", why=why, receivers=given))
            else:
                why = f"used, {away}"
                shots.append(Shot(name=record.name, x_m=x_m, use="used", why=why, receivers=given))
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
        elif first_x_m < x_m < last_x_m:
            shots.append(Shot(name=record.name, x_m=x_m, use="inside", why="within the window"))
        elif distance_m <= near_m:
            shots.append(
                Shot(
                    name=record.name,
                    x_m=x_m,
                    use="near",
                    why=f"{away}: within the {number(near_m, 4)} m kept clear",
                )
            )
        elif distance_m >= far_m:
            shots.append(
                Shot(
                    name=record.name,
                    x_m=x_m,
                    use="far",
                    why=f"{away}: beyond the farthest shot used, {number(far_m, 4)} m",
                )
            )
        else:
            shots.append(
                Shot(
                    name=record.name,
                    x_m=x_m,
                    use="traces",
                    why=f"{away}, but its traces left out leave the window too few receivers",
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
            Sentence(mark="info", text="On a passive line, every record serves every window."),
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
                text=f"Its dispersion image stacks the {what} of {plural(len(used), 'shot')}, "
                f"{span(min(distances_m), max(distances_m), 'm', digits=4)} from its middle, {sides}.",
            )
        )
    part = [shot for shot in used if shot.use == "part"]
    if part:
        gives = "gives" if len(part) == 1 else "give"
        said.append(
            Sentence(
                mark="info",
                text=f"{plural(len(part), 'shot')} {gives} only some of its "
                f"{len(window.receiver_indices)} receivers: their bad traces left out.",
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


def _traces_text(dropped: list[int], line: Line) -> str:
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
