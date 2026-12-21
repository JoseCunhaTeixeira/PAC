"""The shots a window stacks, and every other shot of the profile with why the window leaves it out:
left out of every window, failed to preprocess, within the window, too near or too far from its
middle, or left with too few receivers once its bad traces were left out. From the window's
window.json (the records it stacks, as the run built it, and its own shot range where it holds
one) and the run's manifest (its exclusions, and the profile's shot range); each place and distance
judged as sigpipe's window_shots judges it, within POSITION_MARGIN_M of another being it."""

import math
from functools import lru_cache
from pathlib import Path

from sigpipe.applications.profile.folder import WINDOW_FILE, window_folders
from sigpipe.applications.profile.manifest import RunManifest
from sigpipe.objects.acquisition.window import Window
from sigpipe.objects.coordinate import POSITION_MARGIN_M

from pac.io.paths import window_path
from pac.io.quality.files import (
    profile_geometry,
    read_window,
    run_manifest,
    shot_distances,
    window_ends,
)
from pac.io.quality.view import number, plural, span
from pac.models.visualization import Fact, ProfileGeometry, Shot, WindowSources

# Why a record is refused: PAC refuses none, a workflow's cleaning does (PACo's), leaving it out of
# every window; said so everywhere (its badge, its card, its shot on the profile, the run's tile).
CLEANED_OUT = "Refused by the cleaning"


def window_sources(folder: str, xmid_m: float) -> WindowSources:
    unit_folder = window_path(folder, xmid_m)
    unit = unit_folder.name
    window = read_window(unit_folder)
    if window is None:
        raise ValueError(f"Run {folder} has no {WINDOW_FILE} for xmid {xmid_m} m.")
    manifest = run_manifest(folder)
    geometry = profile_geometry(manifest)
    first_x_m, last_x_m = window_ends(window, xmid_m, geometry.receiver_positions_m)
    passive = manifest.profile.kind == "passive"
    shots = () if passive else _shots(manifest, window, geometry, first_x_m, last_x_m)
    return WindowSources(
        key=unit,
        xmid_m=xmid_m,
        first_x_m=first_x_m,
        last_x_m=last_x_m,
        receiver_count=len(window.receiver_indices),
        passive=passive,
        record_count=len(window.records),
        shots=shots,
        facts=_facts(manifest, window, shots),
    )


def _shots(
    manifest: RunManifest,
    window: Window,
    geometry: ProfileGeometry,
    first_x_m: float,
    last_x_m: float,
) -> tuple[Shot, ...]:
    near_m, farthest_m = shot_distances(manifest.processing.windowing, window)
    far_m = math.inf if farthest_m is None else farthest_m
    stacked = {name: index for index, name in enumerate(window.records)}
    width = len(window.receiver_indices)
    shots: list[Shot] = []
    for record in manifest.records:
        x_m = geometry.source_positions_m.get(record.name)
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
                    + _traces_text(dropped, geometry)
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
            shots.append(Shot(name=record.name, x_m=x_m, use="excluded", why=CLEANED_OUT.lower()))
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


def _facts(
    manifest: RunManifest,
    window: Window,
    shots: tuple[Shot, ...],
) -> tuple[Fact, ...]:
    """What the window's image stacks, its card's table of its shots: how many, where they lie,
    those with bad traces left out and, for each reason, how many it leaves out; in a passive
    profile, its records (every record serves every window)."""
    if manifest.profile.kind == "passive":
        every = "In a passive profile, every record serves every window"
        stacked = plural(len(window.records), "record")
        return (Fact(label="Stacked", value=stacked, of="records", tip=every),)
    used = [shot for shot in shots if shot.use in ("used", "part")]
    facts = [Fact(label="Stacked", value=plural(len(used), "shot") if used else "none", of="shots")]
    if used:
        distances_m = [abs(shot.x_m - window.xmid_m) for shot in used]
        left = sum(shot.x_m < window.xmid_m for shot in used)
        facts += [
            Fact(
                label="From its center",
                value=span(min(distances_m), max(distances_m), "m", digits=4),
                of="shots",
            ),
            Fact(label="On its left", value=str(left), of="shots"),
            Fact(label="On its right", value=str(len(used) - left), of="shots"),
        ]
    if part := [shot for shot in used if shot.use == "part"]:
        facts.append(
            Fact(label="With bad traces left out", value=plural(len(part), "shot"), of="shots")
        )
    near_m, far_m = shot_distances(manifest.processing.windowing, window)
    reasons = {
        "far": f"farther than {number(far_m, 4)} m" if far_m is not None else "too far",
        "near": f"within {number(near_m, 4)} m",
        "inside": "within the window",
        "excluded": CLEANED_OUT.lower(),
        "failed": "failed to preprocess",
        "traces": "left with too few receivers",
    }
    facts += [
        Fact(label=f"Not used: {reason}", value=plural(count, "shot"), of="shots")
        for use, reason in reasons.items()
        if (count := sum(shot.use == use for shot in shots))
    ]
    return tuple(facts)


def _traces_text(dropped: list[int], geometry: ProfileGeometry) -> str:
    """The receivers a record's traces were left out at."""
    said = [
        f"{number(geometry.receiver_positions_m[index], 4)} m"
        if index < len(geometry.receiver_positions_m)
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
