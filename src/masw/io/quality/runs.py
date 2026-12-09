"""The runs Visualization offers, and each run's card: the settings its windows were built and
imaged with, each with where it comes from (the preset's default, else the run's maker: the user,
or PACo's workflow in a run it made), how far each stage went, its units saved without their
report, and the line's geometry for the profile plot: every receiver, every shot, every window's
receivers."""

import math
from collections import Counter
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from masw.bookkeeping.origin import PICKED, Origin, agent_picks, pick_origin
from masw.io.folders import get_run_folders
from masw.io.paths import FileUnreadable
from masw.io.profiles import ProfileRecords, records_by_profile
from masw.io.quality.files import folder_path, line_geometry, read_manifest, shot_distances
from masw.io.quality.settings import STAGES, shots_used, stage_step, step_words
from masw.io.quality.view import SetBy, Setting, plural, receivers
from masw.presets import preset
from sigpipe.applications.line.folder import LineProduct, window_folders, xmid_of
from sigpipe.applications.line.inversion import (
    InversionComparisons,
    InversionSection,
    is_inverted,
)
from sigpipe.applications.line.manifest import RunManifest
from sigpipe.applications.line.measuring import unmeasured
from sigpipe.applications.line.petro import MODEL_FILE, PetroComparison, PetroSections
from sigpipe.applications.line.picking import CURVES_FILE, PseudoSections, load_curves
from sigpipe.applications.line.products import unsaved
from sigpipe.objects.dispersion.dispersion import WaveType, mode_name
from sigpipe.pipelines.step import Step

type StageKey = Literal["records", "dispersion", "inversion", "petro"]

DEFAULT = "the preset's default"
PAC = "set by the user"
WORKFLOW = "set by the workflow"
# The workflow's package, as a run it made records it among its versions (PACo's PACKAGES).
WORKFLOW_PACKAGE = "paco"
ALL_RECORDS = "every record, none left out"


class RunEntry(BaseModel):
    """A run in the selector."""

    model_config = ConfigDict(frozen=True)

    folder: str
    run_id: str | None  # None: a folder of the older layout
    started_at: datetime | None
    mode: str | None
    windows: int
    window_receiver_count: int | None = None  # receivers per window; None: not said (older layout)
    # A run from an earlier PAC, whose manifest does not read: its card says so until it is
    # converted.
    to_convert: bool = False


class ProfileRuns(BaseModel):
    """A profile, and its runs, newest first."""

    model_config = ConfigDict(frozen=True)

    profile: str
    records: ProfileRecords | None  # its profile's records (records_by_profile); None: gone
    runs: tuple[RunEntry, ...]


class StageCount(BaseModel):
    """How far a run went at one stage: the records it used, the windows picked, inverted."""

    model_config = ConfigDict(frozen=True)

    key: StageKey
    done: int
    total: int


class LineWindow(BaseModel):
    """A window along the line: its middle, and its first and last receivers."""

    model_config = ConfigDict(frozen=True)

    key: str  # its folder, xmid_<x>
    xmid_m: float
    first_x_m: float
    last_x_m: float


# The line's products in words, as the run's card names those not saved.
PRODUCT_NAMES: dict[type[LineProduct], str] = {
    PseudoSections: "pseudo-sections",
    InversionSection: "velocity section",
    InversionComparisons: "picked against modeled curves",
    PetroSections: "soil sections",
    PetroComparison: "soil columns' fit",
}


class RunCard(BaseModel):
    """What the page says of a run above its stages, and draws the profile from."""

    model_config = ConfigDict(frozen=True)

    folder: str
    profile: str
    run_id: str | None
    mode: str | None
    started_at: datetime | None
    finished_at: datetime | None
    records: ProfileRecords | None  # the profile's records, shown; None: gone
    settings: tuple[Setting, ...]
    stages: tuple[StageCount, ...]
    # Its units saved without their report (a run from before its units' reports), and the
    # line's products not saved since its windows changed (PRODUCT_NAMES): the Measure job saves
    # them.
    unmeasured: int
    unsaved: tuple[str, ...]
    receiver_positions_m: tuple[float, ...]  # every receiver's x
    # Each record's shot x, by file name; none on a passive line.
    source_positions_m: dict[str, float]
    windows: tuple[LineWindow, ...]
    # The shots every window stacks: from, to this far from its middle (to None: any distance);
    # None on a passive line, or where they differ by window.
    reach_m: tuple[float, float | None] | None


def list_runs() -> tuple[ProfileRuns, ...]:
    """Every profile with its runs, newest first: the processing folder's runs, its folders of
    the older layout under their own name, and the profiles without a run (field and synthetic
    ones: their records alone)."""
    found: dict[str, list[RunEntry]] = {}
    for folder in get_run_folders():
        try:
            path = folder_path(folder)
        except ValueError:  # a link leading out of the processing folder
            continue
        try:
            manifest = read_manifest(path)
        except FileUnreadable:  # an earlier PAC's: listed under the profile its folder names
            found.setdefault(folder.partition("/")[0], []).append(
                RunEntry(
                    folder=folder,
                    run_id=path.name,
                    started_at=None,
                    mode=None,
                    windows=len(window_folders(path)),
                    to_convert=True,
                )
            )
            continue
        profile = manifest.profile.name if manifest is not None else folder
        found.setdefault(profile, []).append(_entry(folder, path, manifest))
    records = records_by_profile()
    return tuple(
        ProfileRuns(profile=name, records=records.get(name), runs=tuple(found.get(name, ())))
        for name in sorted(records.keys() | found.keys())
    )


def run_card(folder: str) -> RunCard:
    run_folder = folder_path(folder)
    manifest = read_manifest(run_folder)
    if manifest is None:
        return _older_card(folder, run_folder)
    line = line_geometry(manifest)
    stages = _stages(run_folder, manifest)
    settings = (
        *processing_settings(manifest),
        _curves(run_folder, stages, _higher_modes(run_folder, manifest)),
        _profiles(stages),
    )
    return RunCard(
        folder=folder,
        profile=manifest.profile.name,
        run_id=manifest.run_id,
        mode=manifest.processing.mode,
        started_at=manifest.started_at,
        finished_at=manifest.finished_at,
        records=records_by_profile().get(manifest.profile.name),
        settings=settings,
        stages=stages,
        unmeasured=len(unmeasured(run_folder)),
        unsaved=tuple(PRODUCT_NAMES[kind] for kind in unsaved(run_folder)),
        receiver_positions_m=line.receiver_positions_m,
        source_positions_m=line.source_positions_m,
        windows=_windows(manifest, line.receiver_positions_m),
        reach_m=_reach_m(manifest) if line.source_positions_m else None,
    )


def processing_settings(manifest: RunManifest) -> tuple[Setting, ...]:
    """The run's settings in plain words, in the order its records went through them, each with
    where it comes from: its windows, the records used, the shots the windows stack, then each
    stage of its steps in its order (PAC's pages'); a stage its mode's preset leaves out and the
    run too is not said."""
    processing = manifest.processing
    default = preset(processing.mode)
    ran = (processing.records, processing.windows)
    preset_steps = (default.records, default.windows)

    maker = _maker(manifest)

    def origin(same: bool) -> tuple[SetBy, str]:
        """Who set a setting: the preset, when the run's is the preset's, else the run's maker."""
        return ("default", DEFAULT) if same else maker

    def windowing_origin(*keys: str) -> tuple[SetBy, str]:
        """Who set the windowing's `keys`: as the preset's, each as it is there (a bound it
        leaves out, None, is none: not one the data give)."""
        return origin(
            all(
                _equal(getattr(processing.windowing, key), getattr(default.windowing, key))
                for key in keys
            )
        )

    receiver_spacing_m = manifest.profile.receiver_spacing_m
    receiver_count = processing.windowing.receiver_count
    receiver_step = processing.windowing.receiver_step
    sized = windowing_origin("receiver_count")
    stepped = windowing_origin("receiver_step")
    missing = manifest.position_count - len(manifest.windows)
    reasons = [sized[1]]
    if stepped[1] != DEFAULT:
        reasons.append(
            f"one every {receivers(receiver_step, receiver_spacing_m, length=False)}: {stepped[1]}"
        )
    if missing > 0:
        reasons.append(f"{plural(missing, 'position')} without a shot to stack")
    settings = [
        Setting(
            key="windows",
            label="Windows",
            value=receivers(receiver_count, receiver_spacing_m),
            details=(
                f"every {receivers(receiver_step, receiver_spacing_m, length=False)}",
                plural(len(manifest.windows), "window"),
            ),
            why="; ".join(reasons),
            origin=stepped[0] if sized[0] == "default" else sized[0],
        ),
        _records(manifest),
    ]
    if manifest.profile.kind == "active":
        settings.append(
            _reach(manifest, windowing_origin("min_distance_m", "max_distance_m"), maker)
        )
    for key in STAGES:
        step, preset_step = stage_step(ran, key), stage_step(preset_steps, key)
        found = step_words(key, ran)
        # A stage the preset leaves out and the run too.
        if found is None or (step is None and preset_step is None):
            continue
        label, (value, *details) = found
        where, why = origin(_same_step(step, preset_step))
        settings.append(
            Setting(
                key=key, label=label, value=value, details=tuple(details), why=why, origin=where
            )
        )
    return tuple(settings)


def _same_step(step: Step | None, preset_step: Step | None) -> bool:
    """A run's step as its preset's: none in both, or one kind with the same values (a value the
    preset leaves to the data, None, takes any)."""
    if step is None or preset_step is None:
        return step is preset_step
    values, defaults = step.model_dump(), preset_step.model_dump()
    return values["step"] == defaults["step"] and all(
        _same(values[key], defaults[key]) for key in values
    )


def _records(manifest: RunManifest) -> Setting:
    """The records the windows stack, and those left out."""
    total = len(manifest.records)
    failed = [record.name for record in manifest.records if record.status == "failed"]
    excluded = manifest.exclusions.records
    traces = {name: left for name, left in manifest.exclusions.traces.items() if left}
    said: list[str] = []
    if excluded:
        said.append(f"left out: {', '.join(excluded)}")
    if failed:
        said.append(f"failed to preprocess: {', '.join(failed)}")
    if traces:
        count = sum(len(one) for one in traces.values())
        said.append(f"{plural(count, 'trace')} of {plural(len(traces), 'record')} left out")
    used = total - len(set(failed) | set(excluded))
    left = total - used
    return Setting(
        key="records",
        label="Records",
        value=f"{used} of {total}",
        details=(f"{left} left out" if left else "all used",),
        why="; ".join(said) or ALL_RECORDS,
        origin=None if excluded or traces else "default",
    )


def _maker(manifest: RunManifest) -> tuple[SetBy, str]:
    """Who made the run, as its manifest's versions say: PACo's workflow, else the user (PAC's
    pages)."""
    return ("workflow", WORKFLOW) if WORKFLOW_PACKAGE in manifest.versions else ("you", PAC)


def _reach(
    manifest: RunManifest, line_origin: tuple[SetBy, str], maker: tuple[SetBy, str]
) -> Setting:
    """The shots the windows stack, by their distance from each one's middle: the line's range
    (set as `line_origin` says), each window's own where it holds one (set by the run's maker),
    said window by window where they differ."""
    windowing = manifest.processing.windowing
    total = len(manifest.windows)
    own = sum((one.min_distance_m, one.max_distance_m) != (None, None) for one in manifest.windows)
    where, why = maker if own else line_origin
    reach_m = _reach_m(manifest)
    if reach_m is not None:
        value, details = shots_used(*reach_m), ("from each window's middle",)
    else:
        value = "window by window"
        details = (
            "from each window's middle",
            f"{own} of {plural(total, 'window')} with a range of its own",
            *([f"the others {shots_used(*shot_distances(windowing))}"] if own < total else []),
        )
    return Setting(
        key="reach", label="Shots used", value=value, details=details, why=why, origin=where
    )


def _reach_m(manifest: RunManifest) -> tuple[float, float | None] | None:
    """The shots every window stacks, from, to this far from its middle (files.shot_distances:
    each window's own range, else the line's); None where they differ by window."""
    windowing = manifest.processing.windowing
    reaches = {shot_distances(windowing, one) for one in manifest.windows}
    if not reaches:
        return shot_distances(windowing)
    return reaches.pop() if len(reaches) == 1 else None


def _same(value: object, default: object) -> bool:
    """A step's value as the preset's default has it; a default the data give (None) takes any
    value."""
    return default is None or _equal(value, default)


def _equal(value: object, default: object) -> bool:
    """A value as the preset's has it: the same number, else the same value (None for None)."""
    if isinstance(value, int | float) and isinstance(default, int | float):
        return math.isclose(float(value), float(default))
    return value == default


def _counts(windows: list[Path]) -> tuple[StageCount, ...]:
    """The windows imaged, picked, inverted and inverted to a soil column."""
    total = len(windows)
    return (
        StageCount(
            key="dispersion", done=sum((one / CURVES_FILE).exists() for one in windows), total=total
        ),
        StageCount(key="inversion", done=sum(is_inverted(one) for one in windows), total=total),
        StageCount(
            key="petro", done=sum((one / MODEL_FILE).exists() for one in windows), total=total
        ),
    )


def _stages(run_folder: Path, manifest: RunManifest) -> tuple[StageCount, ...]:
    excluded = set(manifest.exclusions.records)
    used = sum(
        record.status == "succeeded" and record.name not in excluded for record in manifest.records
    )
    windows = [run_folder / unit for unit in window_folders(run_folder)]
    return (
        StageCount(key="records", done=used, total=len(manifest.records)),
        *_counts(windows),
    )


def _windows(
    manifest: RunManifest, receiver_positions_m: tuple[float, ...]
) -> tuple[LineWindow, ...]:
    """Each window's middle and its first and last receivers, as sigpipe builds them:
    `receiver_count` receivers every `receiver_step` receivers."""
    windowing = manifest.processing.windowing
    ends_m = [
        (receiver_positions_m[start], receiver_positions_m[start + windowing.receiver_count - 1])
        for start in range(
            0, len(receiver_positions_m) - windowing.receiver_count + 1, windowing.receiver_step
        )
    ]
    tolerance_m = manifest.profile.receiver_spacing_m / 2
    found: list[LineWindow] = []
    for window in manifest.windows:
        nearest_m = min(
            ends_m, key=lambda pair_m: abs(sum(pair_m) / 2 - window.xmid_m), default=None
        )
        first_x_m, last_x_m = (
            nearest_m
            if nearest_m is not None and abs(sum(nearest_m) / 2 - window.xmid_m) <= tolerance_m
            else (window.xmid_m, window.xmid_m)
        )
        found.append(
            LineWindow(
                key=window.folder, xmid_m=window.xmid_m, first_x_m=first_x_m, last_x_m=last_x_m
            )
        )
    return tuple(found)


def _entry(folder: str, path: Path, manifest: RunManifest | None) -> RunEntry:
    if manifest is None:
        return RunEntry(
            folder=folder,
            run_id=None,
            started_at=None,
            mode=None,
            windows=len(window_folders(path)),
        )
    return RunEntry(
        folder=folder,
        run_id=manifest.run_id,
        started_at=manifest.started_at,
        mode=manifest.processing.mode,
        windows=len(manifest.windows),
        window_receiver_count=manifest.processing.windowing.receiver_count,
    )


def _older_card(folder: str, run_folder: Path) -> RunCard:
    """A folder of the older layout: its windows, without a manifest to say how they were made."""
    units = window_folders(run_folder)
    return RunCard(
        folder=folder,
        profile=folder,
        run_id=None,
        mode=None,
        started_at=None,
        finished_at=None,
        records=records_by_profile().get(folder),
        settings=(),
        stages=_counts([run_folder / unit for unit in units]),
        # The Measure job measures and saves a run by its manifest: it has none.
        unmeasured=0,
        unsaved=(),
        receiver_positions_m=(),
        source_positions_m={},
        windows=tuple(
            LineWindow(
                key=unit,
                xmid_m=xmid_of(unit),
                first_x_m=xmid_of(unit),
                last_x_m=xmid_of(unit),
            )
            for unit in units
        ),
        reach_m=None,
    )


def _higher_modes(run_folder: Path, manifest: RunManifest) -> tuple[str, ...]:
    """The windows holding a curve of each mode above the fundamental: "rayleigh_1 on 40",
    "rayleigh_2 on 12"."""
    counts: Counter[tuple[WaveType, int]] = Counter(
        (curve.wave_type, curve.mode)
        for window in manifest.windows
        for curve in load_curves(run_folder / window.folder) or ()
        if curve.mode > 0
    )
    return tuple(
        f"{mode_name(wave_type, mode)} on {count}"
        for (wave_type, mode), count in sorted(counts.items())
    )


def _curves(
    run_folder: Path, stages: Iterable[StageCount], higher: tuple[str, ...] = ()
) -> Setting:
    """The curves tile: the windows picked, how (automatically or by hand: their mode 0's), the
    windows holding higher modes (`higher`)."""
    picked = next(count for count in stages if count.key == "dispersion")
    agent = agent_picks(run_folder)
    pickers: Counter[Origin] = Counter(
        origin
        for unit in window_folders(run_folder)
        if (origin := pick_origin(run_folder / unit, load_curves(run_folder / unit) or (), agent))
        is not None
    )
    how = ", ".join(f"{count} {PICKED[origin]}" for origin, count in pickers.most_common())
    return Setting(
        key="curves",
        label="Curves",
        value=f"{picked.done} of {picked.total}",
        details=("windows picked", *higher),
        why=f"picked {how}" if how else "",
        origin=None,
    )


def _profiles(stages: Iterable[StageCount]) -> Setting:
    """The Vs profiles tile: how many windows were inverted."""
    inverted = next(count for count in stages if count.key == "inversion")
    if inverted.done:
        return Setting(
            key="profiles",
            label="Vs profiles",
            value=f"{inverted.done} of {inverted.total}",
            details=("windows inverted",),
            why="",
            origin=None,
        )
    return Setting(
        key="profiles",
        label="Vs profiles",
        value="none yet",
        why="no window inverted yet",
        origin=None,
    )
