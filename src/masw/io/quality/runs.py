"""The runs Visualization offers, and each run's card: the settings its windows were built and
imaged with, each with where it comes from (the user, or the preset's default), how far each
stage went, its units saved without their report, and the line's geometry for the profile plot:
every receiver, every shot, every window's receivers."""

import math
from collections import Counter
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from masw.io.folders import get_input_folders, get_output_folders
from masw.io.paths import INPUT_DIR
from masw.io.pick_origin import PICKED, agent_picks, pick_origin
from masw.io.quality.files import folder_path, line_geometry, read_manifest, shot_distances
from masw.io.quality.settings import SEP, STAGES, shots_used, stage_step, step_words
from masw.io.quality.view import SetBy, Setting, plural, receivers
from sigpipe.dataio.dispersion.picks import CURVES_FILE, PseudoSections, load_curves
from sigpipe.dataio.inversion.line import InversionComparisons, InversionSection, is_inverted
from sigpipe.dataio.petro_model.files import MODEL_FILE
from sigpipe.dataio.petro_model.line import PetroComparison, PetroSections
from sigpipe.dataio.run.origin import Origin
from sigpipe.dataio.run.products import LineProduct
from sigpipe.objects.dispersion import WaveType, mode_name
from sigpipe.pipelines.line.folder import window_folders, xmid_of
from sigpipe.pipelines.line.manifest import RunManifest
from sigpipe.pipelines.line.measuring import unmeasured
from sigpipe.pipelines.line.processing import preset
from sigpipe.pipelines.line.products import unsaved
from sigpipe.pipelines.step import Step

type StageKey = Literal["records", "dispersion", "inversion", "petro"]

DEFAULT = "the preset's default"
PAC = "set by the user"
ALL_RECORDS = "every record, none left out"


class RunEntry(BaseModel):
    """A run in the selector."""

    model_config = ConfigDict(frozen=True)

    folder: str
    run_id: str | None  # None: a folder of the older layout
    started_at: datetime | None
    mode: str | None
    windows: int
    window_length: int | None = None  # receivers per window; None: not said (the older layout)


class ProfileRuns(BaseModel):
    """A profile, and its runs, newest first."""

    model_config = ConfigDict(frozen=True)

    profile: str
    records: bool  # its records are in the input folder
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
    xmid: float
    first: float
    last: float


# The line's products in words, as the run's card names those not saved.
PRODUCT_NAMES: dict[type[LineProduct], str] = {
    PseudoSections: "pseudo-sections",
    InversionSection: "velocity section",
    InversionComparisons: "picked against modelled curves",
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
    records: bool  # the profile's records are in the input folder: they can be shown
    settings: tuple[Setting, ...]
    stages: tuple[StageCount, ...]
    # Its units saved without their report (a run from before its units' reports), and the
    # line's products not saved since its windows changed (PRODUCT_NAMES): the Measure job saves
    # them.
    unmeasured: int
    unsaved: tuple[str, ...]
    receivers: tuple[float, ...]  # every receiver's x
    sources: dict[str, float]  # each record's shot x, by file name; none on a passive line
    windows: tuple[LineWindow, ...]
    # The shots a window stacks: from, to this far from its middle (to None: any distance).
    reach: tuple[float, float | None] | None


def list_runs() -> tuple[ProfileRuns, ...]:
    """Every profile with its runs, newest first: the output folder's runs, its folders of the
    older layout under their own name, and the input folder's profiles without a run (their
    records alone)."""
    found: dict[str, list[RunEntry]] = {}
    for folder in get_output_folders():
        try:
            path = folder_path(folder)
            manifest = read_manifest(path)
        except ValueError:  # a link leading out of the output folder, or a manifest unread
            continue
        profile = manifest.profile.name if manifest is not None else folder
        found.setdefault(profile, []).append(_entry(folder, path, manifest))
    inputs = set(get_input_folders())
    return tuple(
        ProfileRuns(profile=name, records=name in inputs, runs=tuple(found.get(name, ())))
        for name in sorted(inputs | set(found))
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
        records=(INPUT_DIR / manifest.profile.name).is_dir(),
        settings=settings,
        stages=stages,
        unmeasured=len(unmeasured(run_folder)),
        unsaved=tuple(PRODUCT_NAMES[kind] for kind in unsaved(run_folder)),
        receivers=line.receivers,
        sources=line.sources,
        windows=_windows(manifest, line.receivers),
        reach=shot_distances(manifest.processing.windowing) if line.sources else None,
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

    def origin(same: bool) -> tuple[SetBy, str]:
        """Who set a setting: the preset, when the run's is the preset's, else the user."""
        return ("default", DEFAULT) if same else ("you", PAC)

    def windowing_origin(*keys: str) -> tuple[SetBy, str]:
        return origin(
            all(
                _same(getattr(processing.windowing, key), getattr(default.windowing, key))
                for key in keys
            )
        )

    spacing = manifest.profile.receiver_spacing
    length, step = processing.windowing.length, processing.windowing.step
    sized, stepped = windowing_origin("length"), windowing_origin("step")
    missing = manifest.position_count - len(manifest.windows)
    reasons = [sized[1]]
    if stepped[1] != DEFAULT:
        reasons.append(f"one every {receivers(step, spacing, length=False)}: {stepped[1]}")
    if missing > 0:
        reasons.append(f"{plural(missing, 'position')} without a shot to stack")
    settings = [
        Setting(
            key="windows",
            label="Windows",
            value=receivers(length, spacing),
            detail=SEP.join(
                (
                    f"every {receivers(step, spacing, length=False)}",
                    plural(len(manifest.windows), "window"),
                )
            ),
            why="; ".join(reasons),
            origin="you" if "you" in (sized[0], stepped[0]) else "default",
        ),
        _records(manifest),
    ]
    if manifest.profile.kind == "active":
        where, why = windowing_origin("min_distance", "max_distance")
        settings.append(
            Setting(
                key="reach",
                label="Shots used",
                value=shots_used(processing.windowing),
                detail="from each window's middle",
                why=why,
                origin=where,
            )
        )
    for key in STAGES:
        step, preset_step = stage_step(ran, key), stage_step(preset_steps, key)
        found = step_words(key, ran)
        # A stage the preset leaves out and the run too.
        if found is None or (step is None and preset_step is None):
            continue
        label, (value, *detail) = found
        where, why = origin(_same_step(step, preset_step))
        settings.append(
            Setting(
                key=key, label=label, value=value, detail=SEP.join(detail), why=why, origin=where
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
        detail=f"{left} left out" if left else "all used",
        why="; ".join(said) or ALL_RECORDS,
        origin=None if excluded or traces else "default",
    )


def _same(value: object, default: object) -> bool:
    """A value as the preset's default has it; a default the data give (None) takes any
    value."""
    if default is None:
        return True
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


def _windows(manifest: RunManifest, receivers: tuple[float, ...]) -> tuple[LineWindow, ...]:
    """Each window's middle and its first and last receivers, as sigpipe builds them: `length`
    receivers every `step` receivers."""
    length, step = manifest.processing.windowing.length, manifest.processing.windowing.step
    ends = [
        (receivers[start], receivers[start + length - 1])
        for start in range(0, len(receivers) - length + 1, step)
    ]
    tolerance = manifest.profile.receiver_spacing / 2
    found: list[LineWindow] = []
    for window in manifest.windows:
        near = min(ends, key=lambda pair: abs(sum(pair) / 2 - window.xmid), default=None)
        first, last = (
            near
            if near is not None and abs(sum(near) / 2 - window.xmid) <= tolerance
            else (window.xmid, window.xmid)
        )
        found.append(LineWindow(key=window.folder, xmid=window.xmid, first=first, last=last))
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
        window_length=manifest.processing.windowing.length,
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
        records=(INPUT_DIR / folder).is_dir(),
        settings=(),
        stages=_counts([run_folder / unit for unit in units]),
        # The Measure job measures and saves a run by its manifest: it has none.
        unmeasured=0,
        unsaved=(),
        receivers=(),
        sources={},
        windows=tuple(
            LineWindow(key=unit, xmid=xmid_of(unit), first=xmid_of(unit), last=xmid_of(unit))
            for unit in units
        ),
        reach=None,
    )


def _higher_modes(run_folder: Path, manifest: RunManifest) -> str:
    """The windows holding a curve of each mode above the fundamental: "rayleigh_1 on 40 ·
    rayleigh_2 on 12"."""
    counts: Counter[tuple[WaveType, int]] = Counter(
        (curve.wave_type, curve.mode)
        for window in manifest.windows
        for curve in load_curves(run_folder / window.folder) or ()
        if curve.mode > 0
    )
    return SEP.join(
        f"{mode_name(wave_type, mode)} on {count}"
        for (wave_type, mode), count in sorted(counts.items())
    )


def _curves(run_folder: Path, stages: Iterable[StageCount], higher: str = "") -> Setting:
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
        detail=SEP.join(("windows picked", *([higher] if higher else []))),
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
            detail="windows inverted",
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
