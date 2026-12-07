"""The runs Visualization offers, and each run's card: the settings its windows were built and
imaged with, each with where it comes from (the user, or the preset's default), how far each
stage went, its units saved without their report, and the line's geometry for the profile plot:
every receiver, every shot, every window's receivers."""

import math
from collections import Counter
from collections.abc import Iterable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from masw.io.folders import get_input_folders, get_output_folders
from masw.io.paths import INPUT_DIR
from masw.io.pick_origin import PICKED, agent_picks, pick_origin
from masw.io.quality.files import (
    folder_path,
    line_geometry,
    preset_stage,
    read_manifest,
    shot_distances,
)
from masw.io.quality.settings import SEP, shots_used, step_words
from masw.io.quality.view import SetBy, Setting, plural, receivers
from sigpipe.algorithms.presets.making import make_preset
from sigpipe.dataio.dispersion.picks import CURVES_FILE, PseudoSections, load_curves
from sigpipe.dataio.inversion.line import InversionComparisons, InversionSection, is_inverted
from sigpipe.dataio.petro_model.files import MODEL_FILE
from sigpipe.dataio.petro_model.line import PetroComparison, PetroSections
from sigpipe.dataio.run import RunManifest, window_folders, xmid_of
from sigpipe.dataio.run.origin import Origin
from sigpipe.dataio.run.products import LineProduct
from sigpipe.objects.dispersion import WaveType, mode_name
from sigpipe.runs.line import unsaved
from sigpipe.runs.measuring import unmeasured

type StageKey = Literal["records", "dispersion", "inversion", "petro"]

DEFAULT = "the preset's default"
PAC = "set by the user"
ALL_RECORDS = "every record, none left out"
# The tiles' keys, where a step's name is not its tile's.
_KEYS = {"dispersion": "band", "muting": "mute"}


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
    line = line_geometry(run_folder, manifest)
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
        mode=manifest.preset.mode,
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
        reach=shot_distances(preset_stage(manifest, "windowing")) if line.sources else None,
    )


def processing_settings(manifest: RunManifest) -> tuple[Setting, ...]:
    """The run's settings in plain words, in the order its records went through them, each with
    where it comes from: its windows, the records used, the shots the windows stack, then each
    step of its method in its order (PAC's pages'); a step off by default and left off is not
    said."""
    preset: dict[str, Any] = manifest.preset.model_dump(mode="json")
    defaults: dict[str, Any] = make_preset(manifest.preset.mode).model_dump(mode="json")

    def origin(stage: str, keys: Sequence[str] | None = None) -> tuple[SetBy, str]:
        """Where the values of `stage` (its `keys`, or all) come from: the preset's default, as
        the preset has them, else the user."""
        same = all(
            _same(preset[stage].get(key), defaults.get(stage, {}).get(key))
            for key in (keys if keys is not None else preset[stage])
        )
        return ("default", DEFAULT) if same else ("you", PAC)

    spacing = manifest.profile.receiver_spacing_m
    windowing: dict[str, Any] = preset["windowing"]
    length, step = int(windowing["length"]), int(windowing["step"])
    sized, stepped = origin("windowing", ["length"]), origin("windowing", ["step"])
    missing = manifest.n_positions - len(manifest.windows)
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
        where, why = origin("windowing", ["min_distance", "max_distance"])
        settings.append(
            Setting(
                key="reach",
                label="Shots used",
                value=shots_used(windowing),
                detail="from each window's middle",
                why=why,
                origin=where,
            )
        )
    for name in preset:
        found = step_words(name, preset) if name not in ("mode", "windowing") else None
        if found is None:
            continue
        label, (value, *detail) = found
        where, why = origin(name)
        # A step off and left so.
        if value == "none" and why == DEFAULT:
            continue
        settings.append(
            Setting(
                key=_KEYS.get(name, name),
                label=label,
                value=value,
                detail=SEP.join(detail),
                why=why,
                origin=where,
            )
        )
    return tuple(settings)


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
    """A value as the preset's default has it; a default derived from the profile (None) takes
    any value."""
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
    windowing = preset_stage(manifest, "windowing")
    length, step = int(windowing["length"]), int(windowing["step"])
    ends = [
        (receivers[start], receivers[start + length - 1])
        for start in range(0, len(receivers) - length + 1, step)
    ]
    tolerance = manifest.profile.receiver_spacing_m / 2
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
    length = preset_stage(manifest, "windowing").get("length")
    return RunEntry(
        folder=folder,
        run_id=manifest.run_id,
        started_at=manifest.started_at,
        mode=manifest.preset.mode,
        windows=len(manifest.windows),
        window_length=int(length) if length is not None else None,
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
