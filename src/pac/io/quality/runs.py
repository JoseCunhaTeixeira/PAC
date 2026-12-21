"""The runs Visualization offers, and each run's card: the settings its windows were built and
imaged with, how far each stage went, its units saved without their report, and the profile's
geometry for the profile plot (every receiver, every shot, every window's receivers)."""

import bisect
import math
from collections import Counter
from collections.abc import Collection, Iterable, Mapping
from datetime import datetime
from pathlib import Path

from paco.assistant.record import AssistantRun, Event, Who
from paco.assistant.session import replaced_runs
from paco.folders import run_maker
from sigpipe.applications.profile.folder import (
    ProfileProduct,
    held_windows,
)
from sigpipe.applications.profile.inversion import (
    InversionComparisons,
    InversionSection,
    is_inverted,
)
from sigpipe.applications.profile.manifest import RunEnd, RunManifest
from sigpipe.applications.profile.measuring import unmeasured
from sigpipe.applications.profile.petro import MODEL_FILE, PetroComparison, PetroSections
from sigpipe.applications.profile.picking import CURVES_FILE, PseudoSections, load_curves
from sigpipe.applications.profile.products import unsaved
from sigpipe.objects.dispersion.dispersion import WaveType, mode_name
from sigpipe.pipelines.step import Step
from sigpipe.pipelines.steps.dispersion import DispersionPhaseShift

from pac.bookkeeping.history import Change, Method, read_changes
from pac.bookkeeping.locks import RunBeingComputed, computed_now
from pac.io.folders import older_folders, run_folders
from pac.io.paths import PROCESSING_DIR, FileUnreadable, run_path
from pac.io.profiles import record_kinds
from pac.io.quality.files import (
    paco_record,
    profile_geometry,
    read_window,
    run_manifest,
    shot_distances,
    window_ends,
)
from pac.io.quality.settings import (
    STAGES,
    shots_used,
    stage_step,
    step_words,
    velocities,
)
from pac.io.quality.view import plural, receivers, windows_text, xmid_text
from pac.models.visualization import (
    HistoryLine,
    ProfileRuns,
    ProfileWindow,
    RunCard,
    RunEntry,
    Setting,
    StageCount,
)
from pac.presets import preset

# Two windows' shot ranges are one where their ends are this close (m): a range computed for each
# window carries a float's noise.
REACH_MARGIN_M = 0.001
# A change made on PAC's pages, as a run's history says it, by how it was made.
CHANGE_WORDS: dict[Method, str] = {
    "lasso": "picked by hand",
    "box": "picked by hand",
    "auto": "picked automatically",
    "tracker": "picked by an older agent",
    "delete": "deleted",
    "inversion": "inverted",
    "petro": "soil column inverted",
}
# A curve deleted, then picked by the same hand where it was, nothing else of the run between, in
# words: picked again.
PICKED_AGAIN: dict[Method, str] = {
    "lasso": "picked again by hand",
    "box": "picked again by hand",
    "auto": "picked again automatically",
}
# Where each kind of PACo's events happened, as a run's history says it (a step at its title).
EVENT_PLACES: dict[str, str] = {
    "given": "Settings",
    "cleaning": "Records",
    "profile": "Profile",
    "picks": "Picks",
    "inversion": "Inversion",
}
# How a run's profile ended, in its history.
PROFILE_ENDS: dict[RunEnd, str] = {
    "completed": "computed",
    "stopped": "stopped",
    "failed": "failed",
}
# A run's setting and its preset's this close, a fraction of the larger, are one (as PACo's
# CHOSEN_MARGIN_FRACTION): far over a float's rounding (1e-16), far under any change a user means.
SETTING_MARGIN_FRACTION = 1e-9


# The profile's products in words, as the run's card names those not saved.
PRODUCT_NAMES: dict[type[ProfileProduct], str] = {
    PseudoSections: "pseudo-sections",
    InversionSection: "velocity section",
    InversionComparisons: "comparison of picked and modeled curves",
    PetroSections: "soil sections",
    PetroComparison: "soil columns' fit",
}


def list_runs() -> tuple[ProfileRuns, ...]:
    """Every profile with its runs, newest first, in the profiles' order (the field ones first),
    those whose records are gone after: the processing folder's runs, and the profiles
    without a run (field and synthetic ones: their records alone); a run the AI agent
    dropped for another marked so (PACo's replaced_runs); a run being computed (its lock
    held, whatever its manifest says) marked so, with its windows finished so far, under the
    profile its folder names until its run.json is written; an earlier PAC's run (its manifest
    does not read) under that profile too and a folder of its layout under its own name, both to
    be converted."""
    found: dict[str, list[RunEntry]] = {}
    replaced: dict[str, frozenset[str]] = {}  # by profile: the runs its sessions dropped
    for folder in run_folders():
        profile, _, run_id = folder.partition("/")
        # Its lock before its run.json: a run ending meanwhile is read as computed, never as one
        # whose process was killed (its end None, its lock free).
        computed = computed_now(PROCESSING_DIR / folder)
        try:
            manifest = run_manifest(folder)
        except RunBeingComputed:
            found.setdefault(profile, []).append(_being_computed(folder, run_id))
            continue
        except ValueError:  # a link leading out of the processing folder
            continue
        except FileUnreadable:
            found.setdefault(profile, []).append(_to_convert(folder, run_id))
            continue
        if profile not in replaced:
            replaced[profile] = replaced_runs(profile, PROCESSING_DIR)
        found.setdefault(manifest.profile.name, []).append(
            RunEntry(
                folder=folder,
                run_id=manifest.run_id,
                started_at=manifest.started_at,
                mode=manifest.processing.mode,
                window_count=len(manifest.windows),
                window_receiver_count=manifest.processing.windowing.receiver_count,
                being_computed=computed,
                ended=None if computed else manifest.ended,
                replaced=manifest.run_id in replaced[profile],
            )
        )
    for folder in older_folders():
        found.setdefault(folder, []).append(_to_convert(folder, None))
    kinds = record_kinds()
    # As the profiles are listed (the field ones first), then those whose records are gone.
    names = [*kinds, *sorted(found.keys() - kinds.keys())]
    return tuple(
        ProfileRuns(profile=name, record_kind=kinds.get(name), runs=tuple(found.get(name, ())))
        for name in names
    )


def run_card(folder: str) -> RunCard:
    """Run `folder`'s card; one being computed, as it is so far: its windows that finished, its
    end not said (computed_now read before its run.json, as list_runs reads them)."""
    run_folder = run_path(folder)
    computed = computed_now(run_folder)
    manifest = run_manifest(folder)
    geometry = profile_geometry(manifest)
    stages = _stages(run_folder, manifest)
    windows = _windows(run_folder, manifest, geometry.receiver_positions_m)
    record = paco_record(run_folder)
    left_out = () if record is None else record.left_out
    made_by = run_maker(manifest)
    finished_at, ended = (None, None) if computed else (manifest.finished_at, manifest.ended)
    settings = (
        *processing_settings(manifest),
        _curves(stages, _higher_modes(run_folder, manifest)),
        _profiles(stages),
    )
    return RunCard(
        folder=folder,
        profile=manifest.profile.name,
        run_id=manifest.run_id,
        mode=manifest.processing.mode,
        started_at=manifest.started_at,
        finished_at=finished_at,
        being_computed=computed,
        ended=ended,
        error=manifest.error,
        record_kind=record_kinds().get(manifest.profile.name),
        settings=settings,
        stages=stages,
        unmeasured_count=len(unmeasured(run_folder)),
        unsaved=tuple(PRODUCT_NAMES[kind] for kind in unsaved(run_folder)),
        receiver_positions_m=geometry.receiver_positions_m,
        source_positions_m=geometry.source_positions_m,
        windows=windows,
        left_out_m=tuple(window.xmid_m for window in windows if window.key in left_out),
        reach_m=_reach_m(manifest) if geometry.source_positions_m else None,
        made_by=made_by,
        history=_history(run_folder, manifest, record, windows, made_by, finished_at, ended),
    )


def _history(
    run_folder: Path,
    manifest: RunManifest,
    record: AssistantRun | None,
    windows: Iterable[ProfileWindow],
    made_by: Who | None,
    finished_at: datetime | None,
    ended: RunEnd | None,
) -> tuple[HistoryLine, ...]:
    """A run's history, in time: PACo's session's events where its `record` holds them, else its
    profile computed (by its maker `made_by`, None not known, once it ended: `finished_at`,
    `ended`); then each change made on PAC's pages to its `windows` since (a pick in the picks'
    popup, a change after PACo's last word; an older agent's picks PACo's), a curve deleted then
    picked again by the same hand, nothing else of the run between, one change (_window_lines), the
    same change to several windows in a row one line, one repeated one line with its count
    (_joined)."""
    events = record.history if record is not None else ()
    lines: list[tuple[HistoryLine, ProfileWindow | None]] = [
        (_event_line(event), None) for event in events
    ]
    if not events and finished_at is not None and ended is not None:
        count = plural(len(manifest.windows), "window")
        said = f"The profile {PROFILE_ENDS[ended]}: {count}."
        lines.append((HistoryLine(at=finished_at, where="Profile", who=made_by, said=said), None))
    since = events[0].at if events else None
    imaging = manifest.processing.windows.first(DispersionPhaseShift)
    windows = list(windows)
    changes = {
        window.key: [
            change
            for change in read_changes(run_folder / window.key)
            if since is None or change.at > since
        ]
        for window in windows
    }
    times = sorted(
        [line.at for line, _ in lines]
        + [change.at for window_changes in changes.values() for change in window_changes]
    )
    lines += [
        (line, window)
        for window in windows
        for line in _window_lines(window, changes[window.key], imaging, times)
    ]
    # Stable: an event and a change at the same time keep the event first.
    profile_xmids_m = [window.xmid_m for window in windows]
    return _joined(sorted(lines, key=lambda line: line[0].at), profile_xmids_m)


def _window_lines(
    window: ProfileWindow,
    changes: list[Change],
    imaging: DispersionPhaseShift | None,
    times: list[datetime],
) -> list[HistoryLine]:
    """Window `window`'s `changes` (in time) as a run's history says them, a line each: a curve
    deleted then picked by the same hand one line, at the deletion's time, picked again, where
    none of the run's `times` (its every line's, sorted) lies between the two."""
    lines: list[HistoryLine] = []
    index = 0
    while index < len(changes):
        change = changes[index]
        then = changes[index + 1] if index + 1 < len(changes) else None
        again = (
            then is not None
            and change.how == "delete"
            and then.how in PICKED_AGAIN
            and then.mode == change.mode
            and _who(then) == _who(change)
            and bisect.bisect_right(times, change.at) >= bisect.bisect_left(times, then.at)
        )
        said = (
            _change_words(then, imaging, PICKED_AGAIN)
            if again and then is not None
            else _change_words(change, imaging)
        )
        lines.append(
            HistoryLine(at=change.at, where=xmid_text(window.xmid_m), who=_who(change), said=said)
        )
        index += 2 if again else 1
    return lines


def _who(change: Change) -> Who:
    """Who made `change` on a window: an older agent's tracker PACo's, the rest the user's."""
    return "paco" if change.how == "tracker" else "user"


def _joined(
    lines: Iterable[tuple[HistoryLine, ProfileWindow | None]], profile_xmids_m: Collection[float]
) -> tuple[HistoryLine, ...]:
    """A run's history `lines` in time, each with the window it changed (None: an event or the
    profile): the same change by the same hand to several windows in a row one line, at the first's
    time, where they are (windows_text, among the profile's windows at `profile_xmids_m`); a window
    changed again starts a line of its own, and a line the same as the last, on the same windows,
    is counted in it ("inverted (3 times)")."""
    joined: list[tuple[HistoryLine, list[ProfileWindow]]] = []
    for line, window in lines:
        if window is not None and joined:
            last, together = joined[-1]
            same = together and (last.who, last.said) == (line.who, line.said)
            if same and all(one.key != window.key for one in together):
                together.append(window)
                continue
        joined.append((line, [] if window is None else [window]))
    counted: list[tuple[HistoryLine, list[ProfileWindow], int]] = []
    for line, together in joined:
        if together and counted:
            last, last_together, count = counted[-1]
            keys = [one.key for one in together]
            if (last.who, last.said) == (line.who, line.said) and keys == [
                one.key for one in last_together
            ]:
                counted[-1] = (last, last_together, count + 1)
                continue
        counted.append((line, together, 1))
    return tuple(
        line.replace(
            where=(
                windows_text([one.xmid_m for one in together], list(profile_xmids_m))
                if len(together) > 1
                else line.where
            ),
            said=line.said if count == 1 else f"{line.said} ({count} times)",
        )
        for line, together, count in counted
    )


def _event_line(event: Event) -> HistoryLine:
    """PACo's `event` as a run's history says it: where it happened (a step at its title, the row
    kept its what), who decided it and what."""
    if event.kind == "step":
        where, _, said = event.said.partition(": ")
    else:
        where, said = EVENT_PLACES[event.kind], event.said
    return HistoryLine(at=event.at, where=where, who=event.by, said=said, question=event.question)


def _change_words(
    change: Change,
    imaging: DispersionPhaseShift | None,
    words: Mapping[Method, str] = CHANGE_WORDS,
) -> str:
    """What `change` did, in `words`: a curve's, its mode named by the wave the run's `imaging`
    images (a mode's number without one)."""
    done = words[change.how]
    if change.mode is None:
        return done
    mode = mode_name(imaging.wave_type, change.mode) if imaging else f"mode {change.mode}"
    return f"{mode} {done}"


def processing_settings(manifest: RunManifest) -> tuple[Setting, ...]:
    """The run's settings in plain words, in the order its records went through them: its
    windows, the records used, the shots the windows stack, then each stage of its steps in its
    order (PAC's pages'), said record by record where records have their own, window by window
    where windows do; a stage its mode's preset leaves out and the run too is not said."""
    processing = manifest.processing
    default = preset(processing.mode)
    ran = (processing.records, processing.windows)
    preset_steps = (default.records, default.windows)
    receiver_spacing_m = manifest.profile.receiver_spacing_m
    receiver_step = processing.windowing.receiver_step
    settings = [
        Setting(
            key="windows",
            label="Windows",
            value=receivers(processing.windowing.receiver_count, receiver_spacing_m),
            details=(
                f"every {receivers(receiver_step, receiver_spacing_m, length=False)}",
                plural(len(manifest.windows), "window"),
            ),
        ),
        _records(manifest),
    ]
    if manifest.profile.kind == "active":
        settings.append(_reach(manifest))
    for key in STAGES:
        own = _own_stage(manifest, key)
        if own is not None:
            settings.append(own)
            continue
        step, preset_step = stage_step(ran, key), stage_step(preset_steps, key)
        found = step_words(key, ran)
        # A stage the preset leaves out and the run too.
        if found is None or (step is None and preset_step is None):
            continue
        label, (value, *details) = found
        settings.append(Setting(key=key, label=label, value=value, details=tuple(details)))
    return tuple(settings)


def _own_stage(manifest: RunManifest, key: str) -> Setting | None:
    """Stage `key` where records or windows have steps of their own unlike the profile's (an old
    workflow's shot's trigger and mute, a window's band): said record by record or window by
    window, how many hold their own, the profile's velocity grid beside a window's band; None where
    none does."""
    processing = manifest.processing
    units = (
        ("record", processing.records, [one.name for one in manifest.records], processing.steps_of),
        (
            "window",
            processing.windows,
            [one.folder for one in manifest.windows],
            processing.steps_of_window,
        ),
    )
    for unit, steps, names, steps_of in units:
        general = stage_step((steps,), key)
        own = [name for name in names if not same_step(stage_step((steps_of(name),), key), general)]
        if own:
            grid = velocities(general.model_dump()) if key == "band" and general else []
            return Setting(
                key=key,
                label=STAGES[key][0],
                value=f"{unit} by {unit}",
                details=(f"{len(own)} of {plural(len(names), unit)} with its own", *grid),
            )
    return None


def same_step(
    step: Step | None, preset_step: Step | None, fields: Collection[str] | None = None
) -> bool:
    """A run's step as its preset's: none in both, or one kind with the same values, those of
    `fields` alone where given (a value the preset leaves to the data, None, takes any)."""
    if step is None or preset_step is None:
        return step is preset_step
    values, defaults = step.model_dump(), preset_step.model_dump()
    return values["step"] == defaults["step"] and all(
        _same(values[key], defaults[key]) for key in fields or values
    )


def _records(manifest: RunManifest) -> Setting:
    """The records the windows stack, of those of the run, and how many the cleaning refused and
    how many failed, as their cards say them."""
    total = len(manifest.records)
    failed = {record.name for record in manifest.records if record.status == "failed"}
    refused = set(manifest.exclusions.records) - failed
    used = total - len(failed | refused)
    said = [f"{len(refused)} refused" if refused else "", f"{len(failed)} failed" if failed else ""]
    return Setting(
        key="records",
        label="Records",
        value=f"{used} of {total}",
        details=(", ".join(one for one in said if one) or "all used",),
    )


def _reach(manifest: RunManifest) -> Setting:
    """The shots the windows stack, by their distance from each one's middle: the profile's range,
    each window's own where it holds one, said window by window where they differ."""
    windowing = manifest.processing.windowing
    total = len(manifest.windows)
    own = sum((one.min_distance_m, one.max_distance_m) != (None, None) for one in manifest.windows)
    reach_m = _reach_m(manifest)
    if reach_m is not None:
        value, details = shots_used(*reach_m), ("from each window's center",)
    else:
        value = "window by window"
        details = (
            "from each window's center",
            f"{own} of {plural(total, 'window')} with a range of its own",
            *([f"the others {shots_used(*shot_distances(windowing))}"] if own < total else []),
        )
    return Setting(key="reach", label="Shots used", value=value, details=details)


def _reach_m(manifest: RunManifest) -> tuple[float, float | None] | None:
    """The shots every window stacks, from, to this far from its middle (files.shot_distances:
    each window's own range, else the profile's); None where they differ by window (same_reach)."""
    windowing = manifest.processing.windowing
    first, *others = [shot_distances(windowing, one) for one in manifest.windows] or [
        shot_distances(windowing)
    ]
    return first if all(same_reach(one, first) for one in others) else None


def same_reach(one: tuple[float, float | None], other: tuple[float, float | None]) -> bool:
    """Whether two shot ranges are one: their ends within REACH_MARGIN_M (any distance, None, only
    as None)."""
    (near_m, far_m), (other_near_m, other_far_m) = one, other
    if far_m is None or other_far_m is None:
        same_far = far_m is None and other_far_m is None
    else:
        same_far = abs(far_m - other_far_m) <= REACH_MARGIN_M
    return same_far and abs(near_m - other_near_m) <= REACH_MARGIN_M


def _same(value: object, default: object) -> bool:
    """A step's value as the preset's default has it; a default the data give (None) takes any
    value."""
    return default is None or _equal(value, default)


def _equal(value: object, default: object) -> bool:
    """A value as the preset's has it: the same number (within SETTING_MARGIN_FRACTION), else the
    same value (None for None)."""
    if isinstance(value, int | float) and isinstance(default, int | float):
        return math.isclose(float(value), float(default), rel_tol=SETTING_MARGIN_FRACTION)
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
    windows = [run_folder / window.folder for window in manifest.windows]
    return (
        StageCount(key="records", done=used, total=len(manifest.records)),
        *_counts(windows),
    )


def _windows(
    run_folder: Path, manifest: RunManifest, receiver_positions_m: tuple[float, ...]
) -> tuple[ProfileWindow, ...]:
    """Each window's middle and its first and last receivers, as sigpipe built it (its
    window.json: files.window_ends)."""
    found: list[ProfileWindow] = []
    for window in manifest.windows:
        first_x_m, last_x_m = window_ends(
            read_window(run_folder / window.folder), window.xmid_m, receiver_positions_m
        )
        found.append(
            ProfileWindow(
                key=window.folder, xmid_m=window.xmid_m, first_x_m=first_x_m, last_x_m=last_x_m
            )
        )
    return tuple(found)


def _being_computed(folder: str, run_id: str) -> RunEntry:
    """Run `folder` (`run_id`, its folder's name), being computed, its run.json not yet written:
    marked so, no window finished; its start and its mode read once its run.json is."""
    return RunEntry(
        folder=folder,
        run_id=run_id,
        started_at=None,
        mode=None,
        window_count=0,
        being_computed=True,
    )


def _to_convert(folder: str, run_id: str | None) -> RunEntry:
    """Folder `folder` of an earlier PAC, listed to be converted: a run whose manifest does not
    read (`run_id`, its folder's name), or a folder of its layout (None)."""
    path = PROCESSING_DIR / folder
    return RunEntry(
        folder=folder,
        run_id=run_id,
        started_at=None,
        mode=None,
        window_count=len(held_windows(path)),
        to_convert=True,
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


def _curves(stages: Iterable[StageCount], higher: tuple[str, ...] = ()) -> Setting:
    """The curves tile: the windows picked, the windows holding higher modes (`higher`)."""
    picked = next(count for count in stages if count.key == "dispersion")
    return Setting(
        key="curves",
        label="Curves",
        value=f"{picked.done} of {picked.total}",
        details=("windows picked", *higher),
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
        )
    return Setting(key="profiles", label="Vs profiles", value="none yet")
