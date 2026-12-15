"""The runs Visualization offers, and each run's card: the settings its windows were built and
imaged with, each with who set it (set_by: the preset, the user, PACo's workflow in a run it made)
and why the workflow chose it, how far each stage went, its units saved without their report, the
line's geometry for the profile plot (every receiver, every shot, every window's receivers), and
the window lengths the workflow tried, as its record says, with a few of the images it saved."""

import math
from collections import Counter
from collections.abc import Collection, Iterable, Sequence
from pathlib import Path

from paco.workflow.record import TRIALS_FOLDER, Choice, WorkflowRun, gives, read_workflow_record
from sigpipe.applications.line.folder import (
    IMAGE_FILE,
    LineProduct,
    being_computed,
    held_windows,
    xmid_of,
)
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

from pac.bookkeeping.locks import RunBeingComputed
from pac.bookkeeping.origin import PICKED, Origin, pick_origin
from pac.io.folders import older_folders, run_folders
from pac.io.paths import PROCESSING_DIR, FileUnreadable, run_path
from pac.io.profiles import record_kinds
from pac.io.quality.files import (
    line_geometry,
    read_window,
    run_manifest,
    shot_distances,
    window_ends,
)
from pac.io.quality.settings import (
    SET_BY_WORDS,
    STAGES,
    chosen,
    reasons,
    shots_used,
    stage_step,
    step_words,
    velocities,
)
from pac.io.quality.view import plural, receivers, sentences
from pac.models.visualization import (
    LineWindow,
    ProfileRuns,
    RunCard,
    RunEntry,
    SetBy,
    Setting,
    StageCount,
    TrialImage,
    TriedLengthView,
)
from pac.presets import preset

# Two windows' shot ranges are one where their ends are this close (m): a range computed for each
# window carries a float's noise.
REACH_MARGIN_M = 0.001
# A run's setting and its preset's this close, a fraction of the larger, are one (as PACo's
# CHOSEN_MARGIN_FRACTION): far over a float's rounding (1e-16), far under any change a user means.
SETTING_MARGIN_FRACTION = 1e-9
# The workflow's distribution, as a run it made records it among its versions (PACo's PACKAGES).
WORKFLOW_PACKAGE = "PACo"
ALL_RECORDS = "every record, none left out"
# The images a length tried shows at most on the run's card, spread along the line: the figures
# the workflow saved, served as they are (about 235 KB each).
TRIAL_IMAGE_COUNT = 4
# A window's image as the workflow saved it at a length it tried: sigpipe's Plot names a figure as
# Save names its file.
TRIAL_FIGURE = Path(IMAGE_FILE).with_suffix(".png").name


# The line's products in words, as the run's card names those not saved.
PRODUCT_NAMES: dict[type[LineProduct], str] = {
    PseudoSections: "pseudo-sections",
    InversionSection: "velocity section",
    InversionComparisons: "comparison of picked and modeled curves",
    PetroSections: "soil sections",
    PetroComparison: "soil columns' fit",
}


def list_runs() -> tuple[ProfileRuns, ...]:
    """Every profile with its runs, newest first: the processing folder's runs, and the profiles
    without a run (field and synthetic ones: their records alone); a run being computed (its lock
    held, whatever its manifest says) marked so, with its windows finished so far, under the
    profile its folder names until its run.json is written; an earlier PAC's run (its manifest
    does not read) under that profile too and a folder of its layout under its own name, both to
    be converted."""
    found: dict[str, list[RunEntry]] = {}
    for folder in run_folders():
        profile, _, run_id = folder.partition("/")
        # Its lock before its run.json: a run ending meanwhile is read as computed, never as one
        # whose process was killed (its end None, its lock free).
        computed = being_computed(PROCESSING_DIR / folder)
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
            )
        )
    for folder in older_folders():
        found.setdefault(folder, []).append(_to_convert(folder, None))
    kinds = record_kinds()
    return tuple(
        ProfileRuns(profile=name, record_kind=kinds.get(name), runs=tuple(found.get(name, ())))
        for name in sorted(kinds.keys() | found.keys())
    )


def run_card(folder: str) -> RunCard:
    """Run `folder`'s card; one being computed, as it is so far: its windows that finished, its
    end not said (being_computed read before its run.json, as list_runs reads them)."""
    run_folder = run_path(folder)
    computed = being_computed(run_folder)
    manifest = run_manifest(folder)
    record = read_workflow_record(run_folder)
    line = line_geometry(manifest)
    stages = _stages(run_folder, manifest)
    settings = (
        *processing_settings(manifest, computed, record),
        _curves(run_folder, manifest, stages, _higher_modes(run_folder, manifest)),
        _profiles(stages),
    )
    return RunCard(
        folder=folder,
        profile=manifest.profile.name,
        run_id=manifest.run_id,
        mode=manifest.processing.mode,
        started_at=manifest.started_at,
        finished_at=None if computed else manifest.finished_at,
        being_computed=computed,
        ended=None if computed else manifest.ended,
        error=manifest.error,
        record_kind=record_kinds().get(manifest.profile.name),
        settings=settings,
        stages=stages,
        unmeasured_count=len(unmeasured(run_folder)),
        unsaved=tuple(PRODUCT_NAMES[kind] for kind in unsaved(run_folder)),
        receiver_positions_m=line.receiver_positions_m,
        source_positions_m=line.source_positions_m,
        windows=_windows(run_folder, manifest, line.receiver_positions_m),
        reach_m=_reach_m(manifest) if line.source_positions_m else None,
        tried_lengths=_tried_lengths(run_folder, manifest, record),
    )


def _tried_lengths(
    run_folder: Path, manifest: RunManifest, record: WorkflowRun | None
) -> tuple[TriedLengthView, ...]:
    """The window lengths the workflow tried for the run in `run_folder` (`record`'s, shortest
    first; none in a run it did not make): each one's trial windows whose mode 0 passed the
    workflow's checks, of those tried, whether the run kept it (its windowing's length), and at
    most TRIAL_IMAGE_COUNT of its images spread along the line, of those it saved
    (trial_figure)."""
    if record is None:
        return ()
    kept = manifest.processing.windowing.receiver_count
    found: list[TriedLengthView] = []
    for one in record.tried_lengths:
        saved = [
            TrialImage(xmid_m=xmid_of(window), passed=passed)
            for window, passed in zip(one.windows, one.passed, strict=True)
            if trial_figure(run_folder, one.window_receiver_count, window).is_file()
        ]
        found.append(
            TriedLengthView(
                window_receiver_count=one.window_receiver_count,
                passed_count=sum(one.passed),
                compared_count=len(one.windows),
                kept=one.window_receiver_count == kept,
                images=_spread(saved, TRIAL_IMAGE_COUNT),
            )
        )
    return tuple(found)


def trial_figure(run_folder: Path, window_receiver_count: int, window: str) -> Path:
    """Where the workflow saved the image of window `window` (its folder's name, xmid_<x>) at the
    length of `window_receiver_count` receivers it tried, in the run in `run_folder`."""
    return run_folder / TRIALS_FOLDER / f"{window_receiver_count}" / window / TRIAL_FIGURE


def _spread[T](items: Sequence[T], count: int) -> tuple[T, ...]:
    """At most `count` of `items`, spread evenly from the first to the last."""
    if len(items) <= count:
        return tuple(items)
    return tuple(items[round(index * (len(items) - 1) / (count - 1))] for index in range(count))


def processing_settings(
    manifest: RunManifest, computed: bool, record: WorkflowRun | None
) -> tuple[Setting, ...]:
    """The run's settings in plain words, in the order its records went through them, each with
    who set it and why the workflow chose it (set_by, from `record`, the workflow's record of the
    run: its choices for the line; None for a run it did not make): its windows (some to come
    where it is `computed`), the records used, the shots the windows stack, then each stage of its
    steps in its order (PAC's pages'), said record by record where records have their own, window
    by window where windows do; a stage its mode's preset leaves out and the run too is not
    said."""
    processing = manifest.processing
    default = preset(processing.mode)
    ran = (processing.records, processing.windows)
    preset_steps = (default.records, default.windows)
    line = () if record is None else record.line
    maker = run_maker(manifest)

    def origin(same: bool, *names: str, named: bool = False) -> tuple[SetBy, str]:
        """Who set the settings `names` of the line (set_by), and why."""
        return set_by(record, line, names, same, maker, named)

    def windowing_origin(*keys: str) -> tuple[SetBy, str]:
        """Who set the windowing's `keys`: as the preset's, each as it is there (a bound it
        leaves out, None, is none: not one the data give)."""
        return origin(
            all(
                _equal(getattr(processing.windowing, key), getattr(default.windowing, key))
                for key in keys
            ),
            *_windowing(*keys),
        )

    receiver_spacing_m = manifest.profile.receiver_spacing_m
    receiver_count = processing.windowing.receiver_count
    receiver_step = processing.windowing.receiver_step
    sized = windowing_origin("receiver_count")
    stepped = windowing_origin("receiver_step")
    where = stepped[0] if sized[0] == "default" else sized[0]
    missing = manifest.position_count - len(manifest.windows)
    said = [sized[1]]
    # Its step set by another than its length: said so.
    if stepped[0] not in ("default", where):
        said.append(
            f"one window every {receivers(receiver_step, receiver_spacing_m, length=False)}, "
            f"{stepped[1] or SET_BY_WORDS[stepped[0]]}"
        )
    if missing > 0:
        said.append(f"{plural(missing, 'position')} {_unlisted(manifest, computed)}")
    settings = [
        Setting(
            key="windows",
            label="Windows",
            value=receivers(receiver_count, receiver_spacing_m),
            details=(
                f"every {receivers(receiver_step, receiver_spacing_m, length=False)}",
                plural(len(manifest.windows), "window"),
            ),
            why=sentences(said),
            origin=where,
        ),
        _records(manifest),
    ]
    if manifest.profile.kind == "active":
        distances = _windowing("min_distance_m", "max_distance_m")
        settings.append(
            _reach(
                manifest,
                windowing_origin("min_distance_m", "max_distance_m"),
                own_origin(record, line, distances, maker),
            )
        )
    for key in STAGES:
        # Its kinds of step, as the chat's settings name them ("Mute").
        holders = tuple(kind.__name__ for kind in STAGES[key][1])
        own = _own_stage(manifest, key, own_origin(record, line, holders, maker))
        if own is not None:
            settings.append(own)
            continue
        step, preset_step = stage_step(ran, key), stage_step(preset_steps, key)
        found = step_words(key, ran)
        # A stage the preset leaves out and the run too.
        if found is None or (step is None and preset_step is None):
            continue
        label, (value, *details) = found
        # The image's tile says its frequencies: the reasons of its velocity grid said as its.
        where, why = origin(same_step(step, preset_step), *holders, named=key == "band")
        settings.append(
            Setting(
                key=key, label=label, value=value, details=tuple(details), why=why, origin=where
            )
        )
    return tuple(settings)


def set_by(
    record: WorkflowRun | None,
    choices: Sequence[Choice],
    names: Collection[str],
    same: bool,
    maker: SetBy,
    named: bool = False,
) -> tuple[SetBy, str]:
    """Who set the settings `names` (as the chat names them: a holder's field, as
    windowing.receiver_count, or a holder, any of its fields, as Mute), and why: PACo's workflow
    where its `record` holds a choice of them (`choices`: a unit's before the line's), its reasons
    said (reasons: a part the user gave in the chat said theirs; each part named where `named`);
    the user where they gave them in the chat; the preset where they are its (`same`); else the
    run's `maker`. Only the workflow says why."""
    made = chosen(choices, names)
    given = given_parts(record, names)
    if made:
        return "workflow", reasons(made, given, named)
    if given:
        return "you", ""
    return ("default", "") if same else (maker, "")


def own_origin(
    record: WorkflowRun | None, line: Sequence[Choice], names: Collection[str], maker: SetBy
) -> tuple[SetBy, str]:
    """Who set the settings `names` where the line's units hold their own (the run's `maker`:
    PACo's workflow sets them unit by unit, PAC's pages never), and the reasons of the line's
    choices of them (`line`: its velocity grid's, beside each window's band), each part named, a
    part the user gave in the chat said theirs (reasons)."""
    return maker, reasons(chosen(line, names), given_parts(record, names), named=True)


def given_parts(record: WorkflowRun | None, names: Collection[str]) -> tuple[str, ...]:
    """The settings the user gave PACo's workflow in the chat for the run of `record` (None: a run
    it did not make, none), of those `names`: each a holder's field ("windowing.receiver_count")
    or a holder, any of its fields ("Mute": PACo's gives)."""
    if record is None:
        return ()
    return tuple(
        one for one in record.given if one in names or any(gives((one,), name) for name in names)
    )


def _own_stage(manifest: RunManifest, key: str, origin: tuple[SetBy, str]) -> Setting | None:
    """Stage `key` where records or windows have steps of their own unlike the line's (a workflow's
    shot's trigger and mute, a window's band): said record by record or window by window, how many
    hold their own, set as `origin` says (own_origin), the line's velocity grid beside a window's
    band; None where none does."""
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
            where, why = origin
            grid = velocities(general.model_dump()) if key == "band" and general else []
            return Setting(
                key=key,
                label=STAGES[key][0],
                value=f"{unit} by {unit}",
                details=(f"{len(own)} of {plural(len(names), unit)} with its own", *grid),
                why=why,
                origin=where,
            )
    return None


def _unlisted(manifest: RunManifest, computed: bool) -> str:
    """What the positions the run's windows leave out are: to come while it is `computed`, without
    a shot to stack once it completed, not computed where it ended before (stopped, failed, or its
    process killed: its end None)."""
    if computed:
        return "to come"
    return "without a shot to stack" if manifest.ended == "completed" else "not computed"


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
    """The records the windows stack, and those left out."""
    total = len(manifest.records)
    failed = [record.name for record in manifest.records if record.status == "failed"]
    excluded = manifest.exclusions.records
    traces = {name: left for name, left in manifest.exclusions.traces.items() if left}
    said: list[str] = []
    if excluded:
        said.append(f"left out: {', '.join(excluded)}")
    if failed:
        said.append(f"Failed to preprocess: {', '.join(failed)}")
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
        why=". ".join(said) or ALL_RECORDS,
        origin=None if excluded or traces else "default",
    )


def run_maker(manifest: RunManifest) -> SetBy:
    """Who made the run, as its manifest's versions say: PACo's workflow, else the user (PAC's
    pages)."""
    return "workflow" if WORKFLOW_PACKAGE in manifest.versions else "you"


def maker_of(folder: str) -> SetBy:
    """Who made run `folder` (run_maker), as a card says who set what the run's maker did; the
    user for a run whose manifest does not read."""
    try:
        return run_maker(run_manifest(folder))
    except FileUnreadable:
        return "you"


def _windowing(*keys: str) -> tuple[str, ...]:
    """The windowing's `keys` as the chat's settings name them."""
    return tuple(f"windowing.{key}" for key in keys)


def _reach(
    manifest: RunManifest, line_origin: tuple[SetBy, str], own_origin: tuple[SetBy, str]
) -> Setting:
    """The shots the windows stack, by their distance from each one's middle: the line's range
    (set as `line_origin` says), each window's own where it holds one (as `own_origin` says),
    said window by window where they differ."""
    windowing = manifest.processing.windowing
    total = len(manifest.windows)
    own = sum((one.min_distance_m, one.max_distance_m) != (None, None) for one in manifest.windows)
    where, why = own_origin if own else line_origin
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
    return Setting(
        key="reach", label="Shots used", value=value, details=details, why=why, origin=where
    )


def _reach_m(manifest: RunManifest) -> tuple[float, float | None] | None:
    """The shots every window stacks, from, to this far from its middle (files.shot_distances:
    each window's own range, else the line's); None where they differ by window (same_reach)."""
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
) -> tuple[LineWindow, ...]:
    """Each window's middle and its first and last receivers, as sigpipe built it (its
    window.json: files.window_ends)."""
    found: list[LineWindow] = []
    for window in manifest.windows:
        first_x_m, last_x_m = window_ends(
            read_window(run_folder / window.folder), window.xmid_m, receiver_positions_m
        )
        found.append(
            LineWindow(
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


def _curves(
    run_folder: Path,
    manifest: RunManifest,
    stages: Iterable[StageCount],
    higher: tuple[str, ...] = (),
) -> Setting:
    """The curves tile: the windows picked, how (automatically or by hand: their mode 0's), the
    windows holding higher modes (`higher`)."""
    picked = next(count for count in stages if count.key == "dispersion")
    windows = [run_folder / window.folder for window in manifest.windows]
    pickers: Counter[Origin] = Counter(
        origin
        for window in windows
        if (origin := pick_origin(window, load_curves(window) or ())) is not None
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
