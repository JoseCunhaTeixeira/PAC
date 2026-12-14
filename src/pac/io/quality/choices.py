"""What a run's units ran with, and why: a record's trigger and mute, a window's shots, segments,
segment selection, frequencies and phase velocities, each as the run's steps for that unit hold it
(sigpipe's steps_of and steps_of_window: its own, else the line's), who set it and why the
workflow chose it (runs.set_by: its record's choices for the unit before the line's), and how the
line's other units spread where some hold their own ("other shots: slowest 95-130 m/s")."""

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from paco.workflow.record import Choice, WorkflowRun, read_workflow_record
from sigpipe.applications.line.manifest import RunManifest, WindowOutcome
from sigpipe.applications.line.processing import trigger_shift

from pac.io.paths import run_path
from pac.io.quality.files import run_manifest, shot_distances
from pac.io.quality.runs import run_maker, same_reach, same_step, set_by
from pac.io.quality.settings import (
    PART_WORDS,
    STAGES,
    chosen,
    delays,
    frequencies,
    shots_used,
    stage_step,
    trigger_delay,
    velocities,
)
from pac.io.quality.view import span
from pac.models.visualization import SetBy, Setting
from pac.presets import preset

# A part of the line's other units, in words: what it is (PART_WORDS), its values, and how a range
# of them is said.
type Part = tuple[str, Sequence[float], Callable[[float, float], str]]
# The dispersion image's parts a window's card says apart: its frequencies, its phase velocities
# (the line's velocity grid).
FREQUENCY_FIELDS = ("min_frequency_hz", "max_frequency_hz")
VELOCITY_FIELDS = ("min_velocity_m_per_s", "max_velocity_m_per_s", "velocity_count")
SHOT_RANGE = ("windowing.min_distance_m", "windowing.max_distance_m")


def unit_settings(folder: str, unit: str) -> tuple[Setting, ...]:
    """The settings unit `unit` of run `folder` ran with: a record's (by its file's name) trigger
    and mute; a window's (by its folder, xmid_<x>) shots, segments and their selection, and its
    image's frequencies and phase velocities. Each as the run's steps for that unit hold it, who
    set it and why the workflow chose it (set_by), and how the line's other units spread where
    some hold their own; a stage neither the unit's steps nor the preset hold, nor one the
    workflow chose, is not said (a passive record's: none)."""
    manifest = run_manifest(folder)
    record = read_workflow_record(run_path(folder))
    processing = manifest.processing
    default = preset(processing.mode)
    files = {one.name: one for one in manifest.profile.records}
    if unit in files:
        kind, units = "shot", [one.name for one in manifest.records]
        steps_of, line_steps, preset_steps = (
            processing.steps_of,
            processing.records,
            default.records,
        )
        own = {} if record is None else record.records
    else:
        kind, units = "window", [one.folder for one in manifest.windows]
        steps_of, line_steps = processing.steps_of_window, processing.windows
        preset_steps = default.windows
        own = {} if record is None else record.windows
    choices = (*own.get(unit, ()), *(() if record is None else record.line))
    maker = run_maker(manifest)

    def stage(
        key: str,
        label: str,
        stage_key: str,
        spread: Mapping[str, Callable[[float, float], str]],
        fields: Sequence[str] = (),
        words: Callable[[Mapping[str, Any]], list[str]] | None = None,
    ) -> Setting | None:
        """Setting `key`, `label`: the unit's step of stage `stage_key` (its `fields` alone where
        given), its values in the stage's words or `words`; how the other units' fields of
        `spread` range (each said so) where some hold a step of their own."""
        holder = STAGES[stage_key][1][0].__name__
        names = tuple(f"{holder}.{field}" for field in fields) or (holder,)
        step = stage_step((steps_of(unit),), stage_key)
        preset_step = stage_step((preset_steps,), stage_key)
        if step is None and preset_step is None and not chosen(choices, names):
            return None
        value, *details = (words or STAGES[stage_key][2])(step.model_dump()) if step else ["none"]
        general = stage_step((line_steps,), stage_key)
        steps = {name: stage_step((steps_of(name),), stage_key) for name in units}
        ranged: tuple[str, ...] = ()
        if not all(same_step(one, general, fields or None) for one in steps.values()):
            dumped = [one.model_dump() for name, one in steps.items() if one and name != unit]
            ranged = _others(
                kind,
                *(
                    (
                        PART_WORDS.get(f"{holder}.{field}", ""),
                        [float(one[field]) for one in dumped if one.get(field) is not None],
                        said,
                    )
                    for field, said in spread.items()
                ),
            )
        where, why = set_by(
            record, choices, names, same_step(step, preset_step, fields or None), maker
        )
        return Setting(
            key=key,
            label=label,
            value=value,
            details=(*details, *ranged),
            why=why,
            origin=where,
        )

    if kind == "shot":
        file = files[unit]
        found = (
            stage(
                "trigger",
                "Trigger",
                "trigger",
                {"trigger_time_s": delays},
                # Its delay as the record ran it: a Shift left to None takes the file's.
                words=lambda _: [
                    trigger_delay({"trigger_time_s": trigger_shift(steps_of(unit), file)})
                ],
            ),
            stage(
                "mute",
                "Mute",
                "mute",
                {
                    "min_velocity_m_per_s": _in("m/s"),
                    "max_velocity_m_per_s": _in("m/s"),
                    "min_time_s": _in("s"),
                    "max_time_s": _in("s"),
                },
            ),
        )
    else:
        found = (
            _shots(manifest, record, choices, unit, maker),
            stage("slicing", "Segments", "slicing", {"segment_duration_s": _in("s")}),
            stage("selection", "Segment selection", "selection", {"threshold": _in("")}),
            stage(
                "frequencies",
                "Frequencies",
                "band",
                {"min_frequency_hz": _in("Hz"), "max_frequency_hz": _in("Hz")},
                FREQUENCY_FIELDS,
                frequencies,
            ),
            stage("velocities", "Phase velocities", "band", {}, VELOCITY_FIELDS, velocities),
        )
    return tuple(one for one in found if one is not None)


def _shots(
    manifest: RunManifest,
    record: WorkflowRun | None,
    choices: Sequence[Choice],
    folder: str,
    maker: SetBy,
) -> Setting | None:
    """The shots window `folder` stacks, by their distance from its middle (files.shot_distances:
    its own range, else the line's), and the other windows' where some hold their own: one range
    where they share it, else how their ends spread; None on a line without shots, or for a
    window the run does not list."""
    window = next((one for one in manifest.windows if one.folder == folder), None)
    if manifest.profile.kind != "active" or window is None:
        return None
    windowing = manifest.processing.windowing
    ranged: tuple[str, ...] = ()
    others = [shot_distances(windowing, one) for one in manifest.windows if one is not window]
    if others and any(_own_range(one) for one in manifest.windows):
        first, *rest = others
        nearest, farthest = (PART_WORDS[setting] for setting in SHOT_RANGE)
        ranged = (
            (f"other windows: {shots_used(*first)}",)
            if all(same_reach(one, first) for one in rest)
            else _others(
                "window",
                (nearest, [near_m for near_m, _ in others], _in("m")),
                (farthest, [far_m for _, far_m in others if far_m is not None], _in("m")),
            )
        )
    same = not _own_range(window) and same_reach(
        shot_distances(windowing), shot_distances(preset(manifest.processing.mode).windowing)
    )
    where, why = set_by(record, choices, SHOT_RANGE, same, maker)
    return Setting(
        key="reach",
        label="Shots used",
        value=shots_used(*shot_distances(windowing, window)),
        details=("from its center", *ranged),
        why=why,
        origin=where,
    )


def _own_range(window: WindowOutcome) -> bool:
    """Whether `window` holds a shot range of its own, as a workflow sets them window by window."""
    return (window.min_distance_m, window.max_distance_m) != (None, None)


def _in(unit: str) -> Callable[[float, float], str]:
    """A range in `unit`, its ends to 4 digits: "95-130 m/s"."""
    return lambda low, high: span(low, high, unit, 4)


def _others(kind: str, *parts: Part) -> tuple[str, ...]:
    """How the line's other units (a `kind`: shot, window) range, each part with its values
    (none: not said), after its words where the setting has several: "other shots: slowest
    95-130 m/s"; none without values."""
    said = [
        f"{words} {range_}" if len(parts) > 1 else range_
        for words, values, said in parts
        if values and (range_ := said(min(values), max(values)))
    ]
    return (f"other {kind}s: {', '.join(said)}",) if said else ()
