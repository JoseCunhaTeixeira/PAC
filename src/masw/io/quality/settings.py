"""A run's settings in the run card's words, a stage each in the order the records go through
them: its name, and its step's values, its value first ("Mute": "102.5-1391 m/s"; "Shots used":
"up to 31.6 m"). A stage is the step of one of its kinds a pipeline holds, or none."""

from collections.abc import Callable, Mapping
from typing import Any

from masw.io.quality.view import number, span
from sigpipe.objects.acquisition.window import Windowing
from sigpipe.pipelines.pipeline import Pipeline
from sigpipe.pipelines.step import Step
from sigpipe.pipelines.steps.dispersion import (
    DispersionPhaseShift,
    StackImagesLinear,
    StackImagesRoot,
)
from sigpipe.pipelines.steps.records import (
    FilterIIR,
    Mute,
    NormalizeOnebit,
    SelectionFK,
    Shift,
    SliceSegments,
    StackLinear,
    StackPhaseWeighted,
    StackRoot,
    WhitenOnebit,
    WhitenOnebitApodized,
)

# A setting's parameters apart: a tile's lines.
SEP = " · "


def stage_step(pipelines: tuple[Pipeline, ...], key: str) -> Step | None:
    """The step of stage `key` the pipelines hold (the records', then the windows'); None for
    none."""
    _, kinds, _ = STAGES[key]
    return next(
        (step for pipeline in pipelines for step in pipeline.steps if isinstance(step, kinds)),
        None,
    )


def step_words(key: str, pipelines: tuple[Pipeline, ...]) -> tuple[str, tuple[str, ...]] | None:
    """Stage `key` of the pipelines in the card's words: its name, and its step's values, its
    value first ("none" for no step); None for a stage said with another (the trigger, with the
    mute it goes with) or without a value."""
    if key == "trigger":
        if stage_step(pipelines, "mute") is not None:
            return None
        # Without a mute: a delay of its own.
        shift = stage_step(pipelines, key)
        delay = trigger_delay(shift.model_dump() if shift is not None else {})
        return ("Trigger", (delay,)) if delay else None
    name, _, words = STAGES[key]
    step = stage_step(pipelines, key)
    parts = ["none"] if step is None else words(step.model_dump())
    return (name, tuple(parts)) if parts else None


def shots_used(windowing: Windowing) -> str:
    """The shots a window stacks, by their distance from its middle: from the settings' nearest
    to their farthest."""
    min_distance_m, max_distance_m = windowing.min_distance_m, windowing.max_distance_m
    beyond_m = min_distance_m if min_distance_m is not None and min_distance_m > 0 else None
    if beyond_m is None:
        return "any distance" if max_distance_m is None else f"up to {number(max_distance_m, 4)} m"
    if max_distance_m is None:
        return f"beyond {number(beyond_m, 4)} m"
    return span(beyond_m, max_distance_m, "m", 4)


def trigger_delay(values: Mapping[str, Any]) -> str:
    """A Shift's delay in the card's words, "delay 2.6 ms"; "" without one."""
    trigger_time_s = values.get("trigger_time_s")
    if not isinstance(trigger_time_s, int | float):
        return ""
    if 0 < trigger_time_s < 1:
        return f"delay {number(trigger_time_s * 1_000)} ms"
    return f"delay {number(trigger_time_s)} s"


def _range(low: object, high: object, unit: str) -> str:
    """A range of which the settings may give one end: "0-100 Hz", "up to 60 Hz", "from 5 Hz";
    "" with neither."""
    low = low if isinstance(low, int | float) else None
    high = high if isinstance(high, int | float) else None
    if low is not None and high is not None:
        return span(low, high, unit, 4)
    if high is not None:
        return f"up to {number(high, 4)} {unit}"
    return f"from {number(low, 4)} {unit}" if low is not None else ""


# The steps by the names PAC's pages give them.
_METHODS = {
    "FilterIIR": "IIR",
    "SelectionFK": "FK",
    "Mute": "mute",
    "WhitenOnebit": "one-bit",
    "WhitenOnebitApodized": "one-bit, tapered",
    "NormalizeOnebit": "one-bit",
    "StackLinear": "linear",
    "StackPhaseWeighted": "phase-weighted",
    "StackRoot": "root",
    "StackImagesLinear": "linear",
    "StackImagesRoot": "root",
}


def _method(values: Mapping[str, Any]) -> list[str]:
    step = str(values["step"])
    return [_METHODS.get(step, step)]


def _given(values: Mapping[str, Any], key: str, said: str) -> list[str]:
    """A parameter given a value, in words: `said` with its value."""
    value = values.get(key)
    return [said.format(number(value, 4))] if isinstance(value, int | float) else []


def _ranges(values: Mapping[str, Any], *ends: tuple[str, str, str]) -> list[str]:
    """The ranges `ends` (low key, high key, unit) the values give, in words."""
    return [
        said
        for low, high, unit in ends
        if (said := _range(values.get(low), values.get(high), unit))
    ]


def _mute(values: Mapping[str, Any]) -> list[str]:
    return _ranges(
        values,
        ("min_velocity_m_per_s", "max_velocity_m_per_s", "m/s"),
        ("min_time_s", "max_time_s", "s"),
    ) or _method(values)


def _filter(values: Mapping[str, Any]) -> list[str]:
    return _ranges(values, ("min_frequency_hz", "max_frequency_hz", "Hz")) or _method(values)


def _slicing(values: Mapping[str, Any]) -> list[str]:
    return [
        *_given(values, "segment_duration_s", "{} s"),
        *_given(values, "segment_step_s", "every {} s"),
    ]


def _selection(values: Mapping[str, Any]) -> list[str]:
    return [
        *(_given(values, "threshold", "threshold {}") or _method(values)),
        *_ranges(values, ("min_velocity_m_per_s", "max_velocity_m_per_s", "m/s")),
    ]


def _whitening(values: Mapping[str, Any]) -> list[str]:
    return [*_method(values), *_ranges(values, ("min_frequency_hz", "max_frequency_hz", "Hz"))]


def _dispersion(values: Mapping[str, Any]) -> list[str]:
    return _ranges(
        values,
        ("min_frequency_hz", "max_frequency_hz", "Hz"),
        ("min_velocity_m_per_s", "max_velocity_m_per_s", "m/s"),
    )


# The stages a card says, by their tiles' keys in the order the records go through them: each
# its name, the kinds of step that fill it and its words.
type Words = Callable[[Mapping[str, Any]], list[str]]
STAGES: dict[str, tuple[str, tuple[type[Step], ...], Words]] = {
    "trigger": ("Trigger", (Shift,), _method),
    "mute": ("Mute", (Mute,), _mute),
    "filtering": ("Filter", (FilterIIR,), _filter),
    "slicing": ("Segments", (SliceSegments,), _slicing),
    "selection": ("Segment selection", (SelectionFK,), _selection),
    "whitening": ("Whitening", (WhitenOnebit, WhitenOnebitApodized), _whitening),
    "normalization": ("Normalization", (NormalizeOnebit,), _method),
    "stacking": ("Stacking", (StackLinear, StackPhaseWeighted, StackRoot), _method),
    "band": ("Dispersion image", (DispersionPhaseShift,), _dispersion),
    "image_stacking": ("Image stacking", (StackImagesLinear, StackImagesRoot), _method),
}
