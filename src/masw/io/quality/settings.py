"""A run's settings in the run card's words, a step each in the order the records go through
them: its name, and its parameters' values, its value first ("Mute": "102.5-1391 m/s"; "Shots
used": "up to 31.6 m")."""

from collections.abc import Callable, Mapping
from typing import Any, cast

from masw.io.quality.view import number, span

# A setting's parameters apart: a tile's lines.
SEP = " · "


def step_words(stage: str, settings: Mapping[str, Any]) -> tuple[str, tuple[str, ...]] | None:
    """Step `stage` of `settings` in the card's words: its name, and its parameters' values, its
    value first; None for a step said with another (the trigger, with the mute it goes with) or
    without a value."""
    if stage == "trigger" and "muting" in settings:
        return None
    if stage == "trigger":
        # Without a mute: a delay of its own.
        return ("Trigger", (delay,)) if (delay := trigger_delay(_stage(settings, stage))) else None
    if stage not in _STEPS:
        return None
    name, words = _STEPS[stage]
    parts = words(_stage(settings, stage))
    return (name, tuple(parts)) if parts else None


def shots_used(windowing: Mapping[str, Any]) -> str:
    """The shots a window stacks, by their distance from its middle: from the settings' nearest
    to their farthest."""
    near, far = windowing.get("min_distance"), windowing.get("max_distance")
    low = float(near) if isinstance(near, int | float) and near > 0 else None
    high = float(far) if isinstance(far, int | float) else None
    if low is None:
        return "any distance" if high is None else f"up to {number(high, 4)} m"
    return f"beyond {number(low, 4)} m" if high is None else span(low, high, "m", 4)


def trigger_delay(values: Mapping[str, Any]) -> str:
    """A trigger stage's delay in the card's words, "delay 2.6 ms"; "" without one."""
    trigger_time = values.get("trigger_time")
    if not isinstance(trigger_time, int | float):
        return ""
    if 0 < trigger_time < 1:
        return f"delay {number(trigger_time * 1_000)} ms"
    return f"delay {number(trigger_time)} s"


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


def _stage(settings: Mapping[str, Any], name: str) -> dict[str, Any]:
    value = settings.get(name)
    return dict(cast(Mapping[str, Any], value)) if isinstance(value, Mapping) else {}


# The methods by the names PAC's pages give them.
_METHODS = {
    "none": "none",
    "iir": "IIR",
    "fk": "FK",
    "mute": "mute",
    "onebit": "one-bit",
    "onebit_apod": "one-bit, tapered",
    "linear": "linear",
    "phase_weighted": "phase-weighted",
    "root": "root",
}


def _method(values: Mapping[str, Any]) -> list[str]:
    method = values.get("method")
    return [] if method is None else [_METHODS.get(str(method), str(method).replace("_", " "))]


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
    if values.get("method") == "none":
        return ["none"]
    return _ranges(
        values, ("min_velocity", "max_velocity", "m/s"), ("min_time", "max_time", "s")
    ) or _method(values)


def _filter(values: Mapping[str, Any]) -> list[str]:
    if values.get("method") == "none":
        return ["none"]
    return _ranges(values, ("min_frequency", "max_frequency", "Hz")) or _method(values)


def _slicing(values: Mapping[str, Any]) -> list[str]:
    return [
        *_given(values, "segment_duration", "{} s"),
        *_given(values, "segment_step", "every {} s"),
    ]


def _selection(values: Mapping[str, Any]) -> list[str]:
    if values.get("method") == "none":
        return ["none"]
    return [
        *(_given(values, "threshold", "threshold {}") or _method(values)),
        *_ranges(values, ("min_velocity", "max_velocity", "m/s")),
    ]


def _whitening(values: Mapping[str, Any]) -> list[str]:
    return [*_method(values), *_ranges(values, ("min_frequency", "max_frequency", "Hz"))]


def _dispersion(values: Mapping[str, Any]) -> list[str]:
    return _ranges(
        values, ("min_frequency", "max_frequency", "Hz"), ("min_velocity", "max_velocity", "m/s")
    )


# The steps of the records and the dispersion images, by the names the card gives them, each in
# its words.
_STEPS: dict[str, tuple[str, Callable[[Mapping[str, Any]], list[str]]]] = {
    "muting": ("Mute", _mute),
    "filtering": ("Filter", _filter),
    "slicing": ("Segments", _slicing),
    "selection": ("Segment selection", _selection),
    "whitening": ("Whitening", _whitening),
    "normalization": ("Normalization", _method),
    "stacking": ("Stacking", _method),
    "dispersion": ("Dispersion image", _dispersion),
    "image_stacking": ("Image stacking", _method),
}
