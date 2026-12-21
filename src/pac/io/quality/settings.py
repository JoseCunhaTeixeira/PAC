"""A run's settings in the run card's words, a stage each in the order the records go through
them: its name, and its step's values, its value first ("Mute": "102.5-1391 m/s"; "Shots used":
"up to 31.6 m"). A stage is the step of one of its kinds a pipeline holds, or none. And the
assistant's choices of a window's inversion, as its record says them (PACo's Choice: a setting as
the chat names it, its value, why), in a card's words."""

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from paco.assistant.record import Choice
from sigpipe.pipelines.pipeline import Pipeline
from sigpipe.pipelines.step import Step
from sigpipe.pipelines.steps.dispersion import (
    DispersionPhaseShift,
    StackImagesLinear,
    StackImagesRidgeEntropy,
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

from pac.io.quality.view import number, sentences, span

# Each part of a setting, by its name (the chat's and the assistant's record's, <holder>.<field>),
# in the words of PAC's pages: a card says with them which part the profile's other units spread
# over, and which of a setting's reasons is for which part.
PART_WORDS: dict[str, str] = {
    "windowing.min_distance_m": "nearest shot",
    "windowing.max_distance_m": "farthest shot",
    "Mute.min_time_s": "from",
    "Mute.max_time_s": "to",
    "Mute.min_velocity_m_per_s": "slowest",
    "Mute.max_velocity_m_per_s": "fastest",
    "Mute.pulse_duration_s": "signal width",
    "Mute.taper_sample_count": "taper",
    "SliceSegments.segment_duration_s": "segment",
    "SliceSegments.segment_step_s": "step",
    "DispersionPhaseShift.min_frequency_hz": "lowest frequency",
    "DispersionPhaseShift.max_frequency_hz": "highest frequency",
    "DispersionPhaseShift.min_velocity_m_per_s": "lowest velocity",
    "DispersionPhaseShift.max_velocity_m_per_s": "highest velocity",
    "DispersionPhaseShift.velocity_count": "velocity steps",
    "prior.min_shear_velocity_m_per_s": "lowest",
    "prior.max_shear_velocity_m_per_s": "highest",
}


def chosen(choices: Iterable[Choice], names: Iterable[str]) -> tuple[Choice, ...]:
    """Of the assistant's `choices`, those of the settings `names`, as the chat and the record
    name them: a holder's field (prior.max_depth_m), or a holder, any of its fields (sampling);
    the first of each setting."""
    wanted = set(names)
    found: dict[str, Choice] = {}
    for choice in choices:
        if choice.setting in wanted or choice.setting.partition(".")[0] in wanted:
            found.setdefault(choice.setting, choice)
    return tuple(found.values())


def reasons(choices: Sequence[Choice]) -> str:
    """Why the assistant made `choices`, a setting's, in a card's words: each reason once, in
    their order, after the parts it is for (PART_WORDS) where they are several; "" for none."""
    found: dict[str, list[str]] = {}
    for choice in choices:
        found.setdefault(choice.why, []).append(choice.setting)
    if len(found) <= 1:
        return next(iter(found), "")
    said: list[str] = []
    for why, settings in found.items():
        parts = " and ".join(
            dict.fromkeys(PART_WORDS[one] for one in settings if one in PART_WORDS)
        )
        said.append(f"{parts}: {why}" if parts else why)
    return sentences(said)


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
    value first ("off" for no step, as the page says it); None for a stage said with another (the
    trigger, with the mute it goes with) or without a value."""
    if key == "trigger":
        if stage_step(pipelines, "mute") is not None:
            return None
        # Without a mute: a delay of its own.
        shift = stage_step(pipelines, key)
        delay = trigger_delay(shift.model_dump() if shift is not None else {})
        return ("Trigger", (delay,)) if delay else None
    name, _, words = STAGES[key]
    step = stage_step(pipelines, key)
    parts = ["off"] if step is None else words(step.model_dump())
    return (name, tuple(parts)) if parts else None


def shots_used(near_m: float, far_m: float | None) -> str:
    """The shots a window stacks, by their distance from its middle (files.shot_distances): from
    the nearest, `near_m` (0: none), to the farthest, `far_m` (None: none)."""
    if near_m <= 0:
        return "any distance" if far_m is None else f"up to {number(far_m, 4)} m"
    if far_m is None:
        return f"beyond {number(near_m, 4)} m"
    return span(near_m, far_m, "m", 4)


def trigger_delay(values: Mapping[str, Any]) -> str:
    """A Shift's delay in the card's words, "delay 2.6 ms"; "" without one."""
    trigger_time_s = values.get("trigger_time_s")
    if not isinstance(trigger_time_s, int | float):
        return ""
    return f"delay {delays(trigger_time_s, trigger_time_s)}"


def delays(low_s: float, high_s: float) -> str:
    """Trigger delays from `low_s` to `high_s` in the card's words: "2.1-3.4 ms" under a second,
    else in seconds."""
    if 0 < high_s < 1:
        return span(low_s * 1_000, high_s * 1_000, "ms")
    return span(low_s, high_s, "s")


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
    "StackImagesRidgeEntropy": "ridge entropy",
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
    """A mute's velocities and times, then what it keeps after the slowest arrival and its taper,
    where given (the page's Signal width and Taper)."""
    return [
        *(
            _ranges(
                values,
                ("min_velocity_m_per_s", "max_velocity_m_per_s", "m/s"),
                ("min_time_s", "max_time_s", "s"),
            )
            or _method(values)
        ),
        *_given(values, "pulse_duration_s", "signal width {} s"),
        *(
            _given(values, "taper_sample_count", "taper {} samples")
            if values.get("taper_sample_count")
            else []
        ),
    ]


def _filter(values: Mapping[str, Any]) -> list[str]:
    """A filter's band, then its kind and order (the page's Order)."""
    kind = f"{_method(values)[0]}, order {values['order']}"
    return [*_ranges(values, ("min_frequency_hz", "max_frequency_hz", "Hz")), kind]


# A stack's value, by its name, as the pages say it (Root n, Power's nu).
_STACK_VALUES = {
    "root_order": "n {}",
    "coherence_power": "\u03bd {}",
    "weight_sharpness": "sharpness {}",
}


def _stacking(values: Mapping[str, Any]) -> list[str]:
    """A stack's method, then its value where it takes one."""
    return [
        *_method(values),
        *(part for key, said in _STACK_VALUES.items() for part in _given(values, key, said)),
    ]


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


def frequencies(values: Mapping[str, Any]) -> list[str]:
    """A dispersion image's frequencies, in words: "2.5-60 Hz"."""
    return _ranges(values, ("min_frequency_hz", "max_frequency_hz", "Hz"))


def velocities(values: Mapping[str, Any]) -> list[str]:
    """A dispersion image's phase velocities, its grid, in words: "1-1000 m/s"."""
    return _ranges(values, ("min_velocity_m_per_s", "max_velocity_m_per_s", "m/s"))


def _dispersion(values: Mapping[str, Any]) -> list[str]:
    return [*frequencies(values), *velocities(values)]


# The stages a card says, by their tiles' keys in the order the records go through them: each
# its name (as the Computing page titles its row), the kinds of step that fill it and its words.
type Words = Callable[[Mapping[str, Any]], list[str]]
STAGES: dict[str, tuple[str, tuple[type[Step], ...], Words]] = {
    "trigger": ("Trigger", (Shift,), _method),
    "mute": ("Signal muting", (Mute,), _mute),
    "filtering": ("Spectral filtering", (FilterIIR,), _filter),
    "slicing": ("Slicing", (SliceSegments,), _slicing),
    "selection": ("Segment selection", (SelectionFK,), _selection),
    "whitening": ("Spectral whitening", (WhitenOnebit, WhitenOnebitApodized), _whitening),
    "normalization": ("Temporal normalization", (NormalizeOnebit,), _method),
    "stacking": ("Correlation stacking", (StackLinear, StackPhaseWeighted, StackRoot), _stacking),
    "band": ("Dispersion image", (DispersionPhaseShift,), _dispersion),
    "image_stacking": (
        "Dispersion image stacking",
        (StackImagesLinear, StackImagesRoot, StackImagesRidgeEntropy),
        _stacking,
    ),
}
