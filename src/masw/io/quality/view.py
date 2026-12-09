"""What Visualization shows of every stage alike: one summary line, one strip of coloured cells
along the line (a window or a shot each, its hover and its stage's one telling measure), and the
selected unit's card: its state, a few sentences each with its badge, and folded under them its
measures against their limits (sigpipe's) and the settings it ran with. The stage's modules fill
them; the page draws them all alike."""

from collections.abc import Iterable
from typing import Literal

from pydantic import BaseModel, ConfigDict

from sigpipe.objects.measures.report import Measure

# A unit's state, read from its measures against their limits (sigpipe's): within them (pass),
# beyond one (note), failed or left out (fail), without a result (none).
type Status = Literal["pass", "note", "fail", "none"]
# A part of a unit said apart (a window's image, its curve): its state, or picked by hand.
type PartState = Literal["pass", "note", "fail", "none", "hand"]
# A sentence's badge: within the limits, a warning, a failure, or what was done, unjudged.
type Mark = Literal["pass", "warn", "fail", "info"]
# Who set a setting: the user (PAC's form, or their request), or the preset's default.
# Who set a setting: the user, PACo's workflow (in a run it made), or the preset.
type SetBy = Literal["you", "workflow", "default"]

DASH = "\u2013"  # an en dash, between a range's ends
RANK: dict[Status, int] = {"none": 0, "pass": 1, "note": 2, "fail": 3}
# A state in words, as a badge, a legend and a summary say it.
WORDS: dict[PartState, str] = {
    "pass": "within limits",
    "note": "beyond limits",
    "fail": "failed",
    "none": "not made",
    "hand": "picked by hand",
}
# The measures whose limit is information: a unit beyond it stays within its limits, a warning
# said apart, in these words.
INFORMATION: dict[str, str] = {
    "band_at_fmin": "coherent band at the lowest frequency",
    "band_at_fmax": "coherent band at the highest frequency",
    "band_fraction_of_usable": "coherent band narrower than the usable band",
    "competing_ridges": "second ridge",
    "aliased_points": "points in the aliasing zone",
    "beyond_reach_points": "points beyond the window's reach",
    "trend": "inverse dispersion",
    "trigger_error_s": "trigger off",
    "acceptance": "moves accepted out of range",
}


class Setting(BaseModel):
    """A value a stage ran with, and why."""

    model_config = ConfigDict(frozen=True)

    key: str
    label: str
    value: str  # what to read first: "6 m"
    details: tuple[str, ...] = ()  # its other parameters, a line each: "every 3 receivers"
    why: str
    origin: SetBy | None  # None: no one to name (nothing made yet, or what a run left out)


class Part(BaseModel):
    """One of a unit's parts said apart (a window's image, its curve), and its state."""

    model_config = ConfigDict(frozen=True)

    label: str  # "image", "curve"
    state: PartState


class PartLegend(BaseModel):
    """What one of the cells' parts says: what it is, and each of its states present."""

    model_config = ConfigDict(frozen=True)

    title: str
    legend: dict[PartState, str]


class Cell(BaseModel):
    """One unit on the strip: a window at its middle, or a record at its shot."""

    model_config = ConfigDict(frozen=True)

    key: str  # the window's folder (xmid_<x>) or the record's file name
    x_m: float | None  # along the line; None: a record without a source (passive)
    status: Status
    hover: tuple[str, ...]  # a few key numbers, in words
    value: float | None = None  # the stage's telling measure
    total: float | None = None  # what the measure is read against (the model's depth)
    # Its parts' states, top down, in the order of the overview's parts; none: `status`.
    parts: tuple[PartState, ...] = ()
    # The modes picked in it (a window, the dispersion stage), by number, in order: 0, 1...;
    # none in a stage that picks none.
    modes: tuple[int, ...]


class Track(BaseModel):
    """The strip's one measure along the line, drawn under the cells."""

    model_config = ConfigDict(frozen=True)

    label: str
    short: str  # the label beside the strip: a word or two
    kind: Literal["value", "depth"]  # dots against a limit, or bars down from the surface
    limit: float | None = None
    bound: Literal["min", "max"] | None = None


class Sentence(BaseModel):
    """One line of a card."""

    model_config = ConfigDict(frozen=True)

    mark: Mark
    text: str
    detail: str = ""  # the whole of it, on hover, when the text is its short form


# A unit saved without its report (a run from before its units' reports, or a unit written
# again since): its state's words.
NO_REPORT = "no report"


class Overview(BaseModel):
    """A stage's units along the line."""

    model_config = ConfigDict(frozen=True)

    summary: str
    legend: dict[PartState, str]  # what each colour says here
    cells: tuple[Cell, ...]
    parts: tuple[PartLegend, ...] = ()  # the cells' parts, when they say them apart
    track: Track | None = None


class Card(BaseModel):
    """The selected unit's card: its state, a title, a few sentences, and folded under them its
    measures and the settings it ran with."""

    model_config = ConfigDict(frozen=True)

    key: str
    status: Status
    title: str
    sentences: tuple[Sentence, ...]
    # Its measures against their limits (sigpipe's), each saying what it describes (`of`).
    measures: tuple[Measure, ...] = ()
    # Saved without its report: what its files hold shown, what only its report holds not (the
    # run's Measure saves it).
    no_report: bool = False
    parts: tuple[Part, ...] = ()  # its parts said apart, as its cell's: for its badges
    settings: tuple[Setting, ...] = ()


def worst(*statuses: Status) -> Status:
    ranked = sorted(statuses, key=lambda status: RANK[status])
    return ranked[-1] if ranked else "none"


def measured_status(measures: Iterable[Measure]) -> Status:
    """A unit by its measures: beyond a limit that is not information (note), else within them
    (pass); none without a measure against a limit."""
    judged = [one for one in measures if one.threshold is not None]
    if not judged:
        return "none"
    beyond = [one for one in judged if not one.passed and one.name not in INFORMATION]
    return "note" if beyond else "pass"


def informed(measures: Iterable[Measure]) -> list[str]:
    """The words of a unit's measures beyond a limit that is information, once each, in the
    measures' order."""
    return list(
        dict.fromkeys(
            INFORMATION[one.name]
            for one in measures
            if one.threshold is not None and not one.passed and one.name in INFORMATION
        )
    )


def warnings(measures: Iterable[Measure]) -> tuple[Sentence, ...]:
    """A unit's measures beyond a limit that is information, as its card's warnings."""
    return tuple(Sentence(mark="warn", text=f"{capitalized(said)}.") for said in informed(measures))


def state_lines(status: Status, measures: Iterable[Measure] = ()) -> list[str]:
    """A unit's state on its cell's hover, as its badge says it; its warnings, a line of their
    own."""
    lines = [capitalized(WORDS[status])] if status in ("pass", "note") else []
    if found := informed(measures):
        lines.append(f"Warning: {', '.join(found)}")
    return lines


class States:
    """A stage's units' states (or one of their parts'), said alike on every run: its legend (the
    states on its line) and its summary's counts. `none`: the words of a unit without a result;
    `failed`: of one that failed (a record failed to preprocess, or left out). A unit saved
    without its report is none too, said so (NO_REPORT)."""

    ORDER: tuple[PartState, ...] = ("pass", "note", "fail", "hand", "none")

    def __init__(self, none: str, failed: str = "failed") -> None:
        self.words: dict[PartState, str] = {**WORDS, "none": none, "fail": failed}
        self.found: list[PartState] = []
        self.no_report = 0  # of the units none, those saved without their report

    def add[S: PartState](self, state: S) -> S:
        self.found.append(state)
        return state

    def add_no_report(self) -> Literal["none"]:
        """A unit saved without its report."""
        self.no_report += 1
        return self.add("none")

    def legend(self) -> dict[PartState, str]:
        """What each colour on the line says: the states its units are in."""
        words = dict(self.words)
        if self.no_report:
            alone = self.found.count("none") == self.no_report
            words["none"] = NO_REPORT if alone else f"{words['none']} or {NO_REPORT}"
        return {state: words[state] for state in self.ORDER if state in self.found}

    def counts(self) -> list[str]:
        """How many units are in each state, in the legend's words: "47 within limits"; a
        curve picked by hand left out, said by who picked it."""
        counts: dict[PartState, int] = {
            state: self.found.count(state) for state in self.ORDER if state != "hand"
        }
        counts["none"] -= self.no_report
        said = [f"{count} {self.words[state]}" for state, count in counts.items() if count]
        return said + ([f"{self.no_report} without a report"] if self.no_report else [])


def capitalized(text: str) -> str:
    return text[:1].upper() + text[1:]


# The thousands apart as SI writes them: a narrow space from five digits on, none in four.
THOUSANDS = "\u202f"


def grouped(value: int) -> str:
    """A whole number as SI writes it: 1000, 12 500."""
    text = f"{value:,}"
    return text.replace(",", THOUSANDS if abs(value) >= 10_000 else "")


def number(value: float, digits: int = 3) -> str:
    """`value` with about `digits` significant digits, its thousands as SI writes them: 1000;
    12 500; 0.52; 27.7."""
    if value == 0:
        return "0"
    if abs(value) >= 10 ** (digits - 1):
        return grouped(round(value))
    text = f"{value:.{digits}g}"
    return text if "e" not in text else f"{value:.2f}"


def span(low: float, high: float, unit: str, digits: int = 3) -> str:
    """A range in words, its ends joined by an en dash: "12-60 Hz"; one value when both ends
    agree."""
    said = number(low, digits)
    if number(high, digits) != said:
        said += f"{DASH}{number(high, digits)}"
    return f"{said} {unit}".rstrip()


def receivers(count: int, spacing_m: float, length: bool = True) -> str:
    """Receivers with what they span: "21 receivers (30 m)" for a window's length (`length`: the
    first to the last), "1 receiver (1.5 m)" for a step."""
    metres = (count - 1) * spacing_m if length else count * spacing_m
    return f"{plural(count, 'receiver')} ({number(metres, 4)} m)"


def plural(count: int, word: str, many: str | None = None) -> str:
    """ "1 window", "3 windows"."""
    return f"{grouped(count)} {word if count == 1 else many or word + 's'}"
