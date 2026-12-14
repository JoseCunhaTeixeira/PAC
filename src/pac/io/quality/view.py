"""What Visualization shows of every stage alike: one summary line, one strip of coloured cells
along the line (a window or a shot each, its hover and its stage's one telling measure), and the
selected unit's card: its state, a few sentences each with its badge, and folded under them its
measures against their limits (sigpipe's) and the settings it ran with. The stage's modules fill
them; the page draws them all alike."""

from collections.abc import Iterable
from typing import Literal

from sigpipe.objects.measures.report import Measure

from pac.models.visualization import PartState, Sentence, Status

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
    "band_at_min_frequency": "coherent band reaches the lowest frequency",
    "band_at_max_frequency": "coherent band reaches the highest frequency",
    "band_fraction_of_usable": "coherent band narrower than the usable band",
    "competing_ridges": "competing ridges",
    "aliased_fraction": "aliased points",
    "beyond_reach_fraction": "points beyond the window's reach",
    "trend": "inverse dispersion",
    "trigger_error_s": "trigger error",
    "acceptance": "moves accepted out of range",
}


# A unit saved without its report (a run from before its units' reports, or a unit written
# again since): its state's words.
NO_REPORT = "no report"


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


def sentences(parts: Iterable[str]) -> str:
    """Parts said one after another, "" left out: joined by ". ", each after the first with its
    capital (a card capitalizes the first)."""
    said = [part for part in parts if part]
    return ". ".join([*said[:1], *(capitalized(part) for part in said[1:])])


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


def xmid_text(xmid_m: float) -> str:
    """A window's place as every page says it: "xmid 103.25 m", to the millimetre (windows half a
    receiver spacing apart, float sums rounded), without trailing zeros, its thousands as SI writes
    them (the front end's xmidText)."""
    text = f"{xmid_m:,.3f}".rstrip("0").rstrip(".")
    return f"xmid {text.replace(',', THOUSANDS if abs(xmid_m) >= 10_000 else '')} m"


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
