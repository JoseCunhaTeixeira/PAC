"""What Visualization shows of every stage alike: one summary line, one strip of coloured cells
along the profile (a window or a shot each, its hover and its stage's one telling measure), and the
selected unit's card: its state and, folded under it, its Checks (its measures against their
limits, sigpipe's, PACo's checks of it and the facts beside them) and the settings it ran with.
The stage's modules fill them; the page draws them all alike.

Every unit is said in four levels: neutral, information (a limit for information beyond, PACo's
note), a warning (a limit beyond, PACo's mark: Beyond limits) and an error (a check refused it,
or its computing failed: Refused, Failed); its badge the highest of its rows'."""

from collections.abc import Iterable, Sequence
from typing import Literal

from paco.assistant.finishing import BY_HAND, INVERTED_BY_HAND
from paco.assistant.record import NOTES, AssistantRun, Mark, WindowCheck
from sigpipe.applications.profile.folder import XMID_MARGIN_M
from sigpipe.objects.measures.report import Measure

from pac.models.visualization import Badge, Fact, Level, Status

DASH = "\u2013"  # an en dash, between a range's ends
# A curve picked by hand counts as accepted, as one within its limits.
RANK: dict[Status, int] = {"none": 0, "pass": 1, "hand": 1, "beyond": 2, "refused": 3, "failed": 4}
# A state in words, as a badge, a legend and a summary say it.
WORDS: dict[Status, str] = {
    "pass": "within limits",
    "beyond": "beyond limits",
    "refused": "refused",
    "failed": "failed",
    "hand": "picked by hand",
    "none": "not made",
}
# A refused unit the user kept anyway, as its badge's hover says it.
KEPT = "Kept by you"
# The measures whose limit is information: a unit beyond it stays within its limits, said apart
# as information, in these words.
INFORMATION: dict[str, str] = {
    "band_at_min_frequency": "coherent band reaches the lowest frequency",
    "band_at_max_frequency": "coherent band reaches the highest frequency",
    "band_fraction_of_usable": "coherent over too little of the usable band",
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
    """A unit by its measures: beyond a limit that is not information (beyond), else within them
    (pass); none without a measure against a limit."""
    judged = [one for one in measures if one.threshold is not None]
    if not judged:
        return "none"
    beyond = [one for one in judged if not one.passed and one.name not in INFORMATION]
    return "beyond" if beyond else "pass"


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


def checked_by_paco(record: AssistantRun | None) -> bool:
    """Whether PACo's checks judged the run of `record` (its curves checked): not a run of PAC's,
    nor one PACo wrote before its checks."""
    return record is not None and bool(record.curves)


def checked(status: Status, check: WindowCheck | None, kept: bool = False) -> Badge:
    """A curve's or a model's badge, by its measures (`status`), as PACo's check of it stands
    (`check`: finishing's standing_checks, standing_models; none, unchecked), the highest of its
    rows (check_facts): refused, its refusing marks' words, unless the user took it back (`kept`:
    then beyond limits, said so); marked, beyond limits, its marks' words; its notes, as its
    measures say it. The user's since PACo saved it, said so (BY_HAND, INVERTED_BY_HAND)."""
    if check is None:
        return Badge(status=status)
    if check in (BY_HAND, INVERTED_BY_HAND):
        return Badge(status=status, why=check.marks[0].said)
    if check.verdict == "refused" and not kept:
        return Badge(status="refused", why=" ".join(one.said for one in check.marks if one.refuses))
    if check.verdict == "refused":
        return Badge(status=worst(status, "beyond"), why=KEPT)
    flags = [one.said for one in check.marks if _level(one) == "warning"]
    return (
        Badge(status=worst(status, "beyond"), why=" ".join(flags))
        if flags
        else Badge(status=status)
    )


# What PACo's checks' rows describe: a table of their own in a card's Checks.
PACO = "paco"


def check_facts(check: WindowCheck | None, kept: bool = False) -> list[Fact]:
    """PACo's marks of a curve or a model, as its check of it stands (`check`, as checked takes
    it), a row each of its table: its words, what it did, at its level (a note information, a mark
    a warning, a refusal an error, a warning once the user took it back: `kept`); none unchecked,
    nor for one the user's since PACo saved it."""
    if check is None or check in (BY_HAND, INVERTED_BY_HAND):
        return []
    facts: list[Fact] = []
    for mark in check.marks:
        level = _level(mark)
        did = {"info": "note", "warning": "marked", "error": "refused"}[level]
        if level == "error" and kept:
            level, did = "warning", "refused, kept by you"
        facts.append(Fact(label=mark.said, value=did, of=PACO, level=level))
    return facts


def _level(mark: Mark) -> Level:
    """A mark's level: a refusal an error, a note information, any other mark a warning."""
    if mark.refuses:
        return "error"
    return "info" if mark.check in NOTES else "warning"


def information(measures: Iterable[Measure]) -> tuple[str, ...]:
    """The names of `measures` whose limit is information, once each, in their order: beyond it,
    a row of information, the unit within its limits."""
    return tuple(dict.fromkeys(one.name for one in measures if one.name in INFORMATION))


def state_lines(status: Status, measures: Iterable[Measure] = (), why: str = "") -> list[str]:
    """A unit's state on its cell's hover, as its badge says it, then why (its badge's hover);
    its measures beyond a limit for information, a line of their own."""
    lines = [capitalized(WORDS[status])] if status != "none" else []
    return lines + ([why] if why else []) + information_lines(measures)


def information_lines(measures: Iterable[Measure]) -> list[str]:
    """A unit's measures beyond a limit for information, as a hover says them: a line, or none."""
    found = informed(measures)
    return [f"For information: {', '.join(found)}"] if found else []


class States:
    """A stage's units' states (or one of their parts'), said alike on every run: its legend (the
    states on its profile) and its summary's counts. `none`: the words of a unit without a result.
    A unit saved without its report is none too, said so (NO_REPORT)."""

    ORDER: tuple[Status, ...] = ("pass", "beyond", "refused", "failed", "hand", "none")

    def __init__(self, none: str) -> None:
        self.words: dict[Status, str] = {**WORDS, "none": none}
        self.found: list[Status] = []
        self.no_report = 0  # of the units none, those saved without their report

    def add[S: Status](self, state: S) -> S:
        self.found.append(state)
        return state

    def add_no_report(self) -> Literal["none"]:
        """A unit saved without its report."""
        self.no_report += 1
        return self.add("none")

    def legend(self) -> dict[Status, str]:
        """What each colour on the profile says: the states its units are in."""
        words = dict(self.words)
        if self.no_report:
            alone = self.found.count("none") == self.no_report
            words["none"] = NO_REPORT if alone else f"{words['none']} or {NO_REPORT}"
        return {state: words[state] for state in self.ORDER if state in self.found}

    def counts(self) -> list[str]:
        """How many units are in each state, in the legend's words: "47 within limits"."""
        counts: dict[Status, int] = {state: self.found.count(state) for state in self.ORDER}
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
    return f"xmid {_metres(xmid_m)} m"


def windows_text(xmids_m: Sequence[float], profile_xmids_m: Sequence[float] = ()) -> str:
    """Windows' places as a run's history says them: one's xmid ("xmid 2.5 m"), several's from the
    first to the last, with their count ("xmid 2.5-5.5 m (2 windows)"), among the profile's windows
    (`profile_xmids_m`) between them where they leave some out ("xmid 2.5-8.5 m (2 of 3
    windows)")."""
    if len(xmids_m) == 1:
        return xmid_text(xmids_m[0])
    low, high = min(xmids_m), max(xmids_m)
    ends = f"{_metres(low)}{DASH}{_metres(high)}"
    between = sum(low - XMID_MARGIN_M <= one <= high + XMID_MARGIN_M for one in profile_xmids_m)
    if between > len(xmids_m):
        return f"xmid {ends} m ({len(xmids_m)} of {plural(between, 'window')})"
    return f"xmid {ends} m ({plural(len(xmids_m), 'window')})"


def _metres(xmid_m: float) -> str:
    """An xmid in metres as xmid_text says it."""
    text = f"{xmid_m:,.3f}".rstrip("0").rstrip(".")
    return text.replace(",", THOUSANDS if abs(xmid_m) >= 10_000 else "")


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
