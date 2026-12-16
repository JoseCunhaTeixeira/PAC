"""The quality of a run's dispersion images and picks, as sigpipe measured them (each unit's report,
beside it): each window's image (sigpipe.algorithms.measures.image: the coherent band, peaks on the
grid's edges, competing ridges; on a passive or passive-active line its stacked correlations and
their fk selection with it) and its picked mode 0 (sigpipe.algorithms.measures.curve), against their
limits (a mode 0 picked by hand, as it is: the user's, not judged); each picked curve's points
and band, and who picked each: automatically, or a person by hand in PAC; and what the window was
made with (units.unit_settings). A run PACo checked: each curve as PACo's check of it stands (finishing's standing_checks: refused unless the user took it back,
the user's once changed since). Shown along the line at each window's middle: the dispersion
strip of Visualization; and the selected window's card, what its image and curves hold, their
badges and its settings."""

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

from paco.assistant.finishing import standing_checks
from paco.assistant.record import AssistantRun, WindowCheck, read_assistant_record
from sigpipe.applications.line.folder import (
    IMAGE_FILE,
    load_selection,
    spectra_files,
    window_stacks,
    xmid_of,
)
from sigpipe.applications.line.picking import CURVES_FILE, load_curves
from sigpipe.objects.dispersion.dispersion import DispersionCurve, mode_name
from sigpipe.objects.measures.report import (
    CurveReport,
    ImageReport,
    Measure,
    SignalReport,
    report_path,
    reported,
)
from sigpipe.objects.records.selection import Selection
from sigpipe.objects.records.spectra import TraceSpectra
from sigpipe.objects.records.stream import Stream

from pac.bookkeeping.history import read_changes
from pac.bookkeeping.origin import PICKED, Origin, curve_origin, pick_origin
from pac.io.paths import run_path, window_path
from pac.io.quality.files import run_windows
from pac.io.quality.records import gather_of
from pac.io.quality.units import unit_settings
from pac.io.quality.view import (
    NO_REPORT,
    WORDS,
    States,
    checked,
    checked_by_paco,
    informed,
    measured_status,
    number,
    plural,
    span,
    warnings,
    worst,
    xmid_text,
)
from pac.models.visualization import (
    Badge,
    Cell,
    DispersionCard,
    Mark,
    Overview,
    PartLegend,
    RecordGather,
    Sentence,
    Status,
    Track,
    WindowReports,
)

# A mode's label the images leave open: the next best labelling of the line costs less than this
# more (about one point's disagreement with a neighbour).
OPEN_MARGIN = 1.0


def _window_reports(window: Path, picked: bool) -> WindowReports:
    """Window `window`'s reports; `picked`: its mode 0 picked."""
    image_file = window / IMAGE_FILE
    stack_files = window_stacks(window)
    curves_file = window / CURVES_FILE
    image = ImageReport.load(report_path(image_file)) if reported(image_file) else None
    stacks = tuple(SignalReport.load(report_path(path)) for path in stack_files if reported(path))
    mode_0 = CurveReport.load(report_path(curves_file)) if reported(curves_file) else None
    return WindowReports(
        image=image,
        stacks=stacks,
        mode_0=mode_0,
        no_report=(image is None and image_file.exists())
        or len(stacks) < len(stack_files)
        or (mode_0 is None and picked),
    )


def dispersion_overview(folder: str) -> Overview:
    """Each window at its middle: its image and its mode 0 apart, each by its measures against
    their limits (a mode 0 picked by hand, as it is), the curve as PACo's check of it stands
    (_curve_badge), and the longest wavelength it picked."""
    run_folder = run_path(folder)
    record = read_assistant_record(run_folder)
    standing = standing_checks(run_folder, record) if checked_by_paco(record) else None
    cells: list[Cell] = []
    # Each part's states, and each window's, window by window.
    images = States(none="not made")
    curves = States(none="not picked")
    windows = States(none="not picked")
    pickers: Counter[Origin] = Counter()
    for unit in run_windows(folder):
        window = run_folder / unit
        found = load_curves(window)
        mode_0 = next((one for one in found if one.mode == 0), None)
        modes = tuple(one.mode for one in found)
        picked_by = pick_origin(window, found)
        if picked_by is not None:
            pickers[picked_by] += 1
        reports = _window_reports(window, mode_0 is not None)
        hover = [xmid_text(xmid_of(unit))]
        parts: tuple[Status, ...] = ()
        if reports.no_report:
            status = windows.add_no_report()
            hover.append(NO_REPORT.capitalize())
        else:
            image = _image_status(reports)
            curve = (
                _curve_badge(unit, reports.mode_0, picked_by, (record, standing))
                if mode_0 is not None
                else Badge(status="none")
            )
            parts = (images.add(image), curves.add(curve.status))
            status = windows.add(_status(image, curve.status))
            # Its image and its curve apart, as its cell's parts, then its curve's figures.
            hover += _part_lines("Image", image, reports.image_measures)
            hover += _part_lines(
                "Curve", curve.status, _judged(reports.mode_0, picked_by), curve.why
            )
        wavelengths_m = _wavelengths(reports.mode_0)
        longest_wavelength_m = wavelengths_m[1] if wavelengths_m is not None else None
        if mode_0 is not None:
            hover.append(f"{mode_name(mode_0.wave_type, mode_0.mode)}: {_points(mode_0)}")
        if longest_wavelength_m is not None:
            hover.append(f"λmax / 2 = {number(longest_wavelength_m / 2)} m")
        if len(modes) > 1:
            hover.append(
                f"Also picked: {', '.join(mode_name(one.wave_type, one.mode) for one in found[1:])}"
            )
        cells.append(
            Cell(
                key=unit,
                x_m=xmid_of(unit),
                status=status,
                hover=tuple(hover),
                value=longest_wavelength_m,
                parts=parts,
                modes=modes,
            )
        )
    said = [
        plural(len(cells), "window"),
        *(f"{count} picked {PICKED[origin]}" for origin, count in pickers.items()),
        *windows.counts(),
    ]
    legends = (("Image", images), ("Curve", curves))
    return Overview(
        summary=" · ".join(said),
        legend={},
        cells=tuple(cells),
        parts=tuple(PartLegend(title=title, legend=states.legend()) for title, states in legends),
        track=Track(label="Longest wavelength picked (m)", short="λmax", kind="value"),
    )


def _part_lines(
    part: str, state: Status, measures: Iterable[Measure] = (), why: str = ""
) -> list[str]:
    """One of a window's parts on its cell's hover, as its legend says it: its state, then why
    (its badge's hover); its measures' warnings, a line of their own."""
    if state == "none":
        return [f"{part}: {'not picked' if part == 'Curve' else 'not made'}"]
    lines = [f"{part}: {WORDS[state]}", *([why] if why else [])]
    if found := informed(measures):
        lines.append(f"Warning: {', '.join(found)}")
    return lines


def _judged(report: CurveReport | None, picked_by: Origin | None) -> tuple[Measure, ...]:
    """The measures a window's mode 0 is judged by, as its report holds them: none without it,
    nor for a curve picked by hand, as it is."""
    return report.measures if report is not None and picked_by != "hand" else ()


def _image_status(reports: WindowReports) -> Status:
    """A window's image by its measures against their limits; none when not made."""
    return measured_status(reports.image_measures) if reports.image is not None else "none"


def _curve_badge(
    unit: str,
    report: CurveReport | None,
    picked_by: Origin | None,
    checks: tuple[AssistantRun | None, Mapping[str, WindowCheck] | None],
) -> Badge:
    """Window `unit`'s picked mode 0 as its badge says it: picked by hand (`picked_by`), as it is
    (the user's, not judged); else by its measures (its `report`'s), as PACo's check of it stands
    (`checks`: the run's record and standing_checks'), refused unless the user took it back."""
    if picked_by == "hand":
        return Badge(status="hand")
    status = measured_status(_judged(report, picked_by))
    record, standing = checks
    if record is None or standing is None:
        return Badge(status=status)
    return checked(status, standing.get(unit), unit in record.taken_back)


def _status(image: Status, curve: Status) -> Status:
    """A window as one state: a curve picked by hand, as it is, its image's state kept (within
    limits without one); without a curve, none; else the worse of its image and its curve."""
    if curve == "hand":
        return "pass" if image == "none" else image
    return "none" if curve == "none" else worst(image, curve)


def _image_sentences(image: ImageReport | None) -> list[Sentence]:
    """What a window's image report says of it: the band where it is coherent (its measures,
    the fraction of its columns coherent, in its table)."""
    if image is None:
        return [Sentence(mark="fail", text="No dispersion image.")]
    if image.coherent_band_hz is None:
        return [Sentence(mark="warn", text="No coherent band in its dispersion image.")]
    return [
        Sentence(
            mark="info",
            text=f"Its dispersion image is coherent from {number(image.coherent_band_hz[0])} to "
            f"{number(image.coherent_band_hz[1])} Hz.",
        )
    ]


def _wavelengths(mode_0: CurveReport | None) -> tuple[float, float] | None:
    """The shortest and the longest wavelength of a window's mode 0, as sigpipe measured it (its
    points by wavelength); None where it did not (no report, too few points)."""
    if mode_0 is None or mode_0.wavelengths_m is None:
        return None
    return float(mode_0.wavelengths_m[0]), float(mode_0.wavelengths_m[-1])


def dispersion_card(folder: str, xmid_m: float) -> DispersionCard:
    window = window_path(folder, xmid_m)
    unit = window.name
    record = read_assistant_record(window.parent)
    standing = standing_checks(window.parent, record, (unit,)) if checked_by_paco(record) else None
    curves = load_curves(window)
    mode_0 = next((one for one in curves if one.mode == 0), None)
    picked_by = pick_origin(window, curves)
    origins: dict[int, Origin] = {curve.mode: curve_origin(window, curve) for curve in curves}
    reports = _window_reports(window, mode_0 is not None)
    title = xmid_text(xmid_m)
    # What its files hold, shown; what only its reports hold, none without them.
    said = [] if reports.no_report else _image_sentences(reports.image)
    said += _picks(curves, picked_by, None if reports.no_report else reports.mode_0, origins)
    automatic = [curve for curve in curves if origins[curve.mode] == "auto"]
    said += _labels(_latest_labels(window, automatic))
    if not reports.no_report:
        said += warnings(reports.image_measures)
        said += warnings(_judged(reports.mode_0, picked_by))
    mode_0_report = None if reports.no_report else reports.mode_0
    return DispersionCard(
        key=unit,
        status="none",
        title=title,
        sentences=tuple(said),
        no_report=reports.no_report,
        settings=unit_settings(folder, unit),
        image_status="none" if reports.no_report else _image_status(reports),
        curve_badges={
            mode_name(mode_0.wave_type, mode_0.mode): _curve_badge(
                unit, mode_0_report, picked_by, (record, standing)
            )
        }
        if mode_0 is not None
        else {},
    )


def _points(curve: DispersionCurve) -> str:
    """A curve's points and band, as its file holds them: "53 points, 6-41.5 Hz"."""
    return f"{plural(len(curve.frequencies_hz), 'point')}, {span(*curve.frequency_band_hz, 'Hz')}"


def _picks(
    curves: Sequence[DispersionCurve],
    picked_by: Origin | None,
    mode_0: CurveReport | None,
    origins: Mapping[int, Origin],
) -> list[Sentence]:
    """What was picked and how (`picked_by`: the first curve's; each higher mode's, `origins`, by
    its mode); with its mode 0's report (`mode_0`), the wavelengths it spans and where they may
    alias."""
    if not curves:
        return [Sentence(mark="info", text="Not picked.")]
    first, *others = curves
    # The pick's state as its sentence's mark: beyond its limits, a warning.
    marks: dict[Status, Mark] = {"pass": "pass", "note": "warn"}
    mark = marks.get(measured_status(_judged(mode_0, picked_by)), "info")
    named = mode_name(first.wave_type, first.mode)
    said = [
        Sentence(mark=mark, text=f"{named} picked {PICKED[picked_by or 'hand']}: {_points(first)}.")
    ]
    if (wavelengths_m := _wavelengths(mode_0)) is not None:
        shortest_wavelength_m, longest_wavelength_m = wavelengths_m
        said.append(
            Sentence(
                mark="info",
                text=f"Its wavelengths go from {number(shortest_wavelength_m)} to "
                f"{number(longest_wavelength_m)} m (λmax / 2 = "
                f"{number(longest_wavelength_m / 2)} m).",
            )
        )
    if mode_0 is not None and mode_0.min_wavelength_m is not None:
        said.append(
            Sentence(
                mark="info",
                text=f"Under {number(mode_0.min_wavelength_m)} m, wavelengths may alias at this "
                "receiver spacing.",
            )
        )
    grouped: dict[str, list[DispersionCurve]] = {}
    for one in others:
        how = "by hand" if origins.get(one.mode) == "hand" else "automatically"
        grouped.setdefault(how, []).append(one)
    for how, modes in grouped.items():
        said.append(
            Sentence(
                mark="info",
                text=f"Also picked {how}: "
                + ", ".join(
                    f"{mode_name(one.wave_type, one.mode)} ({_points(one)})" for one in modes
                )
                + ".",
            )
        )
    return said


def _latest_labels(
    window: Path, automatic: Sequence[DispersionCurve]
) -> dict[str, Mapping[str, Any]]:
    """What the window's latest labelling of the line's modes (PAC's Auto-pick) said of each of
    its `automatic` curves' modes, by the mode's name (as the labelling records it): its band, its
    margin."""
    found = [
        (change.at, cast(dict[str, Mapping[str, Any]], modes))
        for change in (read_changes(window) if window.is_dir() else ())
        if change.stage == "picking"
        and change.how == "auto"
        and isinstance(labels := change.inputs.get("labels"), dict)
        and isinstance(modes := cast(dict[str, Any], labels).get("modes"), dict)
    ]
    latest = max(found, key=lambda one: one[0])[1] if found else {}
    names = [mode_name(curve.wave_type, curve.mode) for curve in automatic]
    return {name: latest[name] for name in names if name in latest}


def _labels(labels: Mapping[str, Mapping[str, Any]]) -> list[Sentence]:
    """The line's labels of the window's automatic curves: each mode's band and margin (how much
    worse the next best labelling is), a label the images leave open said apart. A band a record
    holds no end of is said not recorded, none made up."""
    if not labels:
        return []
    parts: list[str] = []
    open_: list[str] = []
    for label, said in labels.items():
        low, high = said.get("min_frequency_hz"), said.get("max_frequency_hz")
        where = (
            f"at {span(float(low), float(high), 'Hz', 4)}"
            if isinstance(low, int | float) and isinstance(high, int | float)
            else "with no band recorded"
        )
        value = said.get("margin")
        if isinstance(value, int | float):
            parts.append(f"{label} {where} (margin {number(value)})")
            if value < OPEN_MARGIN:
                open_.append(label)
        else:
            parts.append(f"{label} {where}")
    sentences = [
        Sentence(
            mark="info",
            text="Modes labeled along the line: " + ", ".join(parts) + ".",
            detail="Margin: how much worse the next best labeling is\n"
            "It gives one piece of the line another mode",
        )
    ]
    if open_:
        sentences.append(
            Sentence(
                mark="warn",
                text=f"{', '.join(open_)}: the images leave the label open (margin under "
                f"{number(OPEN_MARGIN)}). Relabel by hand in Dispersion picking.",
            )
        )
    return sentences


def window_selection(folder: str, xmid_m: float) -> Selection:
    """Window `xmid_m`'s fk segment selection as its job saved it (a passive window with the fk
    selection on); a ValueError else."""
    found = load_selection(window_path(folder, xmid_m))
    if found is None:
        raise ValueError(f"Run {folder} has no saved FK selection for xmid {xmid_m} m.")
    return found


def window_spectra(folder: str, xmid_m: float, stack: int = 0) -> TraceSpectra:
    """The spectra of stack `stack` (from 0, in window_stacks' order) of the stacked correlations
    window `xmid_m`'s image was made of (passive and passive-active), as its job saved them beside
    it (spectra_files'); a ValueError where it holds no such stack or saved none."""
    stacks = window_stacks(window_path(folder, xmid_m))
    path = spectra_files(stacks[stack])[0] if 0 <= stack < len(stacks) else None
    if path is None or not path.exists():
        raise ValueError(f"Run {folder} has no saved spectra for stack {stack} at xmid {xmid_m} m.")
    return TraceSpectra.load(path)


def window_gathers(folder: str, xmid_m: float, norm: str = "trace") -> list[RecordGather]:
    """The stacked correlations window `xmid_m`'s image was made of (passive and passive-active:
    its Stream_*.hdf5, a stack each geometry, in the order sigpipe saved them), each as the wiggle
    plot takes it, the whole of it, on its own virtual source (a passive-active window's far stack
    on its last receiver, its traces each at its receiver), named by its file. None in an active
    window: a ValueError."""
    paths = window_stacks(window_path(folder, xmid_m))
    if not paths:
        raise ValueError(f"Run {folder} has no stacked correlations for xmid {xmid_m} m.")
    return [gather_of(Stream.load(path), path.name, norm) for path in paths]
