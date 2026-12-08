"""The quality of a run's petrophysical inversions: which picked curves the Silex model covers
(its trained band and velocities, as the line's PetroComparison saved them), each window's soil
column and the fit of the curve it gives back to the pick by band of wavelength
(sigpipe.dataio.petro_model.measuring, as for the seismic models), against their limits. Shown
along the line at each window's middle: the petrophysics strip of Visualization, and the
selected window's card."""

import json
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

from masw.io.paths import FileUnreadable
from masw.io.quality.files import folder_path, fundamental
from masw.io.quality.inversion import FitCurve, fit_curve
from masw.io.quality.view import (
    NO_REPORT,
    Card,
    Cell,
    Overview,
    Sentence,
    Setting,
    States,
    Track,
    measured_status,
    number,
    plural,
    span,
    state_lines,
    warnings,
)
from sigpipe.algorithms.inversion.petro.catalog import RangeGap
from sigpipe.dataio.petro_model.files import MODEL_FILE, load_modeled_curve, load_petro_model
from sigpipe.dataio.petro_model.line import PetroComparison
from sigpipe.dataio.run.products import load_product
from sigpipe.dataio.run.reports import report_path, reported
from sigpipe.objects.dispersion import DispersionCurve
from sigpipe.objects.limits import SoilLimits
from sigpipe.objects.petro_model import soil_name
from sigpipe.objects.report import ModelFit, SoilReport
from sigpipe.objects.silex import SilexCard
from sigpipe.pipelines.line.folder import window_folders, xmid_of

CONFIG_FILE = "petro_inversion_config.json"  # what PAC's page inverted with
BAND_NAMES = {3: ("short", "middle", "long")}
# How a curve falls outside a model's range, in words.
GAPS: dict[RangeGap, str] = {
    "starts_late": "starts above {start:g} Hz",
    "ends_early": "ends below {end:g} Hz",
    "too_slow": "is slower than {slowest:.0f} m/s",
    "too_fast": "is faster than {fastest:.0f} m/s",
}


class SoilColumn(BaseModel):
    """A window's soils, top down, the last a half-space."""

    model_config = ConfigDict(frozen=True)

    soils: tuple[str, ...]
    thicknesses: tuple[float, ...]  # m
    coordination_numbers: tuple[float, ...]  # the grains'
    water_table_depth: float


class PetroCard(Card):
    """A window's card: its soil column, its fit, whether the model covers its curve."""

    model: str | None  # the Silex model
    column: SoilColumn | None
    curve: FitCurve | None
    fit: ModelFit | None
    gaps: tuple[RangeGap, ...]  # how its curve falls outside the model's range


def petro_overview(folder: str) -> Overview:
    """Each window at its middle: its fit against the limit, and its water table's depth."""
    run_folder = folder_path(folder)
    comparison = _comparison(run_folder)
    model, card = comparison.silex_model, comparison.card
    cells: list[Cell] = []
    states = States(none="not inverted")
    for unit in window_folders(run_folder):
        window = run_folder / unit
        x = xmid_of(unit)
        gaps = comparison.coverage.get(unit, ())
        column = _column(window)
        model_file = window / MODEL_FILE
        report = SoilReport.load(report_path(model_file)) if reported(model_file) else None
        hover = [f"xmid {number(x, 4)} m"]
        if column is None:
            states.add("none")
            cells.append(
                Cell(key=unit, x=x, status="none", hover=(*hover, "Not inverted"), modes=())
            )
            continue
        if report is None:
            status = states.add_no_report()
            hover.append(NO_REPORT.capitalize())
        else:
            status = states.add(measured_status(report.measures))
            hover += state_lines(status, report.measures)
        if gaps and card is not None:
            hover.append("Outside the model's range: " + _gaps_text(card, gaps))
        hover.append(" / ".join(column.soils) + ", top down")
        hover.append(f"Water table at {number(column.water_table_depth)} m")
        misfits = (
            [band.misfit for band in report.petro.fit.bands if band.misfit is not None]
            if report is not None
            else []
        )
        if misfits:
            hover.append(f"Misfit {max(misfits):.2f} at worst")
        cells.append(
            Cell(
                key=unit,
                x=x,
                status=status,
                hover=tuple(hover),
                value=column.water_table_depth,
                total=sum(column.thicknesses) or None,
                modes=(),
            )
        )
    inverted = sum(state != "none" for state in states.found)
    said = [
        plural(len(cells), "window"),
        *([f"soil model {model}"] if model is not None and inverted else []),
        *states.counts(),
    ]
    return Overview(
        summary=" · ".join(said),
        legend=states.legend(),
        cells=tuple(cells),
        track=Track(label="Water table (m)", short="Water table", kind="depth"),
    )


def petro_card(folder: str, xmid: float) -> PetroCard:
    run_folder = folder_path(folder)
    unit = f"xmid_{xmid:.2f}"
    window = run_folder / unit
    if not window.is_dir():
        raise ValueError(f"No window for folder={folder}, xmid={xmid}")
    limits = SoilLimits()
    comparison = _comparison(run_folder)
    model, card = comparison.silex_model, comparison.card
    curve = fundamental(window)
    gaps = comparison.coverage.get(unit, ())
    # What its files hold, shown; what only its report holds, none without it.
    column = _column(window)
    model_file = window / MODEL_FILE
    report = SoilReport.load(report_path(model_file)) if reported(model_file) else None
    metrics = report.measures if report is not None else ()
    said: list[Sentence] = []
    if card is not None and curve is not None:
        said.append(_coverage(card, curve, gaps))
    if column is None:
        said.append(Sentence(mark="info", text="Not inverted."))
    else:
        said += _column_sentences(column)
    if report is not None:
        said += _fit_sentences(report.petro.fit, limits)
        said += warnings(metrics)
    return PetroCard(
        key=unit,
        settings=_model_setting(comparison) if column is not None else (),
        status=measured_status(metrics) if report is not None else "none",
        title=f"xmid {number(xmid, 4)} m",
        sentences=tuple(said),
        measures=metrics,
        no_report=column is not None and report is None,
        model=model,
        column=column,
        curve=_curve(window, curve),
        fit=report.petro.fit if report is not None else None,
        gaps=gaps,
    )


def _column(window: Path) -> SoilColumn | None:
    """Window `window`'s soil column as its inversion saved it; None when it holds none."""
    try:
        model = load_petro_model(window)
    except ValidationError as exc:
        raise FileUnreadable(f"{window.name}/{MODEL_FILE}") from exc
    if model is None:
        return None
    return SoilColumn(
        soils=tuple(soil_name(soil) for soil in model.soils),
        thicknesses=tuple(model.thicknesses.tolist()),
        coordination_numbers=tuple(model.coordination_numbers.tolist()),
        water_table_depth=model.water_table_depth,
    )


def model_of(run_folder: Path) -> str | None:
    """The Silex model of the run's last petrophysical inversion, as PAC's configuration names
    it; None when none ran."""
    path = run_folder / CONFIG_FILE
    found: object = (
        json.loads(path.read_text(encoding="utf-8")).get("model_name") if path.exists() else None
    )
    return found if isinstance(found, str) else None


def _comparison(run_folder: Path) -> PetroComparison:
    """The Silex model of the run's soil columns, what it was trained on and how each window's
    picked curve falls outside its range, as the line saved them; none of them known when not
    saved since the run's windows changed (its card says so)."""
    return load_product(run_folder, PetroComparison) or PetroComparison()


def _model_setting(comparison: PetroComparison) -> tuple[Setting, ...]:
    """The Silex model the run's windows were inverted with, the same for them all: what it was
    trained on, and how many of the line's picked curves it covers."""
    model, card = comparison.silex_model, comparison.card
    if model is None:
        return ()
    if card is None:
        return (Setting(key="model", label="Silex model", value=model, why="", origin="you"),)
    found = list(comparison.coverage.values())
    covered = sum(1 for gaps in found if not gaps)
    counts: Counter[RangeGap] = Counter(gap for gaps in found for gap in gaps)
    start, end = card.band_needed
    slowest, fastest = card.velocities_allowed
    left_out = ", ".join(
        f"{count} {GAPS[gap].format(start=start, end=end, slowest=slowest, fastest=fastest)}"
        for gap, count in counts.most_common()
    )
    return (
        Setting(
            key="model",
            label="Silex model",
            value=model,
            detail=f"trained on {span(card.min_frequency, card.max_frequency, 'Hz')} · "
            f"{span(card.min_velocity, card.max_velocity, 'm/s')} · covers {covered} of the "
            f"{plural(len(found), 'picked curve')}",
            why=f"the others: {left_out}" if left_out else "",
            origin="you",
        ),
    )


def _coverage(card: SilexCard, curve: DispersionCurve, gaps: tuple[RangeGap, ...]) -> Sentence:
    low, high = float(curve.frequencies.min()), float(curve.frequencies.max())
    if not gaps:
        return Sentence(
            mark="pass",
            text=f"The Silex model {card.name} covers its curve, {number(low)} to "
            f"{number(high)} Hz.",
        )
    return Sentence(
        mark="warn",
        text=f"Its curve {_gaps_text(card, gaps)}: outside the range {card.name} was trained on.",
    )


def _gaps_text(card: SilexCard, gaps: tuple[RangeGap, ...]) -> str:
    start, end = card.band_needed
    slowest, fastest = card.velocities_allowed
    return " and ".join(
        GAPS[gap].format(start=start, end=end, slowest=slowest, fastest=fastest) for gap in gaps
    )


def _column_sentences(column: SoilColumn) -> list[Sentence]:
    """The soil column top down, each layer with its thickness and N; its water table."""
    layers = [
        f"{soil} {number(thickness)} m (N {number(coordination_number)})"
        for soil, thickness, coordination_number in zip(
            column.soils, column.thicknesses, column.coordination_numbers, strict=False
        )
    ]
    if len(column.soils) > len(column.thicknesses):
        layers.append(f"{column.soils[-1]} below")
    return [
        Sentence(mark="info", text=f"Soil column, top down: {', '.join(layers)}."),
        Sentence(mark="info", text=f"Water table at {number(column.water_table_depth)} m."),
    ]


def _fit_sentences(fit: ModelFit, limits: SoilLimits) -> list[Sentence]:
    """How the soil column's curve fits the pick: its worst band against the limit."""
    known = [(band.misfit, i) for i, band in enumerate(fit.bands) if band.misfit is not None]
    if not known:
        return [Sentence(mark="warn", text="Its curve could not be compared with the pick.")]
    names = BAND_NAMES.get(len(fit.bands))
    worst, at = max(known)
    limit = number(limits.max_misfit)
    if worst <= limits.max_misfit:
        return [
            Sentence(
                mark="pass", text=f"Fits its curve: misfit {worst:.2f} at worst, {limit} allowed."
            )
        ]
    where = f" at the {names[at]} wavelengths" if names else ""
    return [Sentence(mark="warn", text=f"Misfits its curve: {worst:.2f}{where}, {limit} allowed.")]


def _curve(window: Path, observed: DispersionCurve | None) -> FitCurve | None:
    return fit_curve(observed, load_modeled_curve(window)) if observed is not None else None
