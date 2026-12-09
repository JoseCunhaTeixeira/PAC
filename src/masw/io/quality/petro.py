"""The quality of a run's petrophysical inversions: which picked curves the Silex model covers
(its trained band and velocities, as the line's PetroComparison saved them), each window's soil
column and the fit of the curve it gives back to the pick by band of wavelength
(sigpipe.applications.line.petro, as for the seismic models), against their limits. Shown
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
from sigpipe.applications.line.folder import window_folders, xmid_of
from sigpipe.applications.line.petro import (
    MODEL_FILE,
    PetroComparison,
    load_modeled_curve,
    load_petro_model,
)
from sigpipe.applications.line.products import load_product
from sigpipe.figures.style import soil_colors
from sigpipe.objects.dispersion.dispersion import DispersionCurve
from sigpipe.objects.grounds.petro_model import soil_name
from sigpipe.objects.inversion.silex import RangeGap, SilexCard
from sigpipe.objects.measures.limits import SoilLimits
from sigpipe.objects.measures.report import ModelFit, SoilReport, report_path, reported

CONFIG_FILE = "petro_inversion_config.json"  # what PAC's page inverted with
BAND_NAMES = {3: ("short", "middle", "long")}
# How a curve falls outside a model's range, in words.
GAPS: dict[RangeGap, str] = {
    "starts_late": "starts above {start_hz:g} Hz",
    "ends_early": "ends below {end_hz:g} Hz",
    "too_slow": "is slower than {slowest_m_per_s:.0f} m/s",
    "too_fast": "is faster than {fastest_m_per_s:.0f} m/s",
}


class SoilColumn(BaseModel):
    """A window's soils, top down, the last a half-space (their names, sigpipe's soil_name's),
    and their legend (`soil_colors`: sigpipe's soil_colors of them, each soil's colour)."""

    model_config = ConfigDict(frozen=True)

    soils: tuple[str, ...]
    soil_colors: dict[str, str]
    thicknesses_m: tuple[float, ...]
    coordination_numbers: tuple[float, ...]  # the grains'
    water_table_depth_m: float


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
    card = comparison.card
    cells: list[Cell] = []
    states = States(none="not inverted")
    for unit in window_folders(run_folder):
        window = run_folder / unit
        xmid_m = xmid_of(unit)
        gaps = comparison.coverage.get(unit, ())
        column = _column(window)
        model_file = window / MODEL_FILE
        report = SoilReport.load(report_path(model_file)) if reported(model_file) else None
        hover = [f"xmid {number(xmid_m, 4)} m"]
        if column is None:
            states.add("none")
            cells.append(
                Cell(key=unit, x_m=xmid_m, status="none", hover=(*hover, "Not inverted"), modes=())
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
        hover.append(f"Water table at {number(column.water_table_depth_m)} m")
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
                x_m=xmid_m,
                status=status,
                hover=tuple(hover),
                value=column.water_table_depth_m,
                total=sum(column.thicknesses_m) or None,
                modes=(),
            )
        )
    inverted = sum(state != "none" for state in states.found)
    said = [
        plural(len(cells), "window"),
        *([f"soil model {card.name}"] if card is not None and inverted else []),
        *states.counts(),
    ]
    return Overview(
        summary=" · ".join(said),
        legend=states.legend(),
        cells=tuple(cells),
        track=Track(label="Water table (m)", short="Water table", kind="depth"),
    )


def petro_card(folder: str, xmid_m: float) -> PetroCard:
    run_folder = folder_path(folder)
    unit = f"xmid_{xmid_m:.2f}"
    window = run_folder / unit
    if not window.is_dir():
        raise ValueError(f"No window for folder={folder}, xmid={xmid_m}")
    limits = SoilLimits()
    comparison = _comparison(run_folder)
    card = comparison.card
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
        title=f"xmid {number(xmid_m, 4)} m",
        sentences=tuple(said),
        measures=metrics,
        no_report=column is not None and report is None,
        model=card.name if card is not None else None,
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
    soils = tuple(soil_name(soil) for soil in model.soils)
    return SoilColumn(
        soils=soils,
        soil_colors=soil_colors(soils),
        thicknesses_m=tuple(model.thicknesses_m.tolist()),
        coordination_numbers=tuple(model.coordination_numbers.tolist()),
        water_table_depth_m=model.water_table_depth_m,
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
    card = comparison.card
    if card is None:
        return ()
    found = list(comparison.coverage.values())
    covered = sum(1 for gaps in found if not gaps)
    counts: Counter[RangeGap] = Counter(gap for gaps in found for gap in gaps)
    left_out = ", ".join(f"{count} {_gap_text(card, gap)}" for gap, count in counts.most_common())
    return (
        Setting(
            key="model",
            label="Silex model",
            value=card.name,
            detail=f"trained on {span(card.min_frequency_hz, card.max_frequency_hz, 'Hz')} · "
            f"{span(card.min_velocity_m_per_s, card.max_velocity_m_per_s, 'm/s')} · covers {covered} of the "
            f"{plural(len(found), 'picked curve')}",
            why=f"the others: {left_out}" if left_out else "",
            origin="you",
        ),
    )


def _coverage(card: SilexCard, curve: DispersionCurve, gaps: tuple[RangeGap, ...]) -> Sentence:
    min_frequency_hz, max_frequency_hz = curve.frequency_band_hz
    if not gaps:
        return Sentence(
            mark="pass",
            text=f"The Silex model {card.name} covers its curve, {number(min_frequency_hz)} to "
            f"{number(max_frequency_hz)} Hz.",
        )
    return Sentence(
        mark="warn",
        text=f"Its curve {_gaps_text(card, gaps)}: outside the range {card.name} was trained on.",
    )


def _gap_text(card: SilexCard, gap: RangeGap) -> str:
    """How a curve falls outside the model's range, in words, with the range's ends."""
    start_hz, end_hz = card.band_needed_hz
    slowest_m_per_s, fastest_m_per_s = card.velocities_allowed_m_per_s
    return GAPS[gap].format(
        start_hz=start_hz,
        end_hz=end_hz,
        slowest_m_per_s=slowest_m_per_s,
        fastest_m_per_s=fastest_m_per_s,
    )


def _gaps_text(card: SilexCard, gaps: tuple[RangeGap, ...]) -> str:
    return " and ".join(_gap_text(card, gap) for gap in gaps)


def _column_sentences(column: SoilColumn) -> list[Sentence]:
    """The soil column top down, each layer with its thickness and N; its water table."""
    layers = [
        f"{soil} {number(thickness_m)} m (N {number(coordination_number)})"
        for soil, thickness_m, coordination_number in zip(
            column.soils, column.thicknesses_m, column.coordination_numbers, strict=False
        )
    ]
    if len(column.soils) > len(column.thicknesses_m):
        layers.append(f"{column.soils[-1]} below")
    return [
        Sentence(mark="info", text=f"Soil column, top down: {', '.join(layers)}."),
        Sentence(mark="info", text=f"Water table at {number(column.water_table_depth_m)} m."),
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
