"""The quality of a run's petrophysical inversions: which picked curves the Silex model covers
(sigpipe's catalog: its trained band and velocities), each window's soil column and the fit of
the curve it gives back to the pick by band of wavelength (sigpipe.dataio.petro_model.measuring,
as for the seismic models), against their limits. Shown along the line at each window's middle:
the petrophysics strip of Visualization, and the selected window's card."""

import json
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from masw.io.quality.files import folder_path, fundamental
from masw.io.quality.inversion import FitCurve, fit_curve
from masw.io.quality.view import (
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
from sigpipe.algorithms.inversion.measuring import ModelFit
from sigpipe.algorithms.inversion.rayleigh.petro.silex_catalog import (
    RangeGap,
    SilexCard,
    bundled_silex_model_dir,
    list_bundled_silex_models,
    load_silex_card,
    range_gaps,
)
from sigpipe.algorithms.quality.measures import Measure
from sigpipe.algorithms.quality.soil import SoilLimits, measure_soil
from sigpipe.base.dispersion_curve import DispersionCurve
from sigpipe.dataio.petro_model.measuring import PetroMeasures
from sigpipe.dataio.petro_model.window import MODEL_FILE, load_modeled_curve
from sigpipe.dataio.run import window_folders, xmid_of

MEASURES_FILE = "PetroInversion_Measures_0000.json"  # PAC's job's, beside the soil column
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
    thicknesses_m: tuple[float, ...]
    ns: tuple[int, ...]  # SPT N values
    water_table_m: float | None


class PetroCard(Card):
    """A window's card: its soil column, its fit, whether the model covers its curve."""

    model: str | None  # the Silex model
    column: SoilColumn | None
    curve: FitCurve | None
    fit: ModelFit | None
    gaps: tuple[RangeGap, ...]  # how its curve falls outside the model's range


def fit_metrics(measures: PetroMeasures, limits: SoilLimits) -> tuple[Measure, ...]:
    """A soil column measured (sigpipe's measure_soil), each measure saying what it covers: its
    curve's fit by band, their residuals, its water table."""
    return measure_soil(measures.fit, measures.water_table_m, limits)


def petro_overview(folder: str) -> Overview:
    """Each window at its middle: its fit against the limit, and its water table's depth."""
    run_folder = folder_path(folder)
    limits = SoilLimits()
    model = model_of(run_folder)
    card = _card(model)
    cells: list[Cell] = []
    states = States(none="not inverted")
    for unit in window_folders(run_folder):
        window = run_folder / unit
        x = xmid_of(unit)
        curve = fundamental(window)
        gaps = range_gaps(card, curve) if card is not None and curve is not None else ()
        measures = _measures(window)
        hover = [f"xmid {number(x, 4)} m"]
        if measures is None:
            states.add("none")
            hover.append(_unmeasured(window).capitalize())
            cells.append(Cell(key=unit, x=x, status="none", hover=tuple(hover)))
            continue
        measured = fit_metrics(measures, limits)
        status = states.add(measured_status(measured))
        hover += state_lines(status, measured)
        if gaps and card is not None:
            hover.append("Outside the model's range: " + _gaps_text(card, gaps))
        hover.append(" / ".join(measures.soils) + ", top down")
        hover.append(f"Water table at {number(measures.water_table_m)} m")
        misfits = [band.misfit for band in measures.fit.bands if band.misfit is not None]
        if misfits:
            hover.append(f"Misfit {max(misfits):.2f} at worst")
        cells.append(
            Cell(
                key=unit,
                x=x,
                status=status,
                hover=tuple(hover),
                value=measures.water_table_m,
                total=sum(measures.thicknesses_m) or None,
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
    model = model_of(run_folder)
    card = _card(model)
    curve = fundamental(window)
    gaps = range_gaps(card, curve) if card is not None and curve is not None else ()
    measures = _measures(window)
    said: list[Sentence] = []
    if card is not None and curve is not None:
        said.append(_coverage(card, curve, gaps))
    metrics: tuple[Measure, ...] = ()
    if measures is None:
        unmeasured = _unmeasured(window)
        said.append(
            Sentence(
                mark="info",
                text="Inverted before its measures were saved with it: invert it again to see them."
                if unmeasured != "not inverted"
                else "Not inverted.",
            )
        )
    else:
        metrics = fit_metrics(measures, limits)
        said += _column_sentences(measures)
        said += _fit_sentences(measures.fit, limits)
        said += warnings(metrics)
    return PetroCard(
        key=unit,
        settings=_model_setting(run_folder, model, card) if measures is not None else (),
        status="none" if measures is None else measured_status(metrics),
        title=f"xmid {number(xmid, 4)} m",
        sentences=tuple(said),
        measures=metrics,
        model=model,
        column=(
            SoilColumn(
                soils=measures.soils,
                thicknesses_m=measures.thicknesses_m,
                ns=measures.ns,
                water_table_m=measures.water_table_m,
            )
            if measures is not None
            else None
        ),
        curve=_curve(window, curve),
        fit=measures.fit if measures is not None else None,
        gaps=gaps,
    )


def model_of(run_folder: Path) -> str | None:
    """The Silex model of the run's last petrophysical inversion, as PAC's configuration names
    it; None when none ran."""
    path = run_folder / CONFIG_FILE
    found: object = (
        json.loads(path.read_text(encoding="utf-8")).get("model_name") if path.exists() else None
    )
    return found if isinstance(found, str) else None


def _measures(window: Path) -> PetroMeasures | None:
    """The window's petrophysical inversion as measured when it ran (PAC's job), none older than
    its model: Visualization never measures."""
    path = window / MEASURES_FILE
    model_file = window / MODEL_FILE
    if not path.exists() or (
        model_file.exists() and path.stat().st_mtime < model_file.stat().st_mtime
    ):
        return None
    return PetroMeasures.model_validate_json(path.read_text(encoding="utf-8"))


def _unmeasured(window: Path) -> str:
    """Why a window shows no soil column."""
    if (window / MODEL_FILE).exists():
        return "inverted before its measures were saved"
    return "not inverted"


def _card(model: str | None) -> SilexCard | None:
    if model is None or model not in list_bundled_silex_models():
        return None
    return load_silex_card(bundled_silex_model_dir(model))


def _model_setting(
    run_folder: Path, model: str | None, card: SilexCard | None
) -> tuple[Setting, ...]:
    """The Silex model the run's windows were inverted with, the same for them all: what it was
    trained on, and how many of the line's picked curves it covers."""
    if model is None:
        return ()
    if card is None:
        return (Setting(key="model", label="Silex model", value=model, why="", origin="you"),)
    found = [
        range_gaps(card, curve)
        for unit in window_folders(run_folder)
        if (curve := fundamental(run_folder / unit)) is not None
    ]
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
            detail=f"trained on {span(card.min_freq, card.max_freq, 'Hz')} · "
            f"{span(card.min_vel, card.max_vel, 'm/s')} · covers {covered} of the "
            f"{plural(len(found), 'picked curve')}",
            why=f"the others: {left_out}" if left_out else "",
            origin="you",
        ),
    )


def _coverage(card: SilexCard, curve: DispersionCurve, gaps: tuple[RangeGap, ...]) -> Sentence:
    low, high = float(min(curve.fs)), float(max(curve.fs))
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


def _column_sentences(measures: PetroMeasures) -> list[Sentence]:
    """The soil column top down, each layer with its thickness and N; its water table."""
    layers = [
        f"{soil} {number(thickness)} m (N {n})"
        for soil, thickness, n in zip(
            measures.soils, measures.thicknesses_m, measures.ns, strict=False
        )
    ]
    if len(measures.soils) > len(measures.thicknesses_m):
        layers.append(f"{measures.soils[-1]} below")
    return [
        Sentence(mark="info", text=f"Soil column, top down: {', '.join(layers)}."),
        Sentence(mark="info", text=f"Water table at {number(measures.water_table_m)} m."),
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
