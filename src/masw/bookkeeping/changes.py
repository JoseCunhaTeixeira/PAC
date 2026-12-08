"""What PAC's pages change in a run's windows, recorded in each window's own history
(masw.bookkeeping.history's `Change`): a curve picked with the lasso, with a box or automatically,
or deleted; a seismic inversion; a soil column. Each with what it took, a summary of what it made,
where what it replaced was set aside, and the later stages set aside with it. The dispersion
card reads the labels of an automatic pick from them (masw.io.quality.dispersion)."""

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from masw.bookkeeping.history import Change, record_change
from sigpipe.algorithms.measures.model import informed_depth
from sigpipe.applications.line.folder import Stage
from sigpipe.applications.line.inversion import RESULT_FILE
from sigpipe.applications.line.petro import MODEL_FILE, load_petro_model
from sigpipe.objects.dispersion.dispersion import DispersionCurve
from sigpipe.objects.grounds.petro_model import soil_name
from sigpipe.objects.inversion.inversion import AnyPrior, Sampling
from sigpipe.objects.measures.report import ModelReport, SoilReport, report_path, reported


def curve_result(curve: DispersionCurve | None) -> dict[str, Any]:
    """What a pick made, as its history says it: its points, band and wavelengths; empty for
    none (a curve deleted)."""
    if curve is None or len(curve.frequencies_hz) == 0:
        return {}
    frequencies_hz = curve.frequencies_hz
    wavelengths_m = curve.velocities_m_per_s / frequencies_hz
    return {
        "point_count": int(frequencies_hz.size),
        "frequency_band_hz": [
            round(float(frequencies_hz.min()), 3),
            round(float(frequencies_hz.max()), 3),
        ],
        "wavelength_band_m": [
            round(float(wavelengths_m.min()), 2),
            round(float(wavelengths_m.max()), 2),
        ],
    }


def record_pick(
    window: Path,
    how: str,
    mode: int,
    inputs: Mapping[str, Any],
    curve: DispersionCurve | None,
    aside: str | None,
    later: Sequence[Stage],
) -> None:
    """A curve of mode `mode` picked in PAC (`how`: "lasso", "box", "auto") or deleted ("delete"),
    with `inputs`, giving `curve` (None: deleted), recorded in `window`'s history."""
    record_change(
        window,
        Change(
            at=datetime.now(UTC),
            stage="picking",
            how=how,
            mode=mode,
            inputs=dict(inputs),
            result=curve_result(curve),
            aside=aside,
            later=tuple(later),
        ),
    )


def record_inversion(
    window: Path, modes: Sequence[int], prior: AnyPrior, sampling: Sampling, aside: str | None
) -> None:
    """A seismic inversion of `window`'s curves of `modes` with `prior` and `sampling`, made in
    PAC's page, recorded in its history with its model's summary."""
    record_change(
        window,
        Change(
            at=datetime.now(UTC),
            stage="inversion",
            how="inversion",
            inputs={
                "modes": list(modes),
                "prior": prior.model_dump(mode="json"),
                "sampling": sampling.model_dump(mode="json"),
            },
            result=model_result(window),
            aside=aside,
        ),
    )


def model_result(window: Path) -> dict[str, Any]:
    """A model's summary, as its history says it: its layers, the depth it was modelled to and
    informed to, its worst misfit; empty without its report."""
    unit = window / RESULT_FILE
    report = ModelReport.load(report_path(unit)) if reported(unit) else None
    if report is None:
        return {}
    measures = report.inversion
    informed_depth_m = informed_depth(measures)
    misfits = [band.misfit for band in measures.fits[0].bands if band.misfit is not None]
    return {
        "layer_count": len(measures.layered_shear_velocities_m_per_s),
        "max_depth_m": round(measures.max_depth_m, 2),
        "informed_depth_m": round(informed_depth_m, 2),
        "misfit": round(max(misfits), 3) if misfits else None,
    }


def record_soils(window: Path, model_name: str, aside: str | None) -> None:
    """A soil column of `window` made with Silex model `model_name` in PAC's page, recorded in
    its history with its summary."""
    record_change(
        window,
        Change(
            at=datetime.now(UTC),
            stage="petro_inversion",
            how="petro",
            inputs={"model": model_name},
            result=soils_result(window),
            aside=aside,
        ),
    )


def soils_result(window: Path) -> dict[str, Any]:
    """A soil column's summary: its soils, top down, and the water table's depth; empty
    without its report."""
    unit = window / MODEL_FILE
    report = SoilReport.load(report_path(unit)) if reported(unit) else None
    column = load_petro_model(window)
    if report is None or column is None:
        return {}
    return {
        "soils": [soil_name(soil) for soil in column.soils],
        "water_table_depth_m": round(report.petro.water_table_depth_m, 2),
    }
