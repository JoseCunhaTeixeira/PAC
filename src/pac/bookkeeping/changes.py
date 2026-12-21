"""What PAC's pages change in a run's windows, recorded in each window's own history
(pac.bookkeeping.history's `Change`): a curve picked with the lasso, with a box or automatically,
or deleted; a seismic inversion; a soil column. Each with what it took, a summary of what it made,
where what it replaced was set aside, and the later stages set aside with it. The dispersion
card reads the labels of an automatic pick from them (pac.io.quality.dispersion)."""

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sigpipe.algorithms.measures.model import informed_depth_or_bottom
from sigpipe.applications.profile.folder import Stage
from sigpipe.applications.profile.inversion import RESULT_FILE
from sigpipe.applications.profile.petro import MODEL_FILE, load_petro_model
from sigpipe.objects.dispersion.dispersion import DispersionCurve
from sigpipe.objects.grounds.petro_model import soil_name
from sigpipe.objects.inversion.inversion import AnyPrior, Sampling
from sigpipe.objects.measures.report import ModelReport, SoilReport, report_path, reported

from pac.bookkeeping.history import Change, Method, record_change


def curve_result(curve: DispersionCurve | None) -> dict[str, Any]:
    """What a pick made, as its history says it: its points, band and wavelengths; empty for
    none (a curve deleted)."""
    if curve is None or len(curve.frequencies_hz) == 0:
        return {}
    return {
        "point_count": len(curve.frequencies_hz),
        "frequency_band_hz": [round(value, 3) for value in curve.frequency_band_hz],
        "wavelength_band_m": [round(value, 2) for value in curve.wavelength_band_m],
    }


def record_pick(
    window: Path,
    how: Method,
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
    """A model's summary, as its history says it: its layers, the depth it was modeled to and
    informed to, its worst band's normalized RMS; empty without its report."""
    unit = window / RESULT_FILE
    report = ModelReport.load(report_path(unit)) if reported(unit) else None
    if report is None:
        return {}
    measures = report.inversion
    informed_depth_m = informed_depth_or_bottom(measures)
    normalized_rms_by_band = [
        band.normalized_rms for band in measures.fits[0].bands if band.normalized_rms is not None
    ]
    return {
        "layer_count": len(measures.layered_shear_velocities_m_per_s),
        "max_depth_m": round(measures.max_depth_m, 2),
        "informed_depth_m": round(informed_depth_m, 2),
        "normalized_rms": round(max(normalized_rms_by_band), 3) if normalized_rms_by_band else None,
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
