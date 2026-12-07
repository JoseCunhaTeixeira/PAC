"""What PAC's pages change in a run's windows, recorded in each window's own history (sigpipe's
runs.history `Change`): a curve picked with the lasso, with a box or automatically, or deleted; a
seismic inversion; a soil column. Each with what it took, a summary of what it made, where what it
replaced was set aside, and the later stages set aside with it. The history PAC's pages show
reads them (masw.io.quality.history)."""

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sigpipe.algorithms.inversion.measuring import informed_depth
from sigpipe.algorithms.quality.model import ModelReport
from sigpipe.algorithms.quality.soil import SoilReport
from sigpipe.dataio.inversion.files import SAMPLES_FILE
from sigpipe.dataio.petro_model.files import MODEL_FILE
from sigpipe.dataio.run.history import Change, Stage, record_change
from sigpipe.dataio.run.reports import load_report
from sigpipe.objects.dispersion import DispersionCurve
from sigpipe.objects.inversion import AnyPrior, Sampling


def curve_result(curve: DispersionCurve | None) -> dict[str, Any]:
    """What a pick made, as its history says it: its points, band and wavelengths; empty for
    none (a curve deleted)."""
    if curve is None or len(curve.frequencies) == 0:
        return {}
    frequencies = curve.frequencies
    wavelengths = curve.velocities / frequencies
    return {
        "n_points": int(frequencies.size),
        "band_hz": [round(float(frequencies.min()), 3), round(float(frequencies.max()), 3)],
        "wavelength_m": [round(float(wavelengths.min()), 2), round(float(wavelengths.max()), 2)],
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
    report = load_report(window / SAMPLES_FILE, ModelReport)
    if report is None:
        return {}
    measures = report.inversion
    informed = informed_depth(measures)
    misfits = [band.misfit for band in measures.fits[0].bands if band.misfit is not None]
    return {
        "layers": len(measures.vs_layers),
        "depth_m": round(measures.depth_max_m, 2),
        "informed_m": round(informed, 2) if informed is not None else None,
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
    report = load_report(window / MODEL_FILE, SoilReport)
    if report is None:
        return {}
    column = report.petro
    return {"soils": list(column.soils), "water_table_m": round(column.water_table_m, 2)}
