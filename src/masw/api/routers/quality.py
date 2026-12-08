"""What Visualization reads of a run: the runs, a run's card (its settings and where each comes
from, how far each stage went, its units without their report, its line), each stage's units
along the line, and the selected unit's card; and the job measuring a run again."""

from collections.abc import Callable
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from masw.api.jobs import Job, job_manager
from masw.io.paths import FileUnreadable
from masw.io.quality import dispersion, figures, inversion, petro, records, runs, sources
from masw.io.quality.files import folder_path
from masw.io.quality.inversion import FigureName, InversionCard
from masw.io.quality.petro import PetroCard
from masw.io.quality.records import RecordCard, RecordGather
from masw.io.quality.runs import ProfileRuns, RunCard
from masw.io.quality.sources import WindowSources
from masw.io.quality.view import Card, Overview
from sigpipe.algorithms.grounds.sections.velocity import DEFAULT_MODEL
from sigpipe.objects.inversion.chains import Chains
from sigpipe.objects.inversion.inversion import ModelName
from sigpipe.objects.records.selection import Selection
from sigpipe.objects.records.spectra import TraceSpectra

router = APIRouter(tags=["quality"])


def _found[T](read: Callable[[], T]) -> T:
    """`read()`, a file from an earlier PAC as a 409, a ValueError (no such run, window or
    record) as a 404."""
    try:
        return read()
    except FileUnreadable as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/quality/runs")
def get_runs() -> tuple[ProfileRuns, ...]:
    """Every profile, with its runs, newest first."""
    return runs.list_runs()


@router.get("/quality/run/{folder:path}")
def get_run(folder: str) -> RunCard:
    """What the run's windows and stages ran with and where each comes from, how far each stage
    went, and its line."""
    return _found(lambda: runs.run_card(folder))


@router.post("/quality/measure/{folder:path}", status_code=202)
def measure_run(folder: str) -> Job:
    """The run measured again (a run saved before its units' reports), each unit's report saved
    beside it: a job."""
    _found(lambda: folder_path(folder))
    return job_manager.submit_measuring(folder)


@router.get("/quality/sources/{folder:path}/{xmid_m}")
def get_sources(folder: str, xmid_m: float) -> WindowSources:
    """The shots the window stacks, and why it leaves out the others."""
    return _found(lambda: sources.window_sources(folder, xmid_m))


@router.get("/quality/records/overview/{folder:path}")
def get_records_overview(folder: str) -> Overview:
    return _found(lambda: records.records_overview(folder))


@router.get("/quality/records/card/{folder:path}/{name}")
def get_record_card(folder: str, name: str) -> RecordCard:
    return _found(lambda: records.record_card(folder, name))


@router.get("/quality/records/gather/{folder:path}/{name}")
def get_record_gather(
    folder: str, name: str, norm: Literal["trace", "global"] = "trace"
) -> RecordGather:
    """The record as the windows used it, each trace at its receiver along the line."""
    return _found(lambda: records.record_gather(folder, name, norm))


@router.get("/quality/records/spectrum/{folder:path}/{name}")
def get_record_spectra(folder: str, name: str) -> TraceSpectra:
    """The record's spectra, preprocessed, as its job saved them."""
    return _found(lambda: records.record_spectra(folder, name))


@router.get("/quality/dispersion/overview/{folder:path}")
def get_dispersion_overview(folder: str) -> Overview:
    return _found(lambda: dispersion.dispersion_overview(folder))


@router.get("/quality/dispersion/card/{folder:path}/{xmid_m}")
def get_dispersion_card(folder: str, xmid_m: float) -> Card:
    return _found(lambda: dispersion.dispersion_card(folder, xmid_m))


@router.get("/quality/inversion/overview/{folder:path}")
def get_inversion_overview(folder: str) -> Overview:
    return _found(lambda: inversion.inversion_overview(folder))


@router.get("/quality/inversion/card/{folder:path}/{xmid_m}")
def get_inversion_card(
    folder: str, xmid_m: float, model: ModelName = DEFAULT_MODEL
) -> InversionCard:
    """The window's model (`model`, against depth), its fit, its chains' convergence, and what
    it ran with."""
    return _found(lambda: inversion.inversion_card(folder, xmid_m, model))


@router.get("/quality/inversion/chains/{folder:path}/{xmid_m}")
def get_inversion_chains(folder: str, xmid_m: float) -> Chains:
    """Each parameter's samples along each chain, and its marginal between the prior's bounds,
    as sigpipe saved them with the window's inversion."""
    return _found(lambda: inversion.inversion_chains(folder, xmid_m))


@router.get("/quality/inversion/figure/{folder:path}/{xmid_m}/{name}")
def get_inversion_figure(folder: str, xmid_m: float, name: FigureName) -> FileResponse:
    """A figure the window's inversion saved: its posterior marginals, density curves, or the
    dispersion image with the model's modes."""
    path = _found(lambda: inversion.figure_path(folder, xmid_m, name))
    return FileResponse(path, media_type="image/png")


@router.get("/quality/run_figures/{folder:path}")
def get_run_figures(
    folder: str, xmid_m: float | None = None, record: str | None = None
) -> list[str]:
    """The figures the run saved at its root (its sections, its pseudo-section comparisons), in
    its window at `xmid_m` or in its record `record`, by name."""
    return _found(lambda: figures.run_figures(folder, xmid_m, record))


@router.get("/quality/run_figure/{folder:path}/{name}")
def get_run_figure(
    folder: str, name: str, xmid_m: float | None = None, record: str | None = None
) -> FileResponse:
    """One of the figures the run saved (run_figures)."""
    path = _found(lambda: figures.run_figure_path(folder, name, xmid_m, record))
    return FileResponse(path, media_type="image/png")


@router.get("/quality/dispersion/gather/{folder:path}/{xmid_m}")
def get_window_gather(
    folder: str, xmid_m: float, norm: Literal["trace", "global"] = "trace"
) -> RecordGather:
    """The stacked correlations a passive or passive-active window's image was made of, each
    trace at its receiver along the line."""
    return _found(lambda: dispersion.window_gather(folder, xmid_m, norm))


@router.get("/quality/dispersion/selection/{folder:path}/{xmid_m}")
def get_window_selection(folder: str, xmid_m: float) -> Selection:
    """A passive window's fk segment selection, as its job saved it: each segment's f-k ratio,
    kept or not, around the threshold."""
    return _found(lambda: dispersion.window_selection(folder, xmid_m))


@router.get("/quality/dispersion/spectrum/{folder:path}/{xmid_m}")
def get_window_spectra(folder: str, xmid_m: float) -> TraceSpectra:
    """The spectra of a passive or passive-active window's stacked correlations, as its job
    saved them."""
    return _found(lambda: dispersion.window_spectra(folder, xmid_m))


@router.get("/quality/petro/overview/{folder:path}")
def get_petro_overview(folder: str) -> Overview:
    return _found(lambda: petro.petro_overview(folder))


@router.get("/quality/petro/card/{folder:path}/{xmid_m}")
def get_petro_card(folder: str, xmid_m: float) -> PetroCard:
    return _found(lambda: petro.petro_card(folder, xmid_m))
