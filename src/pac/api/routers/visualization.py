"""What the Visualization page reads of a run: each stage's units along the line (its overview)
and a unit's card (a record's, a window's for each stage: the dispersion's, the seismic and the
petrophysical inversions'), a window's shots, a record's gather and spectra, a window's stacked
correlations (each stack a gather), their fk selection and spectra, a window's chains, the
figures the run saved, and the images PACo's workflow saved of the window lengths it tried. A
run's card and the runs are the runs' (pac.api.routers.runs); a run is measured again by a job
(POST /jobs/measuring)."""

from typing import Literal

from fastapi import APIRouter
from fastapi.responses import FileResponse
from pydantic import NonNegativeInt, PositiveInt
from sigpipe.algorithms.grounds.sections.velocity import DEFAULT_MODEL
from sigpipe.objects.inversion.chains import Chains
from sigpipe.objects.inversion.inversion import ModelName
from sigpipe.objects.records.selection import Selection
from sigpipe.objects.records.spectra import TraceSpectra

from pac.api.answers import answered
from pac.io.quality import dispersion, figures, inversion, petro, records, sources
from pac.models.visualization import (
    Card,
    InversionCard,
    Overview,
    PetroCard,
    RecordCard,
    RecordGather,
    WindowSources,
)

router = APIRouter(tags=["visualization"])


@router.get("/visualization/{run:path}/sources/{xmid_m}")
def get_sources(run: str, xmid_m: float) -> WindowSources:
    """The shots the window stacks, and why it leaves out the others."""
    return answered(lambda: sources.window_sources(run, xmid_m))


@router.get("/visualization/{run:path}/records/overview")
def get_records_overview(run: str) -> Overview:
    return answered(lambda: records.records_overview(run))


@router.get("/visualization/{run:path}/records/{record}/card")
def get_record_card(run: str, record: str) -> RecordCard:
    return answered(lambda: records.record_card(run, record))


@router.get("/visualization/{run:path}/records/{record}/gather")
def get_record_gather(
    run: str, record: str, norm: Literal["trace", "global"] = "trace"
) -> RecordGather:
    """The record as the windows used it, each trace at its receiver along the line."""
    return answered(lambda: records.record_gather(run, record, norm))


@router.get("/visualization/{run:path}/records/{record}/spectra")
def get_record_spectra(run: str, record: str) -> TraceSpectra:
    """The record's spectra, preprocessed, as its job saved them."""
    return answered(lambda: records.record_spectra(run, record))


@router.get("/visualization/{run:path}/dispersion/overview")
def get_dispersion_overview(run: str) -> Overview:
    return answered(lambda: dispersion.dispersion_overview(run))


@router.get("/visualization/{run:path}/dispersion/{xmid_m}/card")
def get_dispersion_card(run: str, xmid_m: float) -> Card:
    return answered(lambda: dispersion.dispersion_card(run, xmid_m))


@router.get("/visualization/{run:path}/dispersion/{xmid_m}/gathers")
def get_window_gathers(
    run: str, xmid_m: float, norm: Literal["trace", "global"] = "trace"
) -> list[RecordGather]:
    """The stacked correlations a passive or passive-active window's image was made of, a stack
    each geometry (two where the window's traces lie at other distances from their sources on its
    two sides), each trace at its receiver along the line, each stack on its virtual source."""
    return answered(lambda: dispersion.window_gathers(run, xmid_m, norm))


@router.get("/visualization/{run:path}/dispersion/{xmid_m}/selection")
def get_window_selection(run: str, xmid_m: float) -> Selection:
    """A passive window's fk segment selection, as its job saved it: each segment's f-k ratio,
    kept or not, around the threshold."""
    return answered(lambda: dispersion.window_selection(run, xmid_m))


@router.get("/visualization/{run:path}/dispersion/{xmid_m}/spectra")
def get_window_spectra(run: str, xmid_m: float, stack: NonNegativeInt = 0) -> TraceSpectra:
    """The spectra of a passive or passive-active window's stack of correlations `stack` (from 0,
    as its gathers come), as its job saved them."""
    return answered(lambda: dispersion.window_spectra(run, xmid_m, stack))


@router.get("/visualization/{run:path}/inversion/overview")
def get_inversion_overview(run: str) -> Overview:
    return answered(lambda: inversion.inversion_overview(run))


@router.get("/visualization/{run:path}/inversion/{xmid_m}/card")
def get_inversion_card(run: str, xmid_m: float, model: ModelName = DEFAULT_MODEL) -> InversionCard:
    """The window's model (`model`, against depth), its fit, its chains' convergence, and what
    it ran with."""
    return answered(lambda: inversion.inversion_card(run, xmid_m, model))


@router.get("/visualization/{run:path}/inversion/{xmid_m}/chains")
def get_inversion_chains(run: str, xmid_m: float) -> Chains:
    """Each parameter's samples along each chain, and its marginal between the prior's bounds,
    as sigpipe saved them with the window's inversion."""
    return answered(lambda: inversion.inversion_chains(run, xmid_m))


@router.get("/visualization/{run:path}/petro/overview")
def get_petro_overview(run: str) -> Overview:
    return answered(lambda: petro.petro_overview(run))


@router.get("/visualization/{run:path}/petro/{xmid_m}/card")
def get_petro_card(run: str, xmid_m: float) -> PetroCard:
    return answered(lambda: petro.petro_card(run, xmid_m))


@router.get("/visualization/{run:path}/figures")
def get_figures(run: str, xmid_m: float | None = None, record: str | None = None) -> list[str]:
    """The figures the run saved at its root (its sections, its pseudo-section comparisons), in
    its window at `xmid_m` or in its record `record`, by name."""
    return answered(lambda: figures.run_figures(run, xmid_m, record))


@router.get("/visualization/{run:path}/figures/{figure}")
def get_figure(
    run: str, figure: str, xmid_m: float | None = None, record: str | None = None
) -> FileResponse:
    """One of the figures the run saved (get_figures'), or one a window's inversion saved (its
    card names them), by its file's name."""
    path = answered(lambda: figures.run_figure_path(run, figure, xmid_m, record))
    return FileResponse(path, media_type="image/png")


@router.get("/visualization/{run:path}/trials/{window_receiver_count}/{xmid_m}")
def get_trial_figure(run: str, window_receiver_count: PositiveInt, xmid_m: float) -> FileResponse:
    """The image PACo's workflow saved of a window it compared at a length it tried (the run's
    card names them)."""
    path = answered(lambda: figures.trial_figure_path(run, window_receiver_count, xmid_m))
    return FileResponse(path, media_type="image/png")
