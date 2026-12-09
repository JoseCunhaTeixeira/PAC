import logging

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, NonNegativeInt

from masw.api.checks import check_run
from masw.api.jobs import Job, job_manager
from masw.io import inversion as io
from masw.models.inversion import InversionRunConfig
from sigpipe.objects.dispersion.sections import ComparisonGrids
from sigpipe.objects.grounds.sections import LineSection
from sigpipe.objects.inversion.inversion import (
    HIGHEST_CHECKED_COMPRESSIONAL_TO_SHEAR_RATIO,
    FixedLayers,
    FreeLayers,
    LayerPrior,
    Sampling,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["inversion"])


class InversionDefaultsOut(BaseModel):
    free_layers: FreeLayers
    fixed_layers: FixedLayers  # a layer over the half-space, which may be faster
    sampling: Sampling
    layer: LayerPrior  # a layer the form adds above the half-space
    # The highest Vp/Vs sigpipe's forward model is checked at: above it, the form warns.
    highest_checked_compressional_to_shear_ratio: float


# What the page draws of a LineSection is all of it but each window's spread of shear velocities
# (a value per depth sampled) and the grid's stds (a value per cell): left out of the answer.
NOT_DRAWN = {
    "grid": {"shear_velocity_stds_m_per_s"},
    "windows": {"__all__": {"shear_velocity_spread"}},
}


@router.get("/inversion/defaults")
def get_inversion_defaults() -> InversionDefaultsOut:
    """The inversion form's starting values: sigpipe's."""
    return InversionDefaultsOut(
        free_layers=FreeLayers(),
        fixed_layers=FixedLayers(),
        sampling=Sampling(),
        layer=LayerPrior(),
        highest_checked_compressional_to_shear_ratio=HIGHEST_CHECKED_COMPRESSIONAL_TO_SHEAR_RATIO,
    )


@router.post("/inversion/run", status_code=202)
def start_inversion(config: InversionRunConfig) -> Job:
    check_run(config.folder, config.positions_m)
    return job_manager.submit_inversion(config)


@router.get("/inversion/velocity_section/{folder:path}", response_model_exclude=NOT_DRAWN)
def get_velocity_section(folder: str, lateral_smoothing: bool = False) -> LineSection:
    try:
        return io.get_velocity_section(folder, lateral_smoothing)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/inversion/pseudo_section_comparison/{folder:path}/{mode}")
def get_pseudo_section_comparison(folder: str, mode: NonNegativeInt) -> ComparisonGrids:
    try:
        return io.get_pseudo_section_comparison(folder, mode)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
