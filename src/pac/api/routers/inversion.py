"""The Seismic inversion page's routes: its form's starting values (sigpipe's), and a run's
velocity section and pseudo-section comparison of a mode, as the page draws them. A run's
windows are inverted by a job (POST /jobs/inversion)."""

from fastapi import APIRouter
from pydantic import NonNegativeInt
from sigpipe.objects.dispersion.sections import ComparisonGrids
from sigpipe.objects.grounds.sections import LineSection
from sigpipe.objects.inversion.inversion import (
    HIGHEST_CHECKED_COMPRESSIONAL_TO_SHEAR_RATIO,
    SAVE_EVERY,
    FixedLayers,
    FreeLayers,
    LayerPrior,
    Sampling,
    fewest_iteration_count,
)

from pac.api.answers import RunPath, answered
from pac.io import inversion as io
from pac.models.inversion import InversionDefaults

router = APIRouter(tags=["inversion"])


# What the page draws of a LineSection is all of it but each window's spread of shear velocities
# (a value per depth sampled) and the grid's stds, compressional velocities and densities (a value
# per cell each): left out of the answer.
NOT_DRAWN = {
    "grid": {
        "shear_velocity_stds_m_per_s",
        "compressional_velocities_m_per_s",
        "densities_kg_per_m3",
    },
    "windows": {"__all__": {"shear_velocity_spread"}},
}


@router.get("/inversion/defaults")
def get_inversion_defaults() -> InversionDefaults:
    """The inversion form's starting values: sigpipe's."""
    return InversionDefaults(
        free_layers=FreeLayers(),
        fixed_layers=FixedLayers(),
        sampling=Sampling(),
        iterations_per_kept_model=SAVE_EVERY,
        fewest_iteration_count=fewest_iteration_count(None),
        layer=LayerPrior(),
        highest_checked_compressional_to_shear_ratio=HIGHEST_CHECKED_COMPRESSIONAL_TO_SHEAR_RATIO,
    )


@router.get("/inversion/{run:path}/velocity_section", response_model_exclude=NOT_DRAWN)
def get_velocity_section(run: RunPath, lateral_smoothing: bool = False) -> LineSection:
    return answered(lambda: io.get_velocity_section(run, lateral_smoothing))


@router.get("/inversion/{run:path}/pseudo_section_comparison/{mode}")
def get_pseudo_section_comparison(run: RunPath, mode: NonNegativeInt) -> ComparisonGrids:
    return answered(lambda: io.get_pseudo_section_comparison(run, mode))
