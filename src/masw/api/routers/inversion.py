import logging

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, NonNegativeInt

from masw.api.jobs import Job, job_manager
from masw.api.routers.dispersion_images import nan_to_none, rounded
from masw.io import inversion as io
from masw.models.inversion import InversionRunConfig
from sigpipe.objects.dispersion.dispersion import WaveType
from sigpipe.objects.dispersion.sections import ComparisonGrids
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


class SectionWindowOut(BaseModel):
    """A window's column: its middle, its ground's elevation, how deep its model reaches and
    how deep its data inform it (None: not measured)."""

    position_m: float
    ground_elevation_m: float
    max_depth_m: float
    informed_depth_m: float | None


class VelocitySectionOut(BaseModel):
    """sigpipe's LineSection in JSON: a cell outside a column None."""

    positions_m: list[float]
    elevations_m: list[float]
    shear_velocities_m_per_s: list[list[float | None]]
    # The kept models' relative uncertainty of their shear velocities, U = (P90 - P10) /
    # (2 P50): the depth informed read from it.
    shear_velocity_uncertainties: list[list[float | None]]
    # The share of the kept models with an interface (None: not known).
    interface_shares: list[list[float | None]]
    floor_elevations_m: list[float]  # per column, the elevation its models end at
    windows: list[SectionWindowOut]
    # Per column: the elevation down to which the data inform it (None: not known).
    informed_elevations_m: list[float | None]


class PseudoSectionComparisonOut(BaseModel):
    """Picked, modelled and their residual (a fraction of the modelled) by position and
    frequency, and by position and wavelength (sigpipe's ComparisonGrids), of one wave's mode."""

    wave_type: WaveType
    mode: int
    positions_m: list[float]
    frequencies_hz: list[float]
    wavelengths_m: list[float]
    observed_phase_velocities_by_frequency_m_per_s: list[list[float | None]]
    predicted_phase_velocities_by_frequency_m_per_s: list[list[float | None]]
    phase_velocity_residual_fractions_by_frequency: list[list[float | None]]
    observed_phase_velocities_by_wavelength_m_per_s: list[list[float | None]]
    predicted_phase_velocities_by_wavelength_m_per_s: list[list[float | None]]
    phase_velocity_residual_fractions_by_wavelength: list[list[float | None]]


def comparison_out(comparison: ComparisonGrids) -> PseudoSectionComparisonOut:
    """`comparison` as the pages read it, the seismic inversion's and the soil columns' alike:
    velocities to 0.1 m/s, residuals to 0.0001."""
    return PseudoSectionComparisonOut(
        wave_type=comparison.wave_type,
        mode=comparison.mode,
        positions_m=rounded(comparison.positions_m, 3),
        frequencies_hz=rounded(comparison.frequencies_hz, 3),
        wavelengths_m=rounded(comparison.wavelengths_m, 3),
        observed_phase_velocities_by_frequency_m_per_s=nan_to_none(
            comparison.observed_phase_velocities_by_frequency_m_per_s, 1
        ),
        predicted_phase_velocities_by_frequency_m_per_s=nan_to_none(
            comparison.predicted_phase_velocities_by_frequency_m_per_s, 1
        ),
        phase_velocity_residual_fractions_by_frequency=nan_to_none(
            comparison.phase_velocity_residual_fractions_by_frequency, 4
        ),
        observed_phase_velocities_by_wavelength_m_per_s=nan_to_none(
            comparison.observed_phase_velocities_by_wavelength_m_per_s, 1
        ),
        predicted_phase_velocities_by_wavelength_m_per_s=nan_to_none(
            comparison.predicted_phase_velocities_by_wavelength_m_per_s, 1
        ),
        phase_velocity_residual_fractions_by_wavelength=nan_to_none(
            comparison.phase_velocity_residual_fractions_by_wavelength, 4
        ),
    )


@router.get("/inversion/defaults")
def get_inversion_defaults() -> InversionDefaultsOut:
    """The inversion form's starting values: sigpipe's, as PACo's agent gets them."""
    return InversionDefaultsOut(
        free_layers=FreeLayers(),
        fixed_layers=FixedLayers(),
        sampling=Sampling(),
        layer=LayerPrior(),
        highest_checked_compressional_to_shear_ratio=HIGHEST_CHECKED_COMPRESSIONAL_TO_SHEAR_RATIO,
    )


@router.post("/inversion/run", status_code=202)
def start_inversion(config: InversionRunConfig) -> Job:
    return job_manager.submit_inversion(config)


@router.get("/inversion/velocity_section/{folder:path}")
def get_velocity_section(folder: str, lateral_smoothing: bool = False) -> VelocitySectionOut:
    try:
        section = io.get_velocity_section(folder, lateral_smoothing)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    grid = section.grid
    return VelocitySectionOut(
        positions_m=rounded(grid.positions_m, 3),
        elevations_m=rounded(grid.elevations_m, 3),
        shear_velocities_m_per_s=nan_to_none(grid.shear_velocities_m_per_s, 1),
        shear_velocity_uncertainties=nan_to_none(section.shear_velocity_uncertainties, 3),
        interface_shares=nan_to_none(section.interface_shares, 3),
        floor_elevations_m=rounded(grid.floor_elevations_m, 3),
        windows=[
            SectionWindowOut(
                position_m=one.position_m,
                ground_elevation_m=one.ground_elevation_m,
                max_depth_m=one.max_depth_m,
                informed_depth_m=one.informed_depth_m,
            )
            for one in section.windows
        ],
        informed_elevations_m=nan_to_none(section.informed_elevations_m[None, :], 3)[0],
    )


@router.get("/inversion/pseudo_section_comparison/{folder:path}/{mode}")
def get_pseudo_section_comparison(folder: str, mode: NonNegativeInt) -> PseudoSectionComparisonOut:
    try:
        comparison = io.get_pseudo_section_comparison(folder, mode)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return comparison_out(comparison)
