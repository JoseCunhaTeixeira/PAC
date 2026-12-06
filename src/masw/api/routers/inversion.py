import logging

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, NonNegativeInt

from masw.api.jobs import Job, job_manager
from masw.api.routers.dispersion_images import nan_to_none, rounded
from masw.io import inversion as io
from masw.models.inversion import InversionRunConfig
from sigpipe.algorithms.inversion.seismic.parameters import (
    HIGHEST_CHECKED_COMPRESSIONAL_TO_SHEAR_RATIO,
    InversionParameters,
    ThicknessLayer,
    VsLayer,
)
from sigpipe.algorithms.inversion.seismic.priors import PriorRules
from sigpipe.dataio.inversion.line import ComparisonGrids
from sigpipe.objects.dispersion import WaveType

logger = logging.getLogger(__name__)

router = APIRouter(tags=["inversion"])


class InversionDefaultsOut(BaseModel):
    parameters: InversionParameters
    vs_layer: VsLayer  # a layer the form adds
    thickness_layer: ThicknessLayer
    half_space_layer: VsLayer  # the half-space's: it may be faster than the layers above
    # The highest Vp/Vs sigpipe's forward model is checked at: above it, the form warns.
    highest_checked_compressional_to_shear_ratio: float


# The half-space as PACo's priors start it: up to 2000 m/s, where the layers stop at 1000.
HALF_SPACE = VsLayer(vs_max=PriorRules().half_space_vs_max)


class SectionWindowOut(BaseModel):
    """A window's column: its middle, its ground's elevation, how deep its model reaches and
    how deep its data inform it (m; None: not measured)."""

    position: float
    ground_elevation: float
    max_depth: float
    informed_depth: float | None


class VelocitySectionOut(BaseModel):
    """sigpipe's LineSection in JSON: a cell outside a column None."""

    positions: list[float]
    elevations: list[float]
    shear_velocities: list[list[float | None]]
    # The kept models' relative uncertainty of their shear velocities, U = (P90 - P10) /
    # (2 P50), %: the depth informed read from it.
    shear_velocity_uncertainties: list[list[float | None]]
    # The share of the kept models with an interface, % (None: not known).
    interface_shares: list[list[float | None]]
    floor_elevations: list[float]  # per column, the elevation its models end at
    windows: list[SectionWindowOut]
    # Per column: the elevation down to which the data inform it (None: not known).
    informed_elevations: list[float | None]


class PseudoSectionComparisonOut(BaseModel):
    """Picked, modelled and their residual (%, of the modelled) by position and frequency, and
    by position and wavelength (sigpipe's ComparisonGrids), of one wave's mode."""

    wave_type: WaveType
    mode: int
    positions: list[float]
    frequencies: list[float]
    wavelengths: list[float]
    observed_phase_velocities_by_frequency: list[list[float | None]]
    predicted_phase_velocities_by_frequency: list[list[float | None]]
    phase_velocity_residuals_by_frequency: list[list[float | None]]
    observed_phase_velocities_by_wavelength: list[list[float | None]]
    predicted_phase_velocities_by_wavelength: list[list[float | None]]
    phase_velocity_residuals_by_wavelength: list[list[float | None]]


def comparison_out(comparison: ComparisonGrids) -> PseudoSectionComparisonOut:
    """`comparison` as the pages read it, the seismic inversion's and the soil columns' alike:
    velocities to 0.1 m/s, residuals to 0.01 %."""
    return PseudoSectionComparisonOut(
        wave_type=comparison.wave_type,
        mode=comparison.mode,
        positions=rounded(comparison.positions, 3),
        frequencies=rounded(comparison.frequencies, 3),
        wavelengths=rounded(comparison.wavelengths, 3),
        observed_phase_velocities_by_frequency=nan_to_none(
            comparison.observed_phase_velocities_by_frequency, 1
        ),
        predicted_phase_velocities_by_frequency=nan_to_none(
            comparison.predicted_phase_velocities_by_frequency, 1
        ),
        phase_velocity_residuals_by_frequency=nan_to_none(
            comparison.phase_velocity_residuals_by_frequency, 2
        ),
        observed_phase_velocities_by_wavelength=nan_to_none(
            comparison.observed_phase_velocities_by_wavelength, 1
        ),
        predicted_phase_velocities_by_wavelength=nan_to_none(
            comparison.predicted_phase_velocities_by_wavelength, 1
        ),
        phase_velocity_residuals_by_wavelength=nan_to_none(
            comparison.phase_velocity_residuals_by_wavelength, 2
        ),
    )


@router.get("/inversion/defaults")
def get_inversion_defaults() -> InversionDefaultsOut:
    """The inversion form's starting values: sigpipe's, as PACo's agent gets them, the
    half-space up to 2000 m/s as PACo's priors start it."""
    parameters = InversionParameters()
    return InversionDefaultsOut(
        parameters=parameters.model_copy(
            update={"vs_layers": (*parameters.vs_layers[:-1], HALF_SPACE)}
        ),
        vs_layer=VsLayer(),
        thickness_layer=ThicknessLayer(),
        half_space_layer=HALF_SPACE,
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
        positions=rounded(grid.positions, 3),
        elevations=rounded(grid.elevations, 3),
        shear_velocities=nan_to_none(grid.shear_velocities, 1),
        shear_velocity_uncertainties=nan_to_none(100 * section.shear_velocity_uncertainties, 1),
        interface_shares=nan_to_none(100 * section.interface_shares, 1),
        floor_elevations=rounded(grid.floor_elevations, 3),
        windows=[
            SectionWindowOut(
                position=one.position,
                ground_elevation=one.ground_elevation,
                max_depth=one.max_depth,
                informed_depth=one.informed_depth,
            )
            for one in section.windows
        ],
        informed_elevations=nan_to_none(section.informed_elevations[None, :], 3)[0],
    )


@router.get("/inversion/pseudo_section_comparison/{folder:path}/{mode}")
def get_pseudo_section_comparison(folder: str, mode: NonNegativeInt) -> PseudoSectionComparisonOut:
    try:
        comparison = io.get_pseudo_section_comparison(folder, mode)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return comparison_out(comparison)
