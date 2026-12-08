import logging

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from masw.api.jobs import Job, job_manager
from masw.api.routers.dispersion_images import nan_to_none
from masw.api.routers.inversion import PseudoSectionComparisonOut, comparison_out
from masw.io import petro_inversion as io
from masw.models.petro_inversion import PetroInversionRunConfig
from sigpipe.objects.grounds.sections import RockPhysicsQuantity

logger = logging.getLogger(__name__)

router = APIRouter(tags=["petro_inversion"])


class PetroSectionOut(BaseModel):
    """sigpipe's PetroGrid in JSON: a cell outside a column None."""

    positions: list[float]
    elevations: list[float]
    soil_names: list[list[str | None]]
    coordination_numbers: list[list[float | None]]
    water_table_elevations: list[float]


class ContinuousSectionOut(BaseModel):
    positions: list[float]
    elevations: list[float]
    values: list[list[float | None]]


@router.get("/petro_inversion/models")
def get_silex_models() -> list[str]:
    return io.list_silex_models()


@router.post("/petro_inversion/run", status_code=202)
def start_petro_inversion(config: PetroInversionRunConfig) -> Job:
    return job_manager.submit_petro_inversion(config)


@router.get("/petro_inversion/section/{folder:path}")
def get_petro_section(folder: str, lateral_smoothing: bool = False) -> PetroSectionOut:
    try:
        section = io.get_petro_section(folder, lateral_smoothing)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return PetroSectionOut(
        positions=section.positions.tolist(),
        elevations=section.elevations.tolist(),
        # A cell outside a column has no soil: its name "".
        soil_names=[[str(name) or None for name in row] for row in section.soil_names],
        coordination_numbers=nan_to_none(section.coordination_numbers),
        water_table_elevations=section.water_table_elevations.tolist(),
    )


@router.get("/petro_inversion/shear_modulus_section/{folder:path}")
def get_shear_modulus_section(folder: str, lateral_smoothing: bool = False) -> ContinuousSectionOut:
    return _rock_physics(folder, "shear_modulus", lateral_smoothing)  # GPa


@router.get("/petro_inversion/shear_velocity_section/{folder:path}")
def get_shear_velocity_section(
    folder: str, lateral_smoothing: bool = False
) -> ContinuousSectionOut:
    return _rock_physics(folder, "shear_velocity", lateral_smoothing)


def _rock_physics(
    folder: str, quantity: RockPhysicsQuantity, lateral_smoothing: bool
) -> ContinuousSectionOut:
    try:
        section = io.get_rock_physics_section(folder, quantity, lateral_smoothing)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return ContinuousSectionOut(
        positions=section.positions.tolist(),
        elevations=section.elevations.tolist(),
        values=nan_to_none(section.values),
    )


@router.get("/petro_inversion/pseudo_section_comparison/{folder:path}")
def get_pseudo_section_comparison(folder: str) -> PseudoSectionComparisonOut:
    try:
        comparison = io.get_pseudo_section_comparison(folder)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return comparison_out(comparison)
