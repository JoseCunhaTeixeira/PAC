import logging

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from masw.api.jobs import Job, job_manager
from masw.io import petro_inversion as io
from masw.models.petro_inversion import PetroInversionRunConfig
from sigpipe.figures.grounds import ROCK_PHYSICS_QUANTITIES
from sigpipe.objects.dispersion.sections import ComparisonGrids
from sigpipe.objects.grounds.petro_model import PetroGrid
from sigpipe.objects.grounds.sections import RockPhysicsGrid, RockPhysicsQuantity

logger = logging.getLogger(__name__)

router = APIRouter(tags=["petro_inversion"])


class ShearModulusSectionOut(BaseModel):
    """The shear modulus along the line in Pa (sigpipe's grid holds GPa): a cell outside a column
    None."""

    positions_m: list[float]
    elevations_m: list[float]
    shear_moduli_pa: list[list[float | None]]


@router.get("/petro_inversion/models")
def get_silex_models() -> list[str]:
    return io.list_silex_models()


@router.post("/petro_inversion/run", status_code=202)
def start_petro_inversion(config: PetroInversionRunConfig) -> Job:
    return job_manager.submit_petro_inversion(config)


@router.get("/petro_inversion/section/{folder:path}")
def get_petro_section(folder: str, lateral_smoothing: bool = False) -> PetroGrid:
    try:
        return io.get_petro_section(folder, lateral_smoothing)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/petro_inversion/shear_modulus_section/{folder:path}")
def get_shear_modulus_section(
    folder: str, lateral_smoothing: bool = False
) -> ShearModulusSectionOut:
    section = _rock_physics(folder, "shear_modulus", lateral_smoothing)
    # The values from the section's units to SI, NaN (a cell outside a column) as JSON's null.
    pascals = section.values / ROCK_PHYSICS_QUANTITIES["shear_modulus"].scale
    cells = pascals.astype(object)
    cells[np.isnan(pascals)] = None
    return ShearModulusSectionOut(
        positions_m=section.positions_m.tolist(),
        elevations_m=section.elevations_m.tolist(),
        shear_moduli_pa=cells.tolist(),
    )


@router.get("/petro_inversion/shear_velocity_section/{folder:path}")
def get_shear_velocity_section(folder: str, lateral_smoothing: bool = False) -> RockPhysicsGrid:
    return _rock_physics(folder, "shear_velocity_m_per_s", lateral_smoothing)


def _rock_physics(
    folder: str, quantity: RockPhysicsQuantity, lateral_smoothing: bool
) -> RockPhysicsGrid:
    try:
        return io.get_rock_physics_section(folder, quantity, lateral_smoothing)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/petro_inversion/pseudo_section_comparison/{folder:path}")
def get_pseudo_section_comparison(folder: str) -> ComparisonGrids:
    try:
        return io.get_pseudo_section_comparison(folder)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
