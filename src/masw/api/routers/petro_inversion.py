import logging

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from masw.api.jobs import Job, job_manager
from masw.api.routers.dispersion_images import nan_to_none
from masw.api.routers.inversion import PseudoSectionComparisonOut, comparison_out
from masw.io import petro_inversion as io
from masw.models.petro_inversion import PetroInversionRunConfig
from sigpipe.figures.grounds import ROCK_PHYSICS_QUANTITIES
from sigpipe.objects.grounds.sections import RockPhysicsGrid, RockPhysicsQuantity

logger = logging.getLogger(__name__)

router = APIRouter(tags=["petro_inversion"])


class PetroSectionOut(BaseModel):
    """sigpipe's PetroGrid in JSON: a cell outside a column None."""

    positions_m: list[float]
    elevations_m: list[float]
    soil_names: list[list[str | None]]
    coordination_numbers: list[list[float | None]]
    water_table_elevations_m: list[float]


class ContinuousSectionOut(BaseModel):
    """A rock-physics quantity along the line, in SI units: a cell outside a column None."""

    positions_m: list[float]
    elevations_m: list[float]


class ShearModulusSectionOut(ContinuousSectionOut):
    shear_moduli_pa: list[list[float | None]]


class ShearVelocitySectionOut(ContinuousSectionOut):
    shear_velocities_m_per_s: list[list[float | None]]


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
        positions_m=section.positions_m.tolist(),
        elevations_m=section.elevations_m.tolist(),
        # A cell outside a column has no soil: its name "".
        soil_names=[[str(name) or None for name in row] for row in section.soil_names],
        coordination_numbers=nan_to_none(section.coordination_numbers),
        water_table_elevations_m=section.water_table_elevations_m.tolist(),
    )


@router.get("/petro_inversion/shear_modulus_section/{folder:path}")
def get_shear_modulus_section(
    folder: str, lateral_smoothing: bool = False
) -> ShearModulusSectionOut:
    section = _rock_physics(folder, "shear_modulus", lateral_smoothing)
    return ShearModulusSectionOut(
        positions_m=section.positions_m.tolist(),
        elevations_m=section.elevations_m.tolist(),
        shear_moduli_pa=nan_to_none(_si(section, "shear_modulus")),
    )


@router.get("/petro_inversion/shear_velocity_section/{folder:path}")
def get_shear_velocity_section(
    folder: str, lateral_smoothing: bool = False
) -> ShearVelocitySectionOut:
    section = _rock_physics(folder, "shear_velocity_m_per_s", lateral_smoothing)
    return ShearVelocitySectionOut(
        positions_m=section.positions_m.tolist(),
        elevations_m=section.elevations_m.tolist(),
        shear_velocities_m_per_s=nan_to_none(_si(section, "shear_velocity_m_per_s")),
    )


def _rock_physics(
    folder: str, quantity: RockPhysicsQuantity, lateral_smoothing: bool
) -> RockPhysicsGrid:
    try:
        return io.get_rock_physics_section(folder, quantity, lateral_smoothing)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def _si(section: RockPhysicsGrid, quantity: RockPhysicsQuantity) -> np.ndarray:
    """The section's values in SI units: sigpipe's grid holds them in its section's, which its
    figures' scale (from SI) says."""
    return section.values / ROCK_PHYSICS_QUANTITIES[quantity].scale


@router.get("/petro_inversion/pseudo_section_comparison/{folder:path}")
def get_pseudo_section_comparison(folder: str) -> PseudoSectionComparisonOut:
    try:
        comparison = io.get_pseudo_section_comparison(folder)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return comparison_out(comparison)
