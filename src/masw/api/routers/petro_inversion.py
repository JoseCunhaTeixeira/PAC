import logging

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from masw.api.jobs import Job, job_manager
from masw.api.routers.dispersion_images import nan_to_none
from masw.api.routers.inversion import PseudoSectionComparisonOut
from masw.io import petro_inversion as io
from masw.models.petro_inversion import PetroInversionRunConfig
from sigpipe.dataio.petro_model.files import Quantity

logger = logging.getLogger(__name__)

router = APIRouter(tags=["petro_inversion"])


class PetroSectionOut(BaseModel):
    """sigpipe's PetroGrid in JSON: a cell outside a column None."""

    positions: list[float]
    elevations: list[float]
    soil: list[list[str | None]]
    n: list[list[float | None]]
    water_table: list[float]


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
        # A cell outside a column: SoilType.NONE, whose name is "".
        soil=[[str(s) or None for s in row] for row in section.soil],
        n=nan_to_none(section.n),
        water_table=section.water_table.tolist(),
    )


@router.get("/petro_inversion/shear_modulus_section/{folder:path}")
def get_shear_modulus_section(folder: str, lateral_smoothing: bool = False) -> ContinuousSectionOut:
    return _rock_physics(folder, "shear_modulus", lateral_smoothing)  # GPa


@router.get("/petro_inversion/vs_section/{folder:path}")
def get_vs_section(folder: str, lateral_smoothing: bool = False) -> ContinuousSectionOut:
    return _rock_physics(folder, "vs", lateral_smoothing)


def _rock_physics(folder: str, quantity: Quantity, lateral_smoothing: bool) -> ContinuousSectionOut:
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
    return PseudoSectionComparisonOut(
        positions=comparison.positions.tolist(),
        fs=comparison.fs.tolist(),
        observed_grid=nan_to_none(comparison.observed),
        predicted_grid=nan_to_none(comparison.predicted),
        residual_grid=nan_to_none(comparison.residual),
        lambdas=comparison.lambdas.tolist(),
        observed_by_wavelength_grid=nan_to_none(comparison.observed_by_wavelength),
        predicted_by_wavelength_grid=nan_to_none(comparison.predicted_by_wavelength),
        residual_by_wavelength_grid=nan_to_none(comparison.residual_by_wavelength),
    )
