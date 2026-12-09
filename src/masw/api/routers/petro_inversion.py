import logging
from typing import Annotated

from fastapi import APIRouter, Body, HTTPException

from masw.api.checks import check_run
from masw.api.jobs import Job, job_manager
from masw.io import petro_inversion as io
from masw.io import silex_models
from masw.io.silex_models import SilexModelEntry
from masw.models.petro_inversion import PetroGridPlot, PetroInversionRunConfig
from sigpipe.figures.style import soil_colors
from sigpipe.objects.dispersion.sections import ComparisonGrids
from sigpipe.objects.grounds.sections import RockPhysicsGrid, RockPhysicsQuantity

logger = logging.getLogger(__name__)

router = APIRouter(tags=["petro_inversion"])


@router.get("/petro/models")
def get_silex_models() -> list[SilexModelEntry]:
    """The Silex models to invert with: those sigpipe bundles, then the site's own imported, each
    with its card (what it was trained on)."""
    return silex_models.list_models()


@router.post("/petro/models", status_code=201)
def import_silex_model(
    archive: Annotated[bytes, Body(media_type="application/zip")],
) -> SilexModelEntry:
    """A site's own Silex model, imported: the zip of its folder (network.keras, card.json and
    vocabulary.json), checked by sigpipe (a 422 saying each problem) and copied into PAC's data
    under its card's name (a 409 when a model has that name, bundled or imported)."""
    try:
        return silex_models.import_model(archive)
    except silex_models.NameTaken as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/petro_inversion/run", status_code=202)
def start_petro_inversion(config: PetroInversionRunConfig) -> Job:
    check_run(config.folder, config.positions_m, config.model_name)
    return job_manager.submit_petro_inversion(config)


@router.get("/petro_inversion/section/{folder:path}")
def get_petro_section(folder: str, lateral_smoothing: bool = False) -> PetroGridPlot:
    """The run's soils along the line (io.get_petro_section) and their legend, as sigpipe colours
    it."""
    try:
        grid = io.get_petro_section(folder, lateral_smoothing)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return PetroGridPlot(grid=grid, soil_colors=soil_colors(grid.soil_names.ravel().tolist()))


@router.get("/petro_inversion/shear_modulus_section/{folder:path}")
def get_shear_modulus_section(folder: str, lateral_smoothing: bool = False) -> RockPhysicsGrid:
    return _rock_physics(folder, "shear_modulus_pa", lateral_smoothing)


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
