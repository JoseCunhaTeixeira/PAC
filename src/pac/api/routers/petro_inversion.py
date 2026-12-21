"""The Petrophysical inversion page's routes: the Silex models it inverts with (sigpipe's bundled
ones and a site's own, imported) and the one covering a run's curves best, and a run's soil, shear
modulus and shear velocity sections and its pseudo-section comparison, as the page draws them. A
run's windows are inverted by a job (POST /jobs/petro_inversion)."""

from typing import Annotated

from fastapi import APIRouter, Body, HTTPException
from sigpipe.figures.style import coordination_number_colors, soil_colors
from sigpipe.objects.dispersion.sections import ComparisonGrids
from sigpipe.objects.grounds.sections import RockPhysicsGrid, RockPhysicsQuantity

from pac.api.answers import PathName, RunPath, answered
from pac.api.checks import check_no_soils_inversion
from pac.io import petro_inversion as io
from pac.io import silex_models
from pac.models.petro_inversion import PetroGridPlot, SilexModel

router = APIRouter(tags=["petro_inversion"])


@router.get("/petro_inversion/models")
def get_silex_models() -> list[SilexModel]:
    """The Silex models to invert with: those sigpipe bundles, then the site's own imported, each
    with its card (what it was trained on)."""
    return silex_models.list_models()


@router.post("/petro_inversion/models", status_code=201)
def import_silex_model(
    archive: Annotated[bytes, Body(media_type="application/zip")],
) -> SilexModel:
    """A site's own Silex model, imported: the zip of its folder (network.keras, card.json and
    vocabulary.json), checked by sigpipe (a 422 saying each problem) and copied into PAC's data
    under its card's name (a 409 when a model has that name, bundled or imported)."""
    try:
        return silex_models.import_model(archive)
    except silex_models.NameTaken as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.delete("/petro_inversion/models/{silex_model}", status_code=204)
def remove_silex_model(silex_model: PathName) -> None:
    """An imported Silex model removed (silex_models.remove_model): a 404 for none of that name, a
    409 for a bundled one, which stays, and while a soils' inversion may read it."""
    check_no_soils_inversion(silex_model)
    try:
        silex_models.remove_model(silex_model)
    except silex_models.NameTaken as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/petro_inversion/{run:path}/covering_model")
def get_covering_model(run: RunPath) -> str | None:
    """The name of the Silex model covering the mode 0 of the most of the run's windows
    (silex_models.covering_model), which the page chooses for the run until the person chooses
    another; none where no model covers any."""
    return answered(lambda: silex_models.covering_model(run))


@router.get("/petro_inversion/{run:path}/soil_section")
def get_soil_section(run: RunPath, lateral_smoothing: bool = False) -> PetroGridPlot:
    """The run's soils along the profile (io.get_petro_section) and their legends, as sigpipe
    colours them."""
    grid = answered(lambda: io.get_petro_section(run, lateral_smoothing))
    return PetroGridPlot(
        grid=grid,
        soil_colors=soil_colors(grid.soil_names.ravel().tolist()),
        coordination_number_colors=coordination_number_colors(grid.coordination_numbers.ravel()),
    )


@router.get("/petro_inversion/{run:path}/shear_modulus_section")
def get_shear_modulus_section(run: RunPath, lateral_smoothing: bool = False) -> RockPhysicsGrid:
    return _rock_physics(run, "shear_modulus_pa", lateral_smoothing)


@router.get("/petro_inversion/{run:path}/shear_velocity_section")
def get_shear_velocity_section(run: RunPath, lateral_smoothing: bool = False) -> RockPhysicsGrid:
    return _rock_physics(run, "shear_velocity_m_per_s", lateral_smoothing)


@router.get("/petro_inversion/{run:path}/pseudo_section_comparison")
def get_pseudo_section_comparison(run: RunPath) -> ComparisonGrids:
    return answered(lambda: io.get_pseudo_section_comparison(run))


def _rock_physics(
    run: str, quantity: RockPhysicsQuantity, lateral_smoothing: bool
) -> RockPhysicsGrid:
    return answered(lambda: io.get_rock_physics_section(run, quantity, lateral_smoothing))
