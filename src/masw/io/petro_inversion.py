"""The petrophysical inversions of an output folder (a run), as PAC's pages read them: the Silex
models sigpipe bundles, and the line's sections and comparison as sigpipe saved them
(sigpipe.applications.line.petro_products)."""

from masw.io.quality.files import line_product
from sigpipe.algorithms.inversion.dispersion.petro.catalog import list_bundled_silex_models
from sigpipe.applications.line.petro_products import PetroComparison, PetroSections
from sigpipe.objects.dispersion.sections import ComparisonGrids
from sigpipe.objects.grounds.petro_model import PetroGrid
from sigpipe.objects.grounds.sections import RockPhysicsGrid, RockPhysicsQuantity

# What a section says with fewer than two windows holding a soil column.
TOO_FEW = "Needs 2 windows with a soil column."


def list_silex_models() -> list[str]:
    return list_bundled_silex_models()


def get_petro_section(folder: str, lateral_smoothing: bool = False) -> PetroGrid:
    """The soils, N values and water table on a grid as sigpipe saved them (PetroSections),
    smoothed along the line as the Vs section is, over a window's length, when
    `lateral_smoothing`."""
    sections = line_product(folder, PetroSections)
    grid = sections.soils_smoothed if lateral_smoothing else sections.soils
    if grid is None:
        raise ValueError(TOO_FEW)
    return grid


def get_rock_physics_section(
    folder: str, quantity: RockPhysicsQuantity, lateral_smoothing: bool = False
) -> RockPhysicsGrid:
    """Rock-physics quantity `quantity` along the line as sigpipe saved it (PetroSections)."""
    sections = line_product(folder, PetroSections)
    grids = sections.rock_physics_smoothed if lateral_smoothing else sections.rock_physics
    grid = grids.get(quantity)
    if grid is None:
        raise ValueError(TOO_FEW)
    return grid


def get_pseudo_section_comparison(folder: str) -> ComparisonGrids:
    """The picked fundamental modes against the soil columns' as sigpipe saved them
    (PetroComparison)."""
    comparison = line_product(folder, PetroComparison).comparison
    if comparison is None:
        raise ValueError("Needs 2 windows with a pick and a soil column.")
    return comparison
