"""The petrophysical inversions of a run (a folder of the processing folder), as PAC's pages read
them: the profile's sections and comparison as sigpipe saved them
(sigpipe.applications.profile.petro)."""

from sigpipe.applications.profile.petro import PetroComparison, PetroSections
from sigpipe.objects.dispersion.sections import ComparisonGrids
from sigpipe.objects.grounds.petro_model import PetroGrid
from sigpipe.objects.grounds.sections import RockPhysicsGrid, RockPhysicsQuantity

from pac.io.quality.files import profile_product

# What a section says with fewer than two windows holding a soil column.
TOO_FEW = "Needs 2 windows with a soil column."


def get_petro_section(folder: str, lateral_smoothing: bool = False) -> PetroGrid:
    """The soils, N values and water table on a grid as sigpipe saved them (PetroSections),
    smoothed along the profile as the Vs section is, over a window's length, when
    `lateral_smoothing`."""
    sections = profile_product(folder, PetroSections)
    grid = sections.soils_smoothed if lateral_smoothing else sections.soils
    if grid is None:
        raise ValueError(TOO_FEW)
    return grid


def get_rock_physics_section(
    folder: str, quantity: RockPhysicsQuantity, lateral_smoothing: bool = False
) -> RockPhysicsGrid:
    """Rock-physics quantity `quantity` along the profile as sigpipe saved it (PetroSections)."""
    sections = profile_product(folder, PetroSections)
    grids = sections.rock_physics_smoothed if lateral_smoothing else sections.rock_physics
    grid = grids.get(quantity)
    if grid is None:
        raise ValueError(TOO_FEW)
    return grid


def get_pseudo_section_comparison(folder: str) -> ComparisonGrids:
    """The picked fundamental modes against the soil columns' as sigpipe saved them
    (PetroComparison)."""
    comparison = profile_product(folder, PetroComparison).comparison
    if comparison is None:
        raise ValueError("Needs 2 windows with a pick and a soil column.")
    return comparison
