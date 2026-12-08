"""The inversions of an output folder (a run), as PAC's pages read them: the line's section and
comparisons as sigpipe saved them (sigpipe.applications.line.inversion_products)."""

from masw.io.quality.files import line_product
from sigpipe.applications.line.inversion_products import InversionComparisons, InversionSection
from sigpipe.objects.dispersion.sections import ComparisonGrids
from sigpipe.objects.grounds.sections import LineSection


def get_velocity_section(folder: str, lateral_smoothing: bool = False) -> LineSection:
    """The line's section of the windows' models as sigpipe saved it (InversionSection), smoothed
    along the line or as the windows' columns."""
    saved = line_product(folder, InversionSection)
    section = saved.smoothed if lateral_smoothing else saved.plain
    if section is None:
        raise ValueError("Needs 2 inverted windows.")
    return section


def get_pseudo_section_comparison(folder: str, mode: int) -> ComparisonGrids:
    """Mode `mode`'s picked curves against the models' as sigpipe saved them
    (InversionComparisons)."""
    comparisons = line_product(folder, InversionComparisons).comparisons.values()
    grids = next((one for one in comparisons if one.mode == mode), None)
    if grids is None:
        raise ValueError("Needs 2 windows with a pick and a model.")
    return grids
