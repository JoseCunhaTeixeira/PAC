"""The inversions of an output folder (a run), as PAC's pages read them: sigpipe's inversion of a
window (sigpipe.dataio.inversion.window), and the line's section and comparisons as sigpipe saved
them (sigpipe.dataio.inversion.line)."""

from collections.abc import Sequence

from masw.io.dispersion_images import xmid_folder
from masw.io.quality.files import line_product
from sigpipe.dataio.inversion.line import (
    ComparisonGrids,
    InversionComparisons,
    InversionSection,
    LineSection,
)
from sigpipe.dataio.inversion.window import WindowParts, window_parts
from sigpipe.objects.inversion import AnyPrior, Sampling


def position_parts(
    folder: str, xmid: float, modes: Sequence[int], prior: AnyPrior, sampling: Sampling
) -> WindowParts:
    """The inversion of the window's curves of `modes` before its chains run (sigpipe's
    window_parts): the job runs them on its workers, then sigpipe's finish_window writes
    PAC's files of their outputs."""
    return window_parts(xmid_folder(folder, xmid), prior, sampling, modes)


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
