"""The inversions of an output folder (a run), as PAC's pages read them: sigpipe's inversion of a
window (sigpipe.dataio.inversion.window), and the line's section and comparisons as sigpipe saved
them (sigpipe.dataio.inversion.line)."""

from collections.abc import Sequence

from masw.io.dispersion_images import xmid_folder
from masw.io.quality.files import line_product
from sigpipe.algorithms.inversion.rayleigh.seismic.parameters import InversionParameters
from sigpipe.base.dispersion_curve import Mode
from sigpipe.dataio.inversion.line import (
    ComparisonGrids,
    InversionComparisons,
    InversionSection,
    VelocitySection,
)
from sigpipe.dataio.inversion.window import WindowSampling, window_sampling


def sample_position(
    folder: str, xmid: float, labels: Sequence[str], parameters: InversionParameters
) -> WindowSampling:
    """The inversion of the window's curves of `labels` before its chains run (sigpipe's
    window_sampling): the job runs them on its workers, then sigpipe's finish_window writes
    PAC's files of their outputs."""
    modes = {Mode.from_label(label) for label in labels}  # pyright: ignore[reportUnhashable]
    return window_sampling(xmid_folder(folder, xmid), parameters, modes)


def get_velocity_section(folder: str, lateral_smoothing: bool = False) -> VelocitySection:
    """The line's section of the windows' models as sigpipe saved it (InversionSection), smoothed
    along the line or as the windows' columns."""
    saved = line_product(folder, InversionSection)
    section = saved.smoothed if lateral_smoothing else saved.plain
    if section is None:
        raise ValueError("Needs 2 inverted windows.")
    return section


def get_pseudo_section_comparison(folder: str, label: str) -> ComparisonGrids:
    """Mode `label`'s picked curves against the models' as sigpipe saved them
    (InversionComparisons)."""
    grids = line_product(folder, InversionComparisons).comparisons.get(label)
    if grids is None:
        raise ValueError("Needs 2 windows with a pick and a model.")
    return grids
