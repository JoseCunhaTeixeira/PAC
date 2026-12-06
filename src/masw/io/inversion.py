"""The inversions of an output folder (a run), as PAC's pages read them: sigpipe's inversion of a
window (sigpipe.dataio.inversion.window), and the line's views (sigpipe.dataio.inversion.line) over the
folder's windows."""

import logging
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from masw.io.dispersion_images import xmid_folder
from masw.io.folders import get_xmid_folders
from masw.io.paths import output_folder
from sigpipe.algorithms.inversion.rayleigh.seismic.parameters import InversionParameters
from sigpipe.base.dispersion_curve import Mode
from sigpipe.dataio.inversion.line import (
    DEFAULT_MODEL,
    ComparisonGrids,
    ModelName,
    VelocitySection,
    comparison_grids,
    is_inverted,
    line_section,
    picked_curve,
    predicted_curve,
)
from sigpipe.dataio.inversion.window import WindowSampling, window_sampling
from sigpipe.dataio.run import window_length

logger = logging.getLogger(__name__)


def _units(folder: str) -> list[str]:
    return [xmid_folder(folder, xmid).name for xmid in get_xmid_folders(folder)]


def sample_position(
    folder: str, xmid: float, labels: Sequence[str], parameters: InversionParameters
) -> WindowSampling:
    """The inversion of the window's curves of `labels` before its chains run (sigpipe's
    window_sampling): the job runs them on its workers, then sigpipe's finish_window writes
    PAC's files of their outputs."""
    modes = {Mode.from_label(label) for label in labels}  # pyright: ignore[reportUnhashable]
    return window_sampling(xmid_folder(folder, xmid), parameters, modes)


def list_inversion_status(folder: str) -> list[tuple[float, bool]]:
    return [(xmid, is_inverted(xmid_folder(folder, xmid))) for xmid in get_xmid_folders(folder)]


def get_velocity_section(
    folder: str, model: ModelName = DEFAULT_MODEL, lateral_smoothing: bool = False
) -> VelocitySection:
    """The section of the windows' model `model` on a grid, and each window's column: its model
    and the measures its inversion saved, each read once; nothing measured (sigpipe's
    line_section, the figures' own), smoothed over the run's window length."""
    run_folder = output_folder(folder)
    section = line_section(
        run_folder, _units(folder), model, lateral_smoothing, window_length(run_folder)
    )
    if section is None:
        raise ValueError(
            f"At least two inverted positions are required to build a section in folder={folder}"
        )
    return section


def get_pseudo_section_comparison(
    folder: str, label: str, model: ModelName = DEFAULT_MODEL
) -> ComparisonGrids:
    grids = comparison_grids(output_folder(folder), _units(folder), Mode.from_label(label), model)
    if grids is None:
        raise ValueError(_too_few_comparisons(folder, label))
    return grids


def _too_few_comparisons(folder: str, label: str) -> str:
    return (
        "At least two positions with both a pick and an inversion result are required to build "
        f"a pseudo-section comparison for label={label} in folder={folder}"
    )


@dataclass(slots=True, frozen=True)
class PositionCurves:
    xmid: float
    observed_fs: np.ndarray | None
    observed_vs: np.ndarray | None
    observed_vs_err: np.ndarray | None
    predicted_fs: np.ndarray | None
    predicted_vs: np.ndarray | None
    velocity_type: str


def get_curves_by_position(
    folder: str, label: str, model: ModelName = DEFAULT_MODEL
) -> list[PositionCurves]:
    xmids = get_xmid_folders(folder)
    if not xmids:
        raise ValueError(f"No xmid positions found in folder={folder}")

    mode = Mode.from_label(label)
    result: list[PositionCurves] = []
    for xmid in xmids:
        observed = picked_curve(xmid_folder(folder, xmid), mode)
        predicted = (
            None
            if observed is None
            else predicted_curve(xmid_folder(folder, xmid), observed, model)
        )
        result.append(
            PositionCurves(
                xmid=xmid,
                observed_fs=observed.fs if observed is not None else None,
                observed_vs=observed.vs if observed is not None else None,
                observed_vs_err=observed.vs_err if observed is not None else None,
                predicted_fs=predicted.fs if predicted is not None else None,
                predicted_vs=predicted.vs if predicted is not None else None,
                velocity_type=observed.type.value if observed is not None else "",
            )
        )

    if not any(p.observed_fs is not None or p.predicted_fs is not None for p in result):
        raise ValueError(f"No curve for label '{label}' found in folder={folder}")

    return result
