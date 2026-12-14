"""The figures a run saves (sigpipe's, drawn by PAC's jobs and PACo's workflow), as Visualization
lists and serves them by sigpipe's prefixes (RUN_FIGURE_PREFIXES, WINDOW_FIGURE_PREFIXES): read,
never drawn here. At the run's root, the picks' and the inversions' (sections, pseudo-section
comparisons); in a window's folder, its processing's in its steps' order (the segments selected,
the stacked correlations, their spectra, the image: the seismic inversion's are its card's), then
its petrophysical inversion's; in a record's, its preprocessed traces; and the images PACo's
workflow saved of the windows it compared at each length it tried (runs.trial_figure)."""

from pathlib import Path

from paco.workflow.record import read_workflow_record
from sigpipe.applications.line.folder import (
    RUN_FIGURE_PREFIXES,
    WINDOW_FIGURE_PREFIXES,
    XMID_MARGIN_M,
    xmid_of,
)

from pac.io.paths import run_path, window_path
from pac.io.quality.files import run_manifest
from pac.io.quality.inversion import FIGURES
from pac.io.quality.runs import trial_figure


def unit_folder(folder: str, xmid_m: float | None = None, record: str | None = None) -> Path:
    """Run `folder`'s root, its window at `xmid_m` or its record `record` (by name, as its
    manifest has it); ValueError when it has none."""
    if xmid_m is not None:
        return window_path(folder, xmid_m)
    run_folder = run_path(folder)
    if record is None:
        return run_folder
    found = next((one for one in run_manifest(folder).records if one.name == record), None)
    if found is None:
        raise ValueError(f"Run {folder} has no record {record}.")
    path = run_folder / found.folder
    if not path.is_dir():
        raise ValueError(f"Run {folder} has no folder {path.name}.")
    return path


def run_figures(folder: str, xmid_m: float | None = None, record: str | None = None) -> list[str]:
    """The figures saved at run `folder`'s root (its sections first, then its pseudo-section
    comparisons; each view as the windows' columns or by frequency before its smoothed one or
    by wavelength), in its window at `xmid_m` (its processing's, in their steps' order) or in its
    record `record`, by name."""
    base = unit_folder(folder, xmid_m, record)
    names = [path.name for path in base.glob("*.png") if path.is_file()]
    if xmid_m is None and record is None:
        names = [name for name in names if name.startswith(RUN_FIGURE_PREFIXES)]
        return sorted(names, key=lambda name: ("PseudoSection" in name, name))
    if xmid_m is not None:
        names = [name for name in names if name.startswith(WINDOW_FIGURE_PREFIXES)]
        return sorted(
            names,
            key=lambda name: (
                next(
                    i for i, prefix in enumerate(WINDOW_FIGURE_PREFIXES) if name.startswith(prefix)
                ),
                name,
            ),
        )
    return sorted(names)


def run_figure_path(
    folder: str, name: str, xmid_m: float | None = None, record: str | None = None
) -> Path:
    """Where run `folder` keeps its figure `name` (run_figures', or one of its window's inversion's
    figures, which its card shows), nothing else."""
    path = unit_folder(folder, xmid_m, record) / name
    inverted = xmid_m is not None and name in FIGURES.values() and path.is_file()
    if not inverted and name not in run_figures(folder, xmid_m, record):
        raise ValueError(f"Run {folder} has no figure {name}.")
    return path


def trial_figure_path(folder: str, window_receiver_count: int, xmid_m: float) -> Path:
    """The image the workflow saved of the window whose middle lies within sigpipe's
    XMID_MARGIN_M of `xmid_m`, at the length of `window_receiver_count` receivers it tried, as run
    `folder`'s record lists them; ValueError where it lists none, FileNotFoundError where the
    image is not there."""
    run_folder = run_path(folder)
    record = read_workflow_record(run_folder)
    tried = () if record is None else record.tried_lengths
    windows = [
        window
        for one in tried
        if one.window_receiver_count == window_receiver_count
        for window in one.windows
        if abs(xmid_of(window) - xmid_m) <= XMID_MARGIN_M
    ]
    if not windows:
        raise ValueError(
            f"Run {folder} tried no window at {xmid_m:g} m of {window_receiver_count} receivers."
        )
    path = trial_figure(run_folder, window_receiver_count, windows[0])
    if not path.is_file():
        raise FileNotFoundError(f"Run {folder} saved no image at {xmid_m:g} m at that length.")
    return path
