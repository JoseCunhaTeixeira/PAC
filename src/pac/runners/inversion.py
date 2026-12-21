"""A run's positions inverted, as PAC's two inversion jobs do it: seismically (sigpipe's
invert_profile, sigpipe.applications.profile.inversion: every position's chains share the job's
workers, each on whichever is free, the costliest first) or petrophysically (invert_profile_petro,
sigpipe.applications.profile.petro, on the Silex model the config names); a window's files replace
its own only once it succeeded. What is PAC's around sigpipe's call: the run held while the job
writes it (shared, as PAC's pages and jobs hold it: see pac.bookkeeping.locks), each window's
history, and, stopped or not, the profile saved again with its figures (sigpipe's
save_profile_products). Stoppable: see sigpipe.running.stopping."""

import logging
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

from sigpipe.applications.profile.inversion import invert_profile
from sigpipe.applications.profile.manifest import InversionOutcome, PetroOutcome
from sigpipe.applications.profile.petro import invert_profile_petro
from sigpipe.applications.profile.products import save_profile_figures, save_profile_products

from pac.bookkeeping.changes import record_inversion, record_soils
from pac.bookkeeping.history import redone
from pac.bookkeeping.locks import writing
from pac.io.paths import run_path, window_path
from pac.io.quality.petro import CONFIG_FILE
from pac.io.silex_models import model_folder
from pac.models.inversion import InversionRunConfig
from pac.models.jobs import WindowError
from pac.models.petro_inversion import PetroInversionRunConfig
from pac.runners.computing import ProgressCallback

logger = logging.getLogger(__name__)

type Stage = Literal["inversion", "petro_inversion"]
type Outcome = InversionOutcome | PetroOutcome
# What is told each window's outcome as it ends: those ended, of the total.
type OnWindow = Callable[[int, int, Outcome], None]


def run_inversion(
    config: InversionRunConfig,
    on_progress: ProgressCallback | None = None,
    stop: threading.Event | None = None,
) -> list[WindowError]:
    """The failed positions of `config`'s seismic inversion; Stopped once `stop` is set: the
    positions that finished kept, the others as they were. Stopped or not, the profile saved again
    with its figures, made of the windows as the job leaves them."""

    def invert(run_folder: Path, units: list[str], on_window: OnWindow) -> None:
        invert_profile(
            run_folder,
            units,
            config.prior,
            config.sampling,
            config.modes,
            config.workers,
            on_window,
            stop,
        )

    def record(window: Path, aside: str | None) -> None:
        record_inversion(window, config.modes, config.prior, config.sampling, aside)

    logger.info(
        "Starting inversion: %d positions, %d workers", len(config.positions_m), config.workers
    )
    return _invert(config.folder, config.positions_m, "inversion", invert, record, on_progress)


def run_petro_inversion(
    config: PetroInversionRunConfig,
    on_progress: ProgressCallback | None = None,
    stop: threading.Event | None = None,
) -> list[WindowError]:
    """The failed positions of `config`'s petrophysical inversion, on the Silex model it names
    (bundled or imported: an unknown name fails the job, saying which models there are); Stopped
    once `stop` is set, as run_inversion. Stopped or not, the profile saved again with its figures
    (sigpipe's save_profile_products, with the job's model): the soil sections over every window
    holding a model, those inverted before included, and the model's coverage of each window's
    curve, those that failed included. The config kept in the run's folder (CONFIG_FILE): its
    measuring reads the model it names."""
    silex_model_folder = model_folder(config.model_name)

    def invert(run_folder: Path, units: list[str], on_window: OnWindow) -> None:
        (run_folder / CONFIG_FILE).write_text(config.model_dump_json(indent=2), encoding="utf-8")
        invert_profile_petro(run_folder, units, silex_model_folder, config.workers, on_window, stop)

    def record(window: Path, aside: str | None) -> None:
        record_soils(window, config.model_name, aside)

    logger.info(
        "Starting petro inversion: %d positions, model=%s, %d workers",
        len(config.positions_m),
        config.model_name,
        config.workers,
    )
    return _invert(
        config.folder,
        config.positions_m,
        "petro_inversion",
        invert,
        record,
        on_progress,
        silex_model_folder,
    )


def _invert(
    folder: str,
    positions_m: Sequence[float],
    stage: Stage,
    invert: Callable[[Path, list[str], OnWindow], None],
    record: Callable[[Path, str | None], None],
    on_progress: ProgressCallback | None,
    silex_model_folder: Path | None = None,
) -> list[WindowError]:
    """`stage` of run `folder`'s windows at `positions_m`, by `invert` (sigpipe's, given the run's
    folder, the window folders and what is told each one's outcome), the run held meanwhile: each
    window that failed a WindowError, each that succeeded its earlier attempts forgotten and its
    change recorded (`record`, given the window's folder and where its replaced files were set
    aside). Stopped or not, the profile saved again with its figures (with the Silex model in
    `silex_model_folder`, where one is given)."""
    run_folder = run_path(folder)
    xmids_m = {window_path(folder, xmid_m).name: xmid_m for xmid_m in positions_m}
    errors: list[WindowError] = []

    def on_window(done: int, total: int, outcome: Outcome) -> None:
        error = None
        if outcome.error_type is not None:
            error = WindowError(
                xmid_m=xmids_m[outcome.unit],
                error_type=outcome.error_type,
                message=outcome.message or "",
                traceback=outcome.traceback or "",
                refused=outcome.refused,
            )
            errors.append(error)
            logger.error("%s failed for xmid=%.2f: %s", stage, error.xmid_m, error.message)
        else:
            # In place (sigpipe set aside all its old results): its earlier attempts forgotten,
            # the change in its history.
            window = run_folder / outcome.unit
            redone(window, stage, outcome.aside)
            record(window, outcome.aside)
            logger.info("Finished xmid=%.2f", xmids_m[outcome.unit])
        if on_progress is not None:
            on_progress(done, total, error)

    with writing(run_folder):
        try:
            if on_progress is not None:
                on_progress(0, len(xmids_m), None)
            invert(run_folder, list(xmids_m), on_window)
            logger.info("%d/%d succeeded", len(xmids_m) - len(errors), len(xmids_m))
            return errors
        finally:
            try:
                save_profile_figures(
                    run_folder, save_profile_products(run_folder, silex_model_folder)
                )
            except Exception:
                logger.exception("Failed to save the profile of folder=%s", folder)
