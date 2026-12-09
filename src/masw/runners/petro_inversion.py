import json
import logging
import threading
from collections.abc import Callable, Iterable
from dataclasses import asdict
from pathlib import Path
from typing import cast

from masw.bookkeeping.changes import record_soils
from masw.bookkeeping.history import redone
from masw.bookkeeping.locks import writing
from masw.io.dispersion_images import xmid_folder
from masw.io.paths import processing_folder
from masw.io.quality.petro import CONFIG_FILE
from masw.io.silex_models import model_folder
from masw.models.petro_inversion import PetroInversionRunConfig
from masw.runners.computing import WindowError
from sigpipe.applications.line.manifest import PetroOutcome
from sigpipe.applications.line.petro import invert_line_petro
from sigpipe.applications.line.products import save_line, save_line_figures
from sigpipe.running.tasks import Stopped

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int, "WindowError | None"], None]


def run_petro_inversion(
    config: PetroInversionRunConfig,
    on_progress: ProgressCallback | None = None,
    stop: threading.Event | None = None,
) -> list[WindowError]:
    """sigpipe's petrophysical inversion of the selected positions (sigpipe.applications.line.petro), with
    PAC's config and outcome files, on the Silex model the config names (bundled or imported: an
    unknown name fails the job, saying which models there are). Stopped once `stop` is set: the
    positions that finished kept, the others as they were. Stopped or not, the line saved again
    with its figures (sigpipe's save_line, with the job's model): the soil sections over every
    window holding a model, those inverted before included, and the model's coverage of each
    window's curve, those that failed included. The job holds the run while it writes it, shared
    with PAC's pages (the assistant kept out meanwhile); one the assistant writes fails the job,
    saying so."""
    model_dir = model_folder(config.model_name)
    run_folder = processing_folder(config.folder)
    with writing(run_folder):
        try:
            return _run_petro_inversion(config, model_dir, on_progress, stop)
        finally:
            try:
                save_line_figures(run_folder, save_line(run_folder, model_dir))
            except Exception:
                logger.exception("Failed to save the line of folder=%s", config.folder)


def _run_petro_inversion(
    config: PetroInversionRunConfig,
    model_dir: Path,
    on_progress: ProgressCallback | None,
    stop: threading.Event | None,
) -> list[WindowError]:
    total = len(config.positions_m)
    logger.info(
        "Starting petro inversion: %d positions, model=%s, %d workers",
        total,
        config.model_name,
        config.workers,
    )

    run_folder = processing_folder(config.folder)
    run_folder.mkdir(parents=True, exist_ok=True)
    (run_folder / CONFIG_FILE).write_text(config.model_dump_json(indent=2), encoding="utf-8")

    xmids_m = {xmid_folder(config.folder, xmid_m).name: xmid_m for xmid_m in config.positions_m}
    errors: dict[str, WindowError] = {}
    if on_progress is not None:
        on_progress(0, total, None)

    def on_window(done: int, total: int, outcome: PetroOutcome) -> None:
        error = None
        if outcome.model is None:
            error = WindowError(
                xmid_m=xmids_m[outcome.unit],
                error_type=outcome.error_type or "Error",
                message=outcome.message or "",
                traceback=outcome.traceback or "",
            )
            errors[outcome.unit] = error
            logger.error("Petro inversion failed for xmid=%.2f: %s", error.xmid_m, error.message)
        else:
            # In place (sigpipe set aside all its old results): its earlier attempts forgotten,
            # the change in its history.
            window = run_folder / outcome.unit
            redone(window, "petro_inversion", outcome.aside)
            record_soils(window, config.model_name, outcome.aside)
            logger.info("Finished xmid=%.2f", xmids_m[outcome.unit])
        if on_progress is not None:
            on_progress(done, total, error)

    try:
        outcomes = invert_line_petro(
            run_folder, list(xmids_m), model_dir, config.workers, on_window, stop
        )
    except Stopped as stopped:
        finished = cast(tuple[PetroOutcome, ...], stopped.kept or ())
        _write_outcome(run_folder, finished, xmids_m, errors)
        logger.info("Petro inversion stopped: %d of %d positions finished", len(finished), total)
        raise

    _write_outcome(run_folder, outcomes, xmids_m, errors)
    logger.info("%d/%d succeeded, %d failed", total - len(errors), total, len(errors))
    return list(errors.values())


def _write_outcome(
    run_folder: Path,
    outcomes: Iterable[PetroOutcome],
    xmids_m: dict[str, float],
    errors: dict[str, WindowError],
) -> None:
    """The positions that finished, by xmid, with their status and duration."""
    results: list[dict[str, object]] = [
        {"xmid_m": xmids_m[outcome.unit], "status": "success", "duration_s": outcome.duration_s}
        if outcome.model is not None
        else {
            "xmid_m": xmids_m[outcome.unit],
            "status": "failed",
            "duration_s": None,
            **asdict(errors[outcome.unit]),
        }
        for outcome in sorted(outcomes, key=lambda one: xmids_m[one.unit])
    ]
    (run_folder / "petro_inversion_outcome.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
