"""Seismic inversions of a run's positions, as PAC's inversion job does them: sigpipe's inversion
of each position (invert_line, sigpipe.applications.line.inversion: every position's chains share
the job's workers, each on whichever is free, the costliest first; a window's files replace its
own only once it succeeded), with what is PAC's around it: its config and outcome files, the run
held while the job writes it, each window's history, and, stopped or not, the line saved again
with its figures (sigpipe's save_line). Stoppable: see sigpipe.running.stopping."""

import json
import logging
import threading
from collections.abc import Callable, Iterable
from dataclasses import asdict
from pathlib import Path
from typing import cast

from masw.bookkeeping.changes import record_inversion
from masw.bookkeeping.history import redone
from masw.bookkeeping.locks import writing
from masw.io.dispersion_images import xmid_folder
from masw.io.paths import processing_folder
from masw.models.inversion import InversionRunConfig
from masw.runners.computing import WindowError
from sigpipe.applications.line.inversion import invert_line
from sigpipe.applications.line.manifest import InversionOutcome
from sigpipe.applications.line.products import save_line, save_line_figures
from sigpipe.running.tasks import Stopped

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int, "WindowError | None"], None]


def run_inversion(
    config: InversionRunConfig,
    on_progress: ProgressCallback | None = None,
    stop: threading.Event | None = None,
) -> list[WindowError]:
    """The failed positions; Stopped once `stop` is set: the positions that finished kept, the
    others as they were. Stopped or not, the line saved again with its figures, made of the
    windows as the job leaves them. The job holds the run while it writes it, shared with PAC's
    pages (the assistant kept out meanwhile); one the assistant writes fails the job, saying
    so."""
    run_folder = processing_folder(config.folder)
    with writing(run_folder):
        try:
            return _run_inversion(config, on_progress, stop)
        finally:
            try:
                save_line_figures(run_folder, save_line(run_folder))
            except Exception:
                logger.exception("Failed to save the line of folder=%s", config.folder)


def _run_inversion(
    config: InversionRunConfig,
    on_progress: ProgressCallback | None,
    stop: threading.Event | None,
) -> list[WindowError]:
    total = len(config.positions_m)

    logger.info(
        "Starting inversion: %d positions, %d workers",
        total,
        config.workers,
    )

    run_folder = processing_folder(config.folder)
    run_folder.mkdir(parents=True, exist_ok=True)
    (run_folder / "seismic_inversion_config.json").write_text(
        config.model_dump_json(indent=2), encoding="utf-8"
    )

    xmids_m = {xmid_folder(config.folder, xmid_m).name: xmid_m for xmid_m in config.positions_m}
    errors: dict[str, WindowError] = {}
    if on_progress is not None:
        on_progress(0, total, None)

    def on_window(done: int, total: int, outcome: InversionOutcome) -> None:
        error = None
        if outcome.error_type is not None:
            error = WindowError(
                xmid_m=xmids_m[outcome.unit],
                error_type=outcome.error_type,
                message=outcome.message or "",
                traceback=outcome.traceback or "",
            )
            errors[outcome.unit] = error
            logger.error("Inversion failed for xmid=%.2f: %s", error.xmid_m, error.message)
        else:
            # In place (sigpipe set aside all its old results): its earlier attempts forgotten,
            # the change in its history.
            window = run_folder / outcome.unit
            redone(window, "inversion", outcome.aside)
            record_inversion(window, config.modes, config.prior, config.sampling, outcome.aside)
            logger.info("Finished xmid=%.2f", xmids_m[outcome.unit])
        if on_progress is not None:
            on_progress(done, total, error)

    try:
        outcomes = invert_line(
            run_folder,
            list(xmids_m),
            config.prior,
            config.sampling,
            config.modes,
            config.workers,
            on_window,
            stop,
        )
    except Stopped as stopped:
        finished = cast(tuple[InversionOutcome, ...], stopped.kept or ())
        _write_outcome(run_folder, finished, xmids_m, errors)
        logger.info("Inversion stopped: %d of %d positions finished", len(finished), total)
        raise

    _write_outcome(run_folder, outcomes, xmids_m, errors)
    logger.info("%d/%d succeeded, %d failed", total - len(errors), total, len(errors))
    return list(errors.values())


def _write_outcome(
    run_folder: Path,
    outcomes: Iterable[InversionOutcome],
    xmids_m: dict[str, float],
    errors: dict[str, WindowError],
) -> None:
    """The positions that finished, by xmid, with their status and duration: the time each one's
    chains, files and measures took in the workers."""
    results: list[dict[str, object]] = [
        {"xmid_m": xmids_m[outcome.unit], "status": "success", "duration_s": outcome.duration_s}
        if outcome.error_type is None
        else {
            "xmid_m": xmids_m[outcome.unit],
            "status": "failed",
            "duration_s": None,
            **asdict(errors[outcome.unit]),
        }
        for outcome in sorted(outcomes, key=lambda one: xmids_m[one.unit])
    ]
    (run_folder / "seismic_inversion_outcome.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
