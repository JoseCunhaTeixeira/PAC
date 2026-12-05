import json
import logging
import threading
from collections.abc import Callable, Iterable
from dataclasses import asdict
from pathlib import Path
from typing import cast

from masw.io.changes import record_soils
from masw.io.dispersion_images import xmid_folder
from masw.io.folders import get_xmid_folders
from masw.io.history import redone, writing
from masw.io.paths import output_folder
from masw.io.quality.petro import CONFIG_FILE, MEASURES_FILE
from masw.models.petro_inversion import PetroInversionRunConfig
from masw.runners.computing import WindowError
from sigpipe.algorithms.quality.soil import SoilLimits
from sigpipe.dataio.petro_model.measuring import measure_petro
from sigpipe.dataio.run import window_length
from sigpipe.runs import Stopped
from sigpipe.runs.petro import PetroOutcome, invert_line_petro, save_line_sections

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int, "WindowError | None"], None]


def run_petro_inversion(
    config: PetroInversionRunConfig,
    on_progress: ProgressCallback | None = None,
    stop: threading.Event | None = None,
) -> list[WindowError]:
    """sigpipe's petrophysical inversion of the selected positions (sigpipe.runs.petro), with
    PAC's config and outcome files, then the line's sections. Stopped once `stop` is set: the
    positions that finished kept, the others as they were, the sections left as they were. The
    job holds the run while it writes it, shared with PAC's pages (the assistant kept out
    meanwhile); one the assistant writes fails the job, saying so."""
    with writing(output_folder(config.folder)):
        return _run_petro_inversion(config, on_progress, stop)


def _run_petro_inversion(
    config: PetroInversionRunConfig,
    on_progress: ProgressCallback | None,
    stop: threading.Event | None,
) -> list[WindowError]:
    total = len(config.positions)
    logger.info(
        "Starting petro inversion: %d positions, model=%s, %d workers",
        total,
        config.model_name,
        config.n_workers,
    )

    out_dir = output_folder(config.folder)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / CONFIG_FILE).write_text(config.model_dump_json(indent=2), encoding="utf-8")

    xmids = {xmid_folder(config.folder, xmid).name: xmid for xmid in config.positions}
    errors: dict[str, WindowError] = {}
    if on_progress is not None:
        on_progress(0, total, None)

    def on_window(done: int, total: int, outcome: PetroOutcome) -> None:
        error = None
        if outcome.model is None:
            error = WindowError(
                xmid=xmids[outcome.unit],
                error_type=outcome.error_type or "Error",
                message=outcome.message or "",
                traceback=outcome.traceback or "",
            )
            errors[outcome.unit] = error
            logger.error("Petro inversion failed for xmid=%.2f: %s", error.xmid, error.message)
        else:
            # In place (sigpipe set aside all its old results): its earlier attempts forgotten,
            # the change in its history.
            window = out_dir / outcome.unit
            redone(window, "petro_inversion", outcome.aside)
            _measure(window, config.model_name)
            record_soils(window, config.model_name, outcome.aside)
            logger.info("Finished xmid=%.2f", xmids[outcome.unit])
        if on_progress is not None:
            on_progress(done, total, error)

    try:
        outcomes = invert_line_petro(
            out_dir, list(xmids), config.model_name, config.n_workers, on_window, stop
        )
    except Stopped as stopped:
        finished = cast(tuple[PetroOutcome, ...], stopped.kept or ())
        _write_outcome(out_dir, finished, xmids, errors)
        logger.info("Petro inversion stopped: %d of %d positions finished", len(finished), total)
        raise

    _write_outcome(out_dir, outcomes, xmids, errors)
    logger.info("%d/%d succeeded, %d failed", total - len(errors), total, len(errors))

    # Over every window of the folder holding a model, those inverted before included.
    units = [xmid_folder(config.folder, xmid).name for xmid in get_xmid_folders(config.folder)]
    save_line_sections(out_dir, units, window_length(out_dir))

    return list(errors.values())


def _measure(window: Path, model_name: str) -> None:
    """The soil column's measures (its fit to the pick), saved where the assistant saves its
    own: Visualization reads them and never measures."""
    try:
        measures = measure_petro(window, model_name, (), SoilLimits().n_bands)
    except ValueError:
        logger.warning("The soil column of %s was not measured", window.name, exc_info=True)
        return
    (window / MEASURES_FILE).write_text(measures.model_dump_json(indent=2), encoding="utf-8")


def _write_outcome(
    out_dir: Path,
    outcomes: Iterable[PetroOutcome],
    xmids: dict[str, float],
    errors: dict[str, WindowError],
) -> None:
    """The positions that finished, by xmid, with their status and duration."""
    results: list[dict[str, object]] = [
        {"xmid": xmids[outcome.unit], "status": "success", "duration_s": outcome.duration_s}
        if outcome.model is not None
        else {
            "xmid": xmids[outcome.unit],
            "status": "failed",
            "duration_s": None,
            **asdict(errors[outcome.unit]),
        }
        for outcome in sorted(outcomes, key=lambda one: xmids[one.unit])
    ]
    (out_dir / "petro_inversion_outcome.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
