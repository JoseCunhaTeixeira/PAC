"""A profile processed, as PAC's run job does it: sigpipe's run (sigpipe.runs), and its
failed windows as the job's errors, each with its traceback. Stoppable: see
sigpipe.runs.stopping."""

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from masw.io.paths import OUTPUT_DIR, PACKAGES, workspace
from masw.io.quality.dispersion import measure_windows
from masw.io.quality.records import measure_records
from masw.models.processing import ProcessingRequest
from sigpipe.dataio.run import RunManifest, WindowOutcome
from sigpipe.runs import Stopped, run_processing

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int, "WindowError | None"], None]


@dataclass
class WindowError:
    xmid: float
    error_type: str
    message: str
    traceback: str


def run_compute(
    request: ProcessingRequest,
    on_progress: ProgressCallback | None = None,
    stop: threading.Event | None = None,
) -> tuple[str, list[WindowError]]:
    """The run's output folder (<profile>/<run_id>), and its failed windows; Stopped, once
    `stop` is set (with the run's manifest when windows had finished, which it keeps)."""
    logger.info(
        "Starting %s processing of %s, %d workers",
        request.mode.value,
        request.profile,
        request.workers,
    )
    try:
        manifest = run_processing(
            request.profile,
            request.mode,
            request.overrides,
            workspace(request.workers),
            on_progress=None
            if on_progress is None
            else lambda done, total: on_progress(done, total, None),
            packages=PACKAGES,
            stop=stop,
        )
    except Stopped as stopped:
        if isinstance(stopped.kept, RunManifest):
            _measure(stopped.kept)
        raise
    folder = f"{manifest.profile.name}/{manifest.run_id}"
    _measure(manifest)
    errors = [
        window_error(OUTPUT_DIR / folder, outcome)
        for outcome in manifest.windows
        if outcome.status == "failed"
    ]
    logger.info(
        "%d/%d succeeded, %d failed",
        len(manifest.windows) - len(errors),
        len(manifest.windows),
        len(errors),
    )
    return folder, errors


def _measure(manifest: RunManifest) -> None:
    """The measures of the run's preprocessed records and of its windows' stacked correlations,
    saved beside them: Visualization reads them and never measures."""
    run_folder = OUTPUT_DIR / manifest.profile.name / manifest.run_id
    try:
        measure_records(run_folder)
        measure_windows(run_folder)
    except OSError, ValueError:
        logger.warning("The run %s was not measured", manifest.run_id, exc_info=True)


def window_error(run_folder: Path, outcome: WindowOutcome) -> WindowError:
    """A failed window as the job reports it: the error's type and message, and its traceback
    from the window's error.log."""
    error_type, _, message = (outcome.error or "").partition(": ")
    log = run_folder / outcome.folder / "error.log"
    return WindowError(
        xmid=outcome.xmid,
        error_type=error_type,
        message=message,
        traceback=log.read_text(encoding="utf-8") if log.exists() else "",
    )
