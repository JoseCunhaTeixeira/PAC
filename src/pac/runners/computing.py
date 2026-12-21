"""A profile processed, as PAC's run job does it: sigpipe's profile runner
(sigpipe.applications.profile.runner), and its failed windows as the job's errors, each with its
traceback. Stoppable: see sigpipe.running.stopping."""

import logging
import threading
from collections.abc import Callable
from pathlib import Path

from sigpipe.applications.profile.folder import ERROR_LOG_FILE
from sigpipe.applications.profile.manifest import WindowOutcome
from sigpipe.applications.profile.runner import run_profile

from pac.io.paths import PACKAGES, PROCESSING_DIR
from pac.io.profiles import load_profile
from pac.models.jobs import WindowError
from pac.models.processing import ProcessingRequest

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int, WindowError | None], None]


def sigpipe_progress(on_progress: ProgressCallback | None) -> Callable[[int, int], None] | None:
    """`on_progress` told as sigpipe tells a progress: its steps done of their total, no window's
    error."""
    return None if on_progress is None else lambda done, total: on_progress(done, total, None)


def run_compute(
    request: ProcessingRequest,
    on_progress: ProgressCallback | None = None,
    stop: threading.Event | None = None,
) -> tuple[str, list[WindowError]]:
    """The run's folder (<profile>/<run_id> in the processing folder), and its failed windows;
    Stopped, once `stop` is set (with the run's manifest when windows had finished, which it
    keeps)."""
    logger.info(
        "Starting %s processing of %s, %d workers",
        request.processing.mode.value,
        request.profile,
        request.workers,
    )
    profile_path, profile = load_profile(request.profile)
    manifest = run_profile(
        request.processing,
        profile,
        profile_path,
        PROCESSING_DIR / profile.name,
        workers=request.workers,
        on_progress=sigpipe_progress(on_progress),
        packages=PACKAGES,
        stop=stop,
    )
    folder = f"{manifest.profile.name}/{manifest.run_id}"
    errors = [
        window_error(PROCESSING_DIR / folder, outcome)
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


def window_error(run_folder: Path, outcome: WindowOutcome) -> WindowError:
    """A failed window as the job reports it: the error's type and message, and its traceback
    from the window's error log (sigpipe's ERROR_LOG_FILE)."""
    error_type, _, message = (outcome.error or "").partition(": ")
    log = run_folder / outcome.folder / ERROR_LOG_FILE
    return WindowError(
        xmid_m=outcome.xmid_m,
        error_type=error_type,
        message=message,
        traceback=log.read_text(encoding="utf-8") if log.exists() else "",
        refused=outcome.refused,
    )
