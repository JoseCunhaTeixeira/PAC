"""A drawing's records made, as PAC's modeling job makes them: sigpipe's read_description of
the drawing's saved line, model_line (each shot SPECFEM2D's, `workers` runs at once, their progress
told, stopped at will) and write_line, into the drawing's folder as its RECORDS_FOLDER, a
synthetic profile that PAC's processing pages list, read and process as any (masw.io.profiles).
The records made before are replaced once the new ones are made, written beside them in a hidden
scratch folder of the drawing's, so that a failed or stopped making leaves them as they were; a
shot's waves saved from them (WAVEFIELDS_FOLDER) go with them. And what this machine offers the
making (machine)."""

import logging
import os
import shutil
import tempfile
import threading
from pathlib import Path

from masw.io.drawings import RECORDS_FOLDER, WAVEFIELDS_FOLDER
from masw.io.paths import MODELING_DIR
from masw.models.modeling import Machine
from masw.runners.computing import ProgressCallback, WindowError
from sigpipe.algorithms.forward.waveform.fullwave.programs import describe, find_programs
from sigpipe.applications.line.modelling import (
    DESCRIPTION_FILE,
    model_line,
    read_description,
    write_line,
)

logger = logging.getLogger(__name__)


def run_modeling(
    drawing: str,
    workers: int,
    on_progress: ProgressCallback | None = None,
    stop: threading.Event | None = None,
) -> list[WindowError]:
    """The records of drawing `drawing` (its saved line) made, `workers` SPECFEM2D runs at once,
    `on_progress` told the runs done of their total, and written into the drawing's folder as its
    RECORDS_FOLDER, in place of the records made there before, whose waves (WAVEFIELDS_FOLDER) go;
    no window's error of its own. Stopped once `stop` is set, nothing written; model_line's errors
    (ValueError where the physics refuses the line, ProgramsMissing where SPECFEM2D is found
    nowhere)."""
    folder = MODELING_DIR / drawing
    logger.info("Making the records of drawing %s, %d workers", drawing, workers)
    line = model_line(
        read_description(folder / DESCRIPTION_FILE),
        workers,
        on_progress=None
        if on_progress is None
        else lambda done, total: on_progress(done, total, None),
        stop=stop,
    )
    with tempfile.TemporaryDirectory(dir=folder, prefix=".modeling-") as scratch:
        made, replaced = Path(scratch) / "made", Path(scratch) / "replaced"
        write_line(line, made)
        if (folder / RECORDS_FOLDER).exists():
            (folder / RECORDS_FOLDER).rename(replaced)
        made.rename(folder / RECORDS_FOLDER)
    shutil.rmtree(folder / WAVEFIELDS_FOLDER, ignore_errors=True)  # the records' before
    logger.info("Made the records of drawing %s: %d records", drawing, len(line.records))
    return []


def machine() -> Machine:
    """This machine's Machine: SPECFEM2D's programs where sigpipe's find_programs finds them, told
    by its describe; none, and the reason it says (how to install them), where it raises
    ProgramsMissing or, a RuntimeError too, where Docker is installed but does not answer."""
    cores = os.cpu_count() or 1
    try:
        programs = find_programs()
    except RuntimeError as missing:  # ProgramsMissing, or Docker that does not answer
        return Machine(cores=cores, specfem2d=None, specfem2d_check=str(missing))
    return Machine(cores=cores, specfem2d=programs, specfem2d_check=describe(programs))
