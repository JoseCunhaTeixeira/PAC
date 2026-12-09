"""A drawing's line made, as PAC's modelling job makes it: sigpipe's read_description of the
drawing's saved line, model_line (each shot SPECFEM2D's, `workers` runs at once, their progress
told, stopped at will) and write_line, into the input folder as the profile named as the drawing,
which PAC's pages open as any. A folder of the input folder that write_line did not write (no
DESCRIPTION_FILE: a profile of the user's) is never replaced (ProfileTaken, checked before the
making and before the writing); a line made before is, once the new one is made and written beside
it, so that a failed or stopped making leaves it as it was. And what this machine offers the
making (machine)."""

import logging
import os
import tempfile
import threading
from pathlib import Path

from masw.io.paths import DRAWINGS_DIR, INPUT_DIR
from masw.models.modelling import Machine
from masw.runners.computing import ProgressCallback, WindowError
from sigpipe.algorithms.forward.waveform.fullwave.programs import describe, find_programs
from sigpipe.applications.line.modelling import (
    DESCRIPTION_FILE,
    model_line,
    read_description,
    write_line,
)

logger = logging.getLogger(__name__)


class ProfileTaken(ValueError):
    """The input folder holds a profile named as the drawing that no drawing's line made."""


def check_replaceable(drawing: str) -> None:
    """ProfileTaken where the input folder holds a folder named `drawing` that write_line did not
    write (no DESCRIPTION_FILE): a profile of the user's, which a drawing's line never replaces."""
    profile = INPUT_DIR / drawing
    if profile.exists() and not (profile / DESCRIPTION_FILE).is_file():
        raise ProfileTaken(
            f"The input folder holds a profile {drawing!r} that no drawing made: a drawing's line "
            "is never written over it. Name the drawing otherwise."
        )


def run_modelling(
    drawing: str,
    workers: int,
    on_progress: ProgressCallback | None = None,
    stop: threading.Event | None = None,
) -> list[WindowError]:
    """The line of drawing `drawing` (its saved description) made, `workers` SPECFEM2D runs at
    once, `on_progress` told the runs done of their total, and written into the input folder as
    the profile `drawing`, in place of the line made there before; no window's error of its own.
    ProfileTaken where the input folder holds a profile of the user's of that name; Stopped once
    `stop` is set, nothing written; model_line's errors (ValueError where the physics refuses the
    line, ProgramsMissing where SPECFEM2D is found nowhere)."""
    check_replaceable(drawing)
    logger.info("Making the line of drawing %s, %d workers", drawing, workers)
    line = model_line(
        read_description(DRAWINGS_DIR / drawing / DESCRIPTION_FILE),
        workers,
        on_progress=None
        if on_progress is None
        else lambda done, total: on_progress(done, total, None),
        stop=stop,
    )
    with tempfile.TemporaryDirectory(dir=INPUT_DIR, prefix=".modelling-") as scratch:
        made, replaced = Path(scratch) / "made", Path(scratch) / "replaced"
        write_line(line, made)
        check_replaceable(drawing)  # a profile of the user's put there meanwhile
        profile = INPUT_DIR / drawing
        if profile.exists():
            profile.rename(replaced)
        made.rename(profile)
    logger.info("Made the line of drawing %s: %d records", drawing, len(line.records))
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
