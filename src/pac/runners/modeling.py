"""A drawing's records made, as PAC's modeling job makes them: sigpipe's read_description of
the drawing's saved line, model_line (each shot SPECFEM2D's, `workers` runs at once, their progress
told, stopped at will) and write_line, into the drawing's folder as its RECORDS_FOLDER, a
synthetic profile that PAC's processing pages list, read and process as any (pac.io.profiles).
The records made before are replaced once the new ones are made, written beside them in a hidden
scratch folder of the drawing's, so that a failed or stopped making leaves them as they were; the
shots' waves watched from them (WAVEFIELDS_FOLDER) go with them. A shot's waves watched, as PAC's
wavefield job runs them (run_wavefield). And what this machine offers the making (machine)."""

import logging
import os
import shutil
import tempfile
import threading
from pathlib import Path

from sigpipe.algorithms.forward.waveform.fullwave.programs import describe, find_programs
from sigpipe.applications.line.modeling import (
    DESCRIPTION_FILE,
    described_ground,
    model_line,
    read_description,
    read_line_files,
    receiver_positions_m,
    shot_wavefield,
    write_line,
)

from pac.io.drawings import RECORDS_FOLDER, WAVEFIELDS_FOLDER, shot_index, view_file
from pac.io.paths import MODELING_DIR
from pac.models.jobs import WindowError
from pac.models.modeling import Machine
from pac.runners.computing import ProgressCallback
from pac.views import VIEW_FRAME_COUNT, ground_frame, wavefield_view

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


def run_wavefield(line: str, shot: str, stop: threading.Event | None = None) -> list[WindowError]:
    """The waves of shot `shot` (its record's file name) of the line made in drawing `line`'s
    folder, from the line's own files (its RECORDS_FOLDER's, sigpipe's read_line_files): the run
    that makes the shot's record, dumping VIEW_FRAME_COUNT frames over the section (sigpipe's
    shot_wavefield; the record it gives again not kept: the line's own is shown), viewed as the
    page plays them in the frame it shows the line's model in (views' ground_frame and
    wavefield_view) and kept as the shot's view (drawings.view_file), written whole or not at all
    (sigpipe's Wavefield.save) in place of the one watched before; no window's error of its own.
    Stopped once `stop` is set, nothing written; a ValueError for a shot the line does not hold or
    a frame refused (ground_frame's, before the run), and shot_wavefield's errors (ValueError where
    the physics refuses the run, ProgramsMissing where SPECFEM2D is found nowhere)."""
    folder = MODELING_DIR / line
    description, drawn = read_line_files(folder / RECORDS_FOLDER)
    index = shot_index(drawn, shot)
    positions_m = receiver_positions_m(description.receivers)
    span_m, depth_m = ground_frame(
        described_ground(description), (*positions_m, *(one.position_m for one in drawn.shots))
    )
    logger.info("Watching shot %s of line %s", shot, line)
    wavefield, _ = shot_wavefield(description, index, VIEW_FRAME_COUNT, stop)
    view = wavefield_view(wavefield, span_m, depth_m)
    path = view_file(folder, shot)
    path.parent.mkdir(parents=True, exist_ok=True)
    view.save(path)
    logger.info(
        "Watched shot %s of line %s: %d frames of %d points",
        shot,
        line,
        view.times_s.size,
        view.positions_m.size * view.elevations_m.size,
    )
    return []


def machine() -> Machine:
    """This machine's Machine: SPECFEM2D's programs where sigpipe's find_programs finds them, told
    by its describe; none, and the reason it says (how to install them), where it raises
    ProgramsMissing or, a RuntimeError too, where Docker is installed but does not answer."""
    core_count = os.cpu_count() or 1
    try:
        programs = find_programs()
    except RuntimeError as missing:  # ProgramsMissing, or Docker that does not answer
        return Machine(core_count=core_count, specfem2d=None, specfem2d_check=str(missing))
    return Machine(core_count=core_count, specfem2d=programs, specfem2d_check=describe(programs))
