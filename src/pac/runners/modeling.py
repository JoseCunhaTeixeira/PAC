"""A drawing's records modeled, as PAC's modeling job models them: sigpipe's read_description of the
drawing's saved profile, model_profile (each shot SPECFEM2D's, `workers` runs at once, their
progress told, stopped at will; each run's waves handed over once the runs are modeled) and
write_modeled_profile, into the drawing's folder as its RECORDS_FOLDER, a synthetic profile that
PAC's processing pages list, read and process as any (pac.io.profiles), each run's waves kept with
them (WAVEFIELDS_FOLDER), viewed as the page plays its shots' (views' run_waves_view). The records
and waves modeled before are replaced once the new ones are modeled, written beside them in a hidden
scratch folder of the drawing's, so that a failed or stopped modeling leaves them as they were. A
shot's run modeled again alone for its waves, for a profile modeled before PAC kept them, as PAC's
wavefield job runs it (run_wavefield). A drawing's Check, as PAC's check job runs it: its profile
checked, and timed on the cores asked where SPECFEM2D is found (run_check). And what this machine
offers the modeling (machine)."""

import logging
import tempfile
import threading
from pathlib import Path

from paco.settings import default_workers
from sigpipe.algorithms.forward.waveform.fullwave.programs import describe, find_programs
from sigpipe.applications.profile.modeling import (
    DESCRIPTION_FILE,
    ProfileDescription,
    check_profile,
    described_ground,
    model_profile,
    read_description,
    read_profile_files,
    receiver_positions_m,
    run_name,
    shot_positions_m,
    shot_run_waves,
    write_modeled_profile,
)
from sigpipe.objects.forward.checks import ProfileCheck
from sigpipe.objects.forward.mesh import MeshedRun
from sigpipe.objects.forward.wavefield import Wavefield

from pac.io.drawings import (
    RECORDS_FOLDER,
    WAVEFIELDS_FOLDER,
    keep_shot_runs,
    run_waves_file,
    saved_bytes,
    shot_index,
)
from pac.io.paths import MODELING_DIR
from pac.models.jobs import WindowError
from pac.models.modeling import Machine
from pac.models.request import server_cores
from pac.runners.computing import ProgressCallback, sigpipe_progress
from pac.views import VIEW_FRAME_COUNT, ground_frame, run_waves_view

logger = logging.getLogger(__name__)

# The frame a profile's model is shown in: its span along the profile and its depth (m).
type Frame = tuple[tuple[float, float], float]


def run_modeling(
    drawing: str,
    workers: int,
    on_progress: ProgressCallback | None = None,
    stop: threading.Event | None = None,
) -> list[WindowError]:
    """The records of drawing `drawing` (its saved profile) modeled, `workers` SPECFEM2D runs at
    once, `on_progress` told the runs done of their total, and written into the drawing's folder as
    its RECORDS_FOLDER, each run's waves (VIEW_FRAME_COUNT frames) kept with them
    (WAVEFIELDS_FOLDER: _keep_run_waves, keep_shot_runs), in place of the records and waves modeled
    there before; no window's error of its own. Stopped once `stop` is set, nothing written;
    ground_frame's errors (before any run) and model_profile's (ValueError where the physics refuses
    the profile, ProgramsMissing where SPECFEM2D is found nowhere)."""
    folder = MODELING_DIR / drawing
    description = read_description(folder / DESCRIPTION_FILE)
    frame = _frame(description)
    logger.info("Modeling the records of drawing %s, %d workers", drawing, workers)
    with tempfile.TemporaryDirectory(dir=folder, prefix=".modeling-") as scratch:
        modeled, replaced = Path(scratch) / "modeled", Path(scratch) / "replaced"
        profile = model_profile(
            description,
            workers,
            on_progress=sigpipe_progress(on_progress),
            stop=stop,
            frame_count=VIEW_FRAME_COUNT,
            on_waves=lambda run, waves: _keep_run_waves(modeled, description, frame, run, waves),
        )
        records = [one.record for one in profile.drew.shots]
        keep_shot_runs(
            modeled,
            {
                records[index]: run_name(run, description)
                for run in profile.meshes
                for index in run.shot_indices
            },
        )
        write_modeled_profile(profile, modeled / RECORDS_FOLDER)
        replaced.mkdir()
        # The waves out first and in last: records never beside waves not theirs.
        for name in (WAVEFIELDS_FOLDER, RECORDS_FOLDER):
            if (folder / name).exists():
                (folder / name).rename(replaced / name)
        for name in (RECORDS_FOLDER, WAVEFIELDS_FOLDER):
            (modeled / name).rename(folder / name)
    logger.info("Modeled the records of drawing %s: %d records", drawing, len(profile.records))
    return []


def run_check(
    drawing: str,
    workers: int,
    saved: tuple[bytes, bytes],
    timed: bool,
    on_progress: ProgressCallback | None = None,
    on_timing: ProgressCallback | None = None,
    stop: threading.Event | None = None,
) -> ProfileCheck:
    """The Check of drawing `drawing` (its saved profile) on `workers` cores (sigpipe's
    check_profile): its runs meshed as run_modeling's modeling meshes them and checked, then, where
    `timed`, their modeling tried, each run's waves with them as run_modeling keeps them
    (VIEW_FRAME_COUNT frames), `on_progress` told over its runs meshed, `on_timing` over its
    modeling's trials. A ValueError where the drawing is no longer as
    `saved` (its saved_bytes when the Check was asked: saved since, while it was queued). Stopped
    once `stop` is set; check_profile's errors (ValueError where the physics refuses the
    profile)."""
    folder = MODELING_DIR / drawing
    if saved_bytes(folder) != saved:
        raise ValueError(f"Drawing {drawing} was saved since this check was asked: check it again.")
    description = read_description(folder / DESCRIPTION_FILE)
    logger.info("Checking drawing %s on %d cores (timed: %s)", drawing, workers, timed)
    checked = check_profile(
        description,
        workers,
        on_progress=sigpipe_progress(on_progress),
        stop=stop,
        timed=timed,
        frame_count=VIEW_FRAME_COUNT,
        on_timing=sigpipe_progress(on_timing),
    )
    if checked.modeling_time is not None:
        logger.info(
            "Drawing %s takes about %.0f s to model on %d cores",
            drawing,
            checked.modeling_time.duration_s,
            workers,
        )
    return checked


def run_wavefield(
    profile: str, shot: str, stop: threading.Event | None = None
) -> list[WindowError]:
    """The run that models shot `shot` (its record's file name) of the profile modeled in drawing
    `profile`'s folder modeled again alone for its waves on the machine's default cores
    (default_workers), from the profile's own files (its RECORDS_FOLDER's, sigpipe's
    read_profile_files; shot_run_waves, VIEW_FRAME_COUNT frames), kept for every shot it models
    (_keep_run_waves, keep_shot_runs) in place of its waves kept before: for a profile modeled
    before PAC kept them; no window's error of its own. Stopped once `stop` is set, nothing written;
    a ValueError for a shot the profile does not hold or a frame refused (ground_frame's, before the
    run), and shot_run_waves' errors (ValueError where the physics refuses the run, ProgramsMissing
    where SPECFEM2D is found nowhere)."""
    folder = MODELING_DIR / profile
    description, drawn = read_profile_files(folder / RECORDS_FOLDER)
    index = shot_index(drawn, shot)
    frame = _frame(description)
    logger.info("Modeling the run of shot %s of profile %s again for its waves", shot, profile)
    run, waves = shot_run_waves(
        description, index, VIEW_FRAME_COUNT, stop, workers=default_workers()
    )
    _keep_run_waves(folder, description, frame, run, waves)
    name = run_name(run, description)
    records = [drawn.shots[one].record for one in run.shot_indices]
    keep_shot_runs(folder, dict.fromkeys(records, name))
    logger.info(
        "Modeled run %s of profile %s again, its waves kept for %s",
        name,
        profile,
        ", ".join(records),
    )
    return []


def _frame(description: ProfileDescription) -> Frame:
    """The frame the profile `description` describes is shown in: views' ground_frame of its ground,
    its receivers and its shots."""
    return ground_frame(
        described_ground(description),
        (*receiver_positions_m(description.receivers), *shot_positions_m(description)),
    )


def _keep_run_waves(
    folder: Path, description: ProfileDescription, frame: Frame, run: MeshedRun, waves: Wavefield
) -> None:
    """`run`'s `waves` (sigpipe's, from its shot), a run of the profile `description` describes,
    kept in drawing folder `folder` as its view (run_waves_file, by sigpipe's run_name), the page
    playing its shots' in the profile's `frame` (views' run_waves_view), written whole or not at
    all."""
    path = run_waves_file(folder, run_name(run, description))
    path.parent.mkdir(parents=True, exist_ok=True)
    positions_m = shot_positions_m(description)
    shots_m = [positions_m[index] for index in run.shot_indices]
    run_waves_view(waves, shots_m, *frame).save(path)


def machine() -> Machine:
    """This machine's Machine: SPECFEM2D's programs where sigpipe's find_programs finds them, told
    by its describe; none, and the reason it says (how to install them), where it raises
    ProgramsMissing or, a RuntimeError too, where Docker is installed but does not answer."""
    cores = {"core_count": server_cores(), "default_workers": default_workers()}
    try:
        programs = find_programs()
    except RuntimeError as missing:  # ProgramsMissing, or Docker that does not answer
        return Machine(**cores, specfem2d=None, specfem2d_check=str(missing))
    return Machine(**cores, specfem2d=programs, specfem2d_check=describe(programs))
