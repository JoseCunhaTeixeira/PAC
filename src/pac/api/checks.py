"""What PAC's jobs check before they are submitted, every route alike: a mistake said at once (404,
409 or 422), not by a job that fails, nor by files written where there is none: a profile's
processing (check_processing), a run and its windows (check_run), a drawing and the files it
names (drawing_folder, edited_folder), a drawing's line placed before its shots are meshed or made
(check_placed), a made line and its shot (made_line, shot_of); and, before a page changes or erases
a run, or erases a drawing, that no job works on it (check_no_job), and before a drawing's line is
erased or made again, that PACo's job does not read it (check_no_paco_job)."""

from collections.abc import Callable, Sequence
from pathlib import Path

from fastapi import HTTPException
from paco.jobs import JOBS
from sigpipe.applications.line.folder import XMID_MARGIN_M
from sigpipe.applications.line.modeling import (
    DrawnLine,
    LineDescription,
    read_line_files,
    unplaced,
)
from sigpipe.applications.line.processing import check_line
from sigpipe.objects.forward.wavelet import FileWavelet
from sigpipe.objects.grounds.drawing import DrawingFile
from sigpipe.objects.grounds.ground import GridFile, SectionFile
from sigpipe.objects.model import Model

from pac.api.answers import answered
from pac.api.jobs import job_manager
from pac.bookkeeping.locks import check_not_computed
from pac.io.drawings import DRAWING_FILE, RECORDS_FOLDER, line_made, shot_index
from pac.io.paths import MODELING_DIR, PROCESSING_DIR
from pac.io.profiles import load_profile
from pac.io.quality.files import run_manifest
from pac.io.silex_models import model_folder
from pac.models.jobs import Job, JobState, RunJobKind
from pac.models.modeling import EditedDrawing
from pac.models.processing import ProcessingRequest

# The jobs that work on a run, named by its folder: its inversions and its measuring. A processing
# job computes its run under the run's lock (sigpipe's computing: check_not_computed).
RUN_JOBS: tuple[RunJobKind, ...] = ("inversion", "petro_inversion", "measuring")


def check_processing(request: ProcessingRequest) -> None:
    """The request's processing checked against its profile: a 422 with every problem, one per
    line, before any work."""
    try:
        check_line(request.processing, load_profile(request.profile)[1])
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def check_run(
    folder: str, positions_m: Sequence[float] = (), model_name: str | None = None
) -> None:
    """Run `folder` (a 404 when it is none, a 409 when it is an earlier PAC's: FileUnreadable,
    pac.api.main, or while it is computed: check_not_computed), with a window at each of
    `positions_m` (a 422 naming those it has not) and, where one is named, the Silex model
    `model_name` among PAC's (a 422 naming those there are); then no other job working on it (a
    409 naming it: check_no_job)."""
    manifest = answered(lambda: run_manifest(folder))
    answered(lambda: check_not_computed(PROCESSING_DIR / folder))
    if missing := [
        xmid_m
        for xmid_m in positions_m
        if not any(abs(window.xmid_m - xmid_m) <= XMID_MARGIN_M for window in manifest.windows)
    ]:
        raise HTTPException(
            status_code=422,
            detail=f"Run {folder} has no window at {', '.join(f'{x:g}' for x in missing)} m.",
        )
    if model_name is not None:
        answered(lambda: model_folder(model_name), refused_status=422)
    # The request's own mistakes first, then the run's state.
    check_no_job(f"Run {folder}", lambda job: works_on_run(job, folder), "try again")


def live_job(works_on: Callable[[Job], bool]) -> Job | None:
    """The job queued or running that `works_on` holds of; None while none is."""
    return next(
        (
            job
            for job in job_manager.jobs()
            if job.state in (JobState.QUEUED, JobState.RUNNING) and works_on(job)
        ),
        None,
    )


def works_on_run(job: Job, folder: str) -> bool:
    """Whether `job` inverts or measures run `folder` (RUN_JOBS)."""
    return job.kind in RUN_JOBS and job.target == folder


def check_no_job(
    what: str, works_on: Callable[[Job], bool], then: str = "erase", uses: str = "is in use by"
) -> None:
    """409 while a job queued or running works on `what` (live_job: a job `works_on` holds of;
    `uses` how: is in use by, or may be where it is not known): `then` (what was asked: erase, by
    default) once the job is stopped or ended."""
    if (job := live_job(works_on)) is not None:
        kind = job.kind.replace("_", " ")
        article = "an" if kind[0] in "aeiou" else "a"
        raise HTTPException(
            status_code=409,
            detail=(
                f"{what} {uses} {article} {kind} job that is {job.state}. "
                f"Stop it or let it end, then {then}."
            ),
        )


def check_no_paco_job(what: str, profile: str, then: str = "erase") -> None:
    """409 while PACo's job reads profile `profile` (its records, its runs: paco.jobs): `then`
    (what was asked) once it is stopped or ended."""
    if (job := JOBS.of_profile(profile)) is not None:
        raise HTTPException(
            status_code=409,
            detail=f"{what} is in use by PACo's job, {job.what}. Stop it or let it end, then {then}.",
        )


def check_no_soils_inversion(silex_model: str) -> None:
    """409 while a soils' inversion, PAC's or PACo's, may read Silex model `silex_model` (neither
    job says which model it reads): removed once it is stopped or ended."""
    what = f"Silex model {silex_model}"
    check_no_job(
        what, lambda job: job.kind == "petro_inversion", "remove it", uses="may be in use by"
    )
    paco = JOBS.last
    if paco is not None and paco.kind == "petro_inversion" and not paco.done.is_set():
        raise HTTPException(
            status_code=409,
            detail=(
                f"{what} may be in use by PACo's job, {paco.what}. Stop it or let it end, then "
                "remove it."
            ),
        )


def works_on_drawing(job: Job, drawing: str) -> bool:
    """Whether `job` makes drawing `drawing`'s line or times its making, computes its records (the
    profile named as the drawing) or makes one of its shots' runs again for its waves
    (<drawing>/<shot>)."""
    if job.kind == "wavefield":
        return job.target.partition("/")[0] == drawing
    return job.kind in ("modeling", "timing", "processing") and job.target == drawing


def drawing_folder(drawing: str) -> Path:
    """The folder of drawing `drawing`; 404 where MODELING_DIR holds no such drawing."""
    folder = MODELING_DIR / drawing
    if not (folder / DRAWING_FILE).is_file():
        raise HTTPException(status_code=404, detail=f"No drawing {drawing!r}")
    return folder


def edited_folder(drawing: str, edited: EditedDrawing) -> Path:
    """The folder of drawing `drawing` (drawing_folder), `edited` (the page's drawing and line)
    naming files inside MODELING_DIR alone (inside)."""
    folder = drawing_folder(drawing)
    inside(folder, edited.drawing.background, edited.line.ground, edited.line.source.wavelet)
    return folder


def inside(folder: Path, *named: Model | None) -> None:
    """422 where one of `named` (what a request gives: a drawing's background, a line's ground,
    a wavelet) names a file (a ground's, a drawing's or a wavelet's) whose path, read in `folder`
    where it is relative, lies outside MODELING_DIR: the page reads and writes the modeling
    folder's files alone, as it reaches PAC over the network."""
    for file in named:
        if isinstance(file, GridFile | SectionFile | DrawingFile | FileWavelet) and not (
            within_modeling_folder(folder / file.path)
        ):
            raise HTTPException(
                status_code=422,
                detail=(
                    f"{file.path} is outside the modeling folder. A drawing can only use files "
                    "inside it."
                ),
            )


def check_placed(line: LineDescription) -> None:
    """A 422 while `line` places no receiver or no shot, sigpipe's unplaced saying what to place:
    its shots are neither meshed nor made until then."""
    if (waiting := unplaced(line)) is not None:
        raise HTTPException(status_code=422, detail=waiting)


def within_modeling_folder(path: Path) -> bool:
    """Whether `path` lies inside MODELING_DIR, its links followed."""
    return path.resolve().is_relative_to(MODELING_DIR.resolve())


def made_line_folder(drawing: str) -> Path:
    """The records' folder of the line made in drawing `drawing`'s folder; 404 where the drawing
    made none (line_made)."""
    if not line_made(MODELING_DIR / drawing):
        raise HTTPException(status_code=404, detail=f"No line made of drawing {drawing!r}")
    return MODELING_DIR / drawing / RECORDS_FOLDER


def made_line(drawing: str) -> tuple[LineDescription, DrawnLine]:
    """The description and what the line drew of the line made in drawing `drawing`'s folder
    (made_line_folder; sigpipe's read_line_files, its errors 422)."""
    folder = made_line_folder(drawing)
    return answered(lambda: read_line_files(folder), refused_status=422)


def shot_of(drawn: DrawnLine, record: str) -> int:
    """The index of the shot whose record is `record` (its file's name) among those the line
    drew; 404 where it drew none."""
    return answered(lambda: shot_index(drawn, record))
