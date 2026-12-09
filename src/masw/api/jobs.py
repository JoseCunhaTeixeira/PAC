import logging
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel

from masw.models.inversion import InversionRunConfig
from masw.models.petro_inversion import PetroInversionRunConfig
from masw.models.processing import ProcessingRequest
from masw.runners.computing import WindowError, run_compute
from masw.runners.inversion import run_inversion
from masw.runners.measuring import run_measuring
from masw.runners.modeling import run_modeling, run_wavefield
from masw.runners.petro_inversion import run_petro_inversion
from sigpipe.applications.line.manifest import RunManifest
from sigpipe.running.tasks import Stopped

logger = logging.getLogger(__name__)

type JobKind = Literal[
    "processing", "inversion", "petro_inversion", "measuring", "modeling", "wavefield"
]


class JobState(StrEnum):
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    STOPPED = "stopped"  # on request: what had finished kept, nothing half-written


class Job(BaseModel):
    id: str
    kind: JobKind
    mode: str | None = None  # a processing job's mode
    # What it runs on: a processing job's profile, an inversion's or a measuring's run folder,
    # a modeling's drawing, a wavefield's line and shot (<line>/<shot>).
    target: str
    state: JobState = JobState.RUNNING
    stopping: bool = False  # a stop was asked, and the job has not ended yet
    completed: int = 0
    total: int = 0
    elapsed_s: float | None = None  # set when finished
    error: str | None = None
    errors: list[WindowError] = []  # per-window failures
    run: str | None = None  # a processing job's run, <profile>/<run_id>, once it has ended


class JobManager:
    """PAC's jobs, one at a time in a background thread: each can be stopped (see
    sigpipe.running.stopping), a job not started yet cancelled outright."""

    def __init__(self) -> None:
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._jobs: dict[str, Job] = {}
        self._started_s: dict[str, float] = {}
        self._stops: dict[str, threading.Event] = {}
        self._futures: dict[str, Future[list[WindowError]]] = {}

    def submit(self, request: ProcessingRequest) -> Job:
        job = self._new_job("processing", request.profile, request.processing.mode.value)
        stop = self._stops[job.id]

        def work() -> list[WindowError]:
            try:
                job.run, errors = run_compute(request, self._progress(job), stop)
            except Stopped as stopped:
                # The windows that finished kept, as a run of their own.
                if isinstance(stopped.kept, RunManifest):
                    job.run = f"{stopped.kept.profile.name}/{stopped.kept.run_id}"
                raise
            return errors

        return self._launch(job, work)

    def submit_inversion(self, config: InversionRunConfig) -> Job:
        job = self._new_job("inversion", config.folder)
        stop = self._stops[job.id]
        return self._launch(job, lambda: run_inversion(config, self._progress(job), stop))

    def submit_petro_inversion(self, config: PetroInversionRunConfig) -> Job:
        job = self._new_job("petro_inversion", config.folder)
        stop = self._stops[job.id]
        return self._launch(job, lambda: run_petro_inversion(config, self._progress(job), stop))

    def submit_measuring(self, folder: str) -> Job:
        """Run `folder` measured again: not stopped once started, a measuring being short."""
        return self._launch(self._new_job("measuring", folder), lambda: run_measuring(folder))

    def submit_modeling(self, drawing: str, workers: int) -> Job:
        """Make the records of drawing `drawing` into its folder, `workers` SPECFEM2D runs at
        once: its progress the runs done of their total; stopped, nothing kept."""
        job = self._new_job("modeling", drawing)
        stop = self._stops[job.id]
        return self._launch(job, lambda: run_modeling(drawing, workers, self._progress(job), stop))

    def submit_wavefield(self, line: str, shot: str) -> Job:
        """Watch shot `shot` (its record's file name) of the line made in drawing `line`: one
        SPECFEM2D run, its waves kept with the line; no progress told (sigpipe tells none);
        stopped, nothing kept."""
        job = self._new_job("wavefield", f"{line}/{shot}")
        stop = self._stops[job.id]
        return self._launch(job, lambda: run_wavefield(line, shot, stop))

    def stop(self, job_id: str) -> Job | None:
        """Ask job `job_id` to stop: at once, what had finished kept; one not started yet never
        runs. None for an unknown job; a job already ended is left as it is."""
        job = self._jobs.get(job_id)
        if job is None or job.state != JobState.RUNNING:
            return job
        job.stopping = True
        self._stops[job_id].set()
        if self._futures[job_id].cancel():  # still queued behind another job
            job.state = JobState.STOPPED
            job.stopping = False
            job.elapsed_s = 0.0
            logger.info("Job %s stopped before it started", job_id)
        return job

    def jobs(self) -> list[Job]:
        """Every job of this process, in the order they were submitted."""
        return list(self._jobs.values())

    def _new_job(self, kind: JobKind, target: str, mode: str | None = None) -> Job:
        job = Job(id=uuid.uuid4().hex, kind=kind, mode=mode, target=target)
        self._jobs[job.id] = job
        self._started_s[job.id] = time.monotonic()
        self._stops[job.id] = threading.Event()
        return job

    def _progress(self, job: Job) -> Callable[[int, int, WindowError | None], None]:
        def on_progress(completed: int, total: int, err: WindowError | None) -> None:
            job.completed = completed
            job.total = total
            if err is not None:
                job.errors.append(err)

        return on_progress

    def _launch(self, job: Job, work: Callable[[], list[WindowError]]) -> Job:
        future = self._executor.submit(work)
        self._futures[job.id] = future
        future.add_done_callback(lambda f: self._finalize(job.id, f))
        logger.info("Submitted %s job %s", job.kind, job.id)
        return job

    def _finalize(self, job_id: str, future: Future[list[WindowError]]) -> None:
        job = self._jobs[job_id]
        if future.cancelled():
            return  # stopped before it started: stop() said so
        job.elapsed_s = time.monotonic() - self._started_s[job_id]
        job.stopping = False
        error = future.exception()
        if isinstance(error, Stopped):
            job.state = JobState.STOPPED
            logger.info("Job %s stopped after %.2f s", job_id, job.elapsed_s)
        elif error is None:
            # A processing job knows its failed windows once its run has ended; the other jobs
            # report theirs as they go.
            reported = {(one.xmid_m, one.error_type) for one in job.errors}
            job.errors.extend(
                one for one in future.result() if (one.xmid_m, one.error_type) not in reported
            )
            job.state = JobState.SUCCEEDED
            logger.info("Job %s succeeded in %.2f s", job_id, job.elapsed_s)
        else:
            job.state = JobState.FAILED
            job.error = str(error)
            logger.error("Job %s failed after %.2f s: %s", job_id, job.elapsed_s, error)

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)


job_manager = JobManager()
