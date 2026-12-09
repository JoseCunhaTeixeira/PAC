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
from masw.runners.inversion import run_inversion, run_petro_inversion
from masw.runners.measuring import run_measuring
from masw.runners.modeling import run_modeling, run_wavefield
from sigpipe.applications.line.manifest import RunManifest
from sigpipe.running.tasks import Stopped

logger = logging.getLogger(__name__)

type JobKind = Literal[
    "processing", "inversion", "petro_inversion", "measuring", "modeling", "wavefield"
]


class JobState(StrEnum):
    QUEUED = "queued"  # behind the job that runs: PAC runs one at a time
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    STOPPED = "stopped"  # on request: what had finished kept, nothing half-written


ENDED_STATES = frozenset({JobState.SUCCEEDED, JobState.FAILED, JobState.STOPPED})
# The kinds of job that take no stop: a measuring, being short, ends as it began.
UNSTOPPABLE_KINDS: frozenset[JobKind] = frozenset({"measuring"})
# The ended jobs a process keeps, the latest: the older ones are forgotten.
ENDED_JOB_COUNT = 100


class TakesNoStop(ValueError):
    """A stop asked of a job of a kind that takes none (UNSTOPPABLE_KINDS)."""


class Job(BaseModel):
    id: str
    kind: JobKind
    mode: str | None = None  # a processing job's mode
    # What it runs on: a processing job's profile, an inversion's or a measuring's run folder,
    # a modeling's drawing, a wavefield's line and shot (<line>/<shot>).
    target: str
    state: JobState = JobState.QUEUED
    stopping: bool = False  # a stop was asked, and the job has not ended yet
    completed: int = 0
    total: int = 0
    elapsed_s: float | None = None  # set when ended: from its start (0 when it never started)
    error: str | None = None
    errors: list[WindowError] = []  # per-window failures
    run: str | None = None  # a processing job's run, <profile>/<run_id>, once it has ended


class JobManager:
    """PAC's jobs, one at a time in a background thread, the others queued behind it: each but a
    measuring can be stopped (see sigpipe.running.stopping), a job not started yet cancelled
    outright; the latest ENDED_JOB_COUNT ended jobs kept."""

    def __init__(self) -> None:
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._lock = threading.Lock()  # the jobs listed while one ends and the oldest go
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
        """Ask job `job_id` to stop: at once, what had finished kept; one queued never runs. None
        for an unknown job; a job already ended is left as it is; TakesNoStop for a job of a kind
        that takes none."""
        job = self._jobs.get(job_id)
        if job is None:
            return None
        if job.kind in UNSTOPPABLE_KINDS:
            raise TakesNoStop(f"A {job.kind} job takes no stop: it ends as it began.")
        if job.state in ENDED_STATES:
            return job
        job.stopping = True
        self._stops[job_id].set()
        self._futures[job_id].cancel()  # one still queued never runs: _finalize says it stopped
        return job

    def jobs(self) -> list[Job]:
        """Every job this process keeps, in the order they were submitted."""
        with self._lock:
            return list(self._jobs.values())

    def _new_job(self, kind: JobKind, target: str, mode: str | None = None) -> Job:
        job = Job(id=uuid.uuid4().hex, kind=kind, mode=mode, target=target)
        with self._lock:
            self._jobs[job.id] = job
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
        def started() -> list[WindowError]:
            # Taken by the worker: running, and its clock started, from now.
            self._started_s[job.id] = time.monotonic()
            job.state = JobState.RUNNING
            return work()

        future = self._executor.submit(started)
        self._futures[job.id] = future
        future.add_done_callback(lambda done: self._finalize(job.id, done))
        logger.info("Submitted %s job %s", job.kind, job.id)
        return job

    def _finalize(self, job_id: str, future: Future[list[WindowError]]) -> None:
        job = self._jobs[job_id]
        job.stopping = False
        if future.cancelled():
            job.state = JobState.STOPPED
            job.elapsed_s = 0.0
            logger.info("Job %s stopped before it started", job_id)
            self._forget_ended()
            return
        job.elapsed_s = time.monotonic() - self._started_s.pop(job_id)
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
        self._forget_ended()

    def _forget_ended(self) -> None:
        """The ended jobs beyond the latest ENDED_JOB_COUNT forgotten."""
        with self._lock:
            ended = [job_id for job_id, job in self._jobs.items() if job.state in ENDED_STATES]
            for job_id in ended[: max(0, len(ended) - ENDED_JOB_COUNT)]:
                del self._jobs[job_id], self._stops[job_id], self._futures[job_id]

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)


job_manager = JobManager()
