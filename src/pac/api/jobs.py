"""The jobs PAC runs in the background, one at a time, the others queued behind it: a computing, a
measuring, an inversion, a petrophysical inversion, a profile's modeling or its check, or a shot's
waves, each started, followed and stopped by the pages (JobManager), the ended ones kept a
while."""

import logging
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor

from sigpipe.applications.profile.folder import XMID_MARGIN_M
from sigpipe.applications.profile.manifest import RunManifest
from sigpipe.applications.profile.processing import ProcessingMode
from sigpipe.running.tasks import Stopped

from pac.models.inversion import InversionRunConfig
from pac.models.jobs import CheckPhase, Job, JobKind, JobState, WindowError
from pac.models.petro_inversion import PetroInversionRunConfig
from pac.models.processing import ProcessingRequest
from pac.runners.computing import run_compute
from pac.runners.inversion import run_inversion, run_petro_inversion
from pac.runners.measuring import run_measuring
from pac.runners.modeling import run_check, run_modeling, run_wavefield

logger = logging.getLogger(__name__)

ENDED_STATES = frozenset({JobState.SUCCEEDED, JobState.FAILED, JobState.STOPPED})
# The kinds of job that take no stop: a measuring, being short, ends as it began.
UNSTOPPABLE_KINDS: frozenset[JobKind] = frozenset({"measuring"})
# The ended jobs a process keeps, the latest: the older ones are forgotten.
ENDED_JOB_COUNT = 100
# How long a job posted with none ahead is waited for to start, before it is answered: as it
# stands then (running, not queued behind a job that is not there).
START_WAIT_S = 1.0


class TakesNoStop(ValueError):
    """A stop asked of a job of a kind that takes none (UNSTOPPABLE_KINDS)."""


class JobManager:
    """PAC's jobs, one at a time in a background thread, the others queued behind it: each but a
    measuring can be stopped (see sigpipe.running.stopping), a job not started yet cancelled
    outright; the latest ENDED_JOB_COUNT ended jobs kept. A job is kept as the pages read it, made
    anew at each change (`_changed`): what a page is answered never changes under it."""

    def __init__(self) -> None:
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._lock = threading.Lock()  # a job changed whole, and the oldest ended ones forgotten
        self._jobs: dict[str, Job] = {}
        self._started_s: dict[str, float] = {}
        self._stops: dict[str, threading.Event] = {}
        self._futures: dict[str, Future[list[WindowError]]] = {}

    def submit(self, request: ProcessingRequest) -> Job:
        job = self._new_job("processing", request.profile, request.processing.mode)
        stop = self._stops[job.id]

        def work() -> list[WindowError]:
            try:
                run, errors = run_compute(request, self._progress(job.id), stop)
            except Stopped as stopped:
                # The windows that finished kept, as a run of their own.
                if isinstance(stopped.kept, RunManifest):
                    self._changed(job.id, run=f"{stopped.kept.profile.name}/{stopped.kept.run_id}")
                raise
            self._changed(job.id, run=run)
            return errors

        return self._launch(job, work)

    def submit_inversion(self, config: InversionRunConfig) -> Job:
        job = self._new_job("inversion", config.folder)
        stop = self._stops[job.id]
        return self._launch(job, lambda: run_inversion(config, self._progress(job.id), stop))

    def submit_petro_inversion(self, config: PetroInversionRunConfig) -> Job:
        job = self._new_job("petro_inversion", config.folder)
        stop = self._stops[job.id]
        return self._launch(job, lambda: run_petro_inversion(config, self._progress(job.id), stop))

    def submit_measuring(self, folder: str) -> Job:
        """Run `folder` measured again: not stopped once started, a measuring being short."""
        return self._launch(self._new_job("measuring", folder), lambda: run_measuring(folder))

    def submit_modeling(self, drawing: str, workers: int) -> Job:
        """Model the records of drawing `drawing` into its folder, `workers` SPECFEM2D runs at
        once: its progress the runs done of their total; stopped, nothing kept."""
        job = self._new_job("modeling", drawing)
        stop = self._stops[job.id]
        return self._launch(
            job, lambda: run_modeling(drawing, workers, self._progress(job.id), stop)
        )

    def submit_check(
        self, drawing: str, workers: int, saved: tuple[bytes, bytes], timed: bool
    ) -> Job:
        """Check drawing `drawing`'s profile on `workers` cores, as `saved` (its saved_bytes when
        asked: run_check), its modeling timed where `timed`: its progress its runs meshed, then its
        trials, each its phase; its ProfileCheck set on it before it ends; stopped, nothing kept."""
        job = self._new_job("check", drawing)
        stop = self._stops[job.id]

        def work() -> list[WindowError]:
            checked = run_check(
                drawing,
                workers,
                saved,
                timed,
                self._progress(job.id, "meshing"),
                self._progress(job.id, "timing"),
                stop,
            )
            self._changed(job.id, profile_check=checked)
            return []

        return self._launch(job, work)

    def submit_wavefield(self, profile: str, shot: str) -> Job:
        """Model the run of shot `shot` (its record's file name) of the profile modeled in drawing
        `profile` again for its waves (a profile modeled before PAC kept them): one SPECFEM2D run,
        its waves kept with the profile for every shot it models; no progress told (sigpipe tells
        none); stopped, nothing kept."""
        job = self._new_job("wavefield", f"{profile}/{shot}")
        stop = self._stops[job.id]
        return self._launch(job, lambda: run_wavefield(profile, shot, stop))

    def stop(self, job_id: str) -> Job | None:
        """Ask job `job_id` to stop: at once, what had finished kept; one queued never runs. None
        for an unknown job; a job already ended is left as it is; TakesNoStop for a job of a kind
        that takes none."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.kind in UNSTOPPABLE_KINDS:
                raise TakesNoStop(f"A {job.kind} job cannot be stopped. It runs to its end.")
            if job.state in ENDED_STATES:
                return job
            self._jobs[job_id] = job.replace(stopping=True)
        self._stops[job_id].set()
        self._futures[job_id].cancel()  # one still queued never runs: _finalize says it stopped
        return self._jobs[job_id]  # as it is now: stopped, when it was still queued

    def jobs(self) -> list[Job]:
        """Every job this process keeps, in the order they were submitted."""
        with self._lock:
            return list(self._jobs.values())

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def _new_job(self, kind: JobKind, target: str, mode: ProcessingMode | None = None) -> Job:
        job = Job(id=uuid.uuid4().hex, kind=kind, mode=mode, target=target)
        with self._lock:
            self._jobs[job.id] = job
        self._stops[job.id] = threading.Event()
        return job

    def _changed(self, job_id: str, **changes: object) -> None:
        """Job `job_id` made anew with `changes`."""
        with self._lock:
            self._jobs[job_id] = self._jobs[job_id].replace(**changes)

    def _progress(
        self, job_id: str, phase: CheckPhase | None = None
    ) -> Callable[[int, int, WindowError | None], None]:
        def on_progress(completed: int, total: int, error: WindowError | None) -> None:
            with self._lock:
                job = self._jobs[job_id]
                self._jobs[job_id] = job.replace(
                    completed=completed,
                    total=total,
                    phase=phase,
                    errors=job.errors if error is None else (*job.errors, error),
                )

        return on_progress

    def _launch(self, job: Job, work: Callable[[], list[WindowError]]) -> Job:
        """Job `job` queued for its `work`, answered as it stands: running once taken, which one
        with none ahead is waited for (START_WAIT_S); queued behind the job running otherwise."""
        taken = threading.Event()

        def started() -> list[WindowError]:
            # Taken by the worker: running, and its clock started, from now.
            self._started_s[job.id] = time.monotonic()
            self._changed(job.id, state=JobState.RUNNING)
            taken.set()
            return work()

        with self._lock:
            ahead = any(
                one.id != job.id and one.state not in ENDED_STATES for one in self._jobs.values()
            )
        future = self._executor.submit(started)
        self._futures[job.id] = future
        future.add_done_callback(lambda done: self._finalize(job.id, done))
        logger.info("Submitted %s job %s", job.kind, job.id)
        if not ahead:
            taken.wait(START_WAIT_S)
        with self._lock:
            return self._jobs[job.id]

    def _finalize(self, job_id: str, future: Future[list[WindowError]]) -> None:
        if future.cancelled():
            self._ended(job_id, state=JobState.STOPPED, elapsed_s=0.0)
            logger.info("Job %s stopped before it started", job_id)
            return
        elapsed_s = time.monotonic() - self._started_s.pop(job_id)
        error = future.exception()
        if isinstance(error, Stopped):
            self._ended(job_id, state=JobState.STOPPED, elapsed_s=elapsed_s)
            logger.info("Job %s stopped after %.2f s", job_id, elapsed_s)
        elif error is None:
            # A processing job knows its failed windows once its run has ended; the other jobs
            # report theirs as they go (each once).
            reported = self._jobs[job_id].errors
            errors = (*reported, *(one for one in future.result() if not _among(one, reported)))
            self._ended(job_id, state=JobState.SUCCEEDED, elapsed_s=elapsed_s, errors=errors)
            logger.info("Job %s succeeded in %.2f s", job_id, elapsed_s)
        else:
            self._ended(job_id, state=JobState.FAILED, elapsed_s=elapsed_s, error=str(error))
            logger.error("Job %s failed after %.2f s: %s", job_id, elapsed_s, error)

    def _ended(self, job_id: str, **changes: object) -> None:
        """Job `job_id` ended, with `changes`, and the ended jobs beyond the latest
        ENDED_JOB_COUNT forgotten."""
        with self._lock:
            self._jobs[job_id] = self._jobs[job_id].replace(stopping=False, **changes)
            ended = [one for one, job in self._jobs.items() if job.state in ENDED_STATES]
            for one in ended[: max(0, len(ended) - ENDED_JOB_COUNT)]:
                del self._jobs[one], self._stops[one], self._futures[one]


def _among(error: WindowError, errors: tuple[WindowError, ...]) -> bool:
    """Whether `error` is one of `errors` already: of the same type, at the same window (its middle
    within XMID_MARGIN_M)."""
    return any(
        one.error_type == error.error_type and abs(one.xmid_m - error.xmid_m) <= XMID_MARGIN_M
        for one in errors
    )


job_manager = JobManager()
