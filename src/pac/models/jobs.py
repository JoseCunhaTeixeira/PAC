"""The jobs every page that starts one follows (Job), and a window a job failed
(WindowError)."""

from enum import StrEnum
from typing import Literal

from sigpipe.applications.line.processing import ProcessingMode
from sigpipe.objects.model import Model

type JobKind = Literal[
    "processing", "inversion", "petro_inversion", "measuring", "modeling", "wavefield"
]


class JobState(StrEnum):
    QUEUED = "queued"  # behind the job that runs: PAC runs one at a time
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    STOPPED = "stopped"  # on request: what had finished kept, nothing half-written


class WindowError(Model):
    """A window that failed: its middle, the error's type and message, and its traceback."""

    xmid_m: float
    error_type: str
    message: str
    traceback: str


class Job(Model):
    """A job as the pages follow it: what it runs on, its state and progress, and its errors."""

    id: str
    kind: JobKind
    mode: ProcessingMode | None = None  # a processing job's
    # What it runs on: a processing job's profile, an inversion's or a measuring's run folder,
    # a modeling's drawing, a wavefield's line and shot (<line>/<shot>).
    target: str
    state: JobState = JobState.QUEUED
    stopping: bool = False  # a stop was asked, and the job has not ended yet
    completed: int = 0
    total: int = 0
    elapsed_s: float | None = None  # set when ended: from its start (0 when it never started)
    error: str | None = None
    errors: tuple[WindowError, ...] = ()  # per-window failures
    run: str | None = None  # a processing job's run, <profile>/<run_id>, once it has ended
