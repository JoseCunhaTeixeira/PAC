"""The jobs every page that starts one follows (Job), a window a job failed (WindowError), and
what holds a run while it changes it (RunHold)."""

from enum import StrEnum
from typing import Literal

from sigpipe.applications.profile.processing import ProcessingMode
from sigpipe.objects.forward.checks import ProfileCheck
from sigpipe.objects.model import Model

type JobKind = Literal[
    "processing", "inversion", "petro_inversion", "measuring", "modeling", "check", "wavefield"
]
# The jobs that work on a run, named by its folder (Job.target): its inversions and its measuring.
type RunJobKind = Literal["inversion", "petro_inversion", "measuring"]
# What holds a run while it changes it: sigpipe's profile runner computing it (PAC's processing job,
# PACo's), or PAC's job of a kind that works on a run.
type RunHolder = Literal["computing"] | RunJobKind
# What a check job counts while it runs: its shots meshed, then its modeling's trials timed.
type CheckPhase = Literal["meshing", "timing"]


class JobState(StrEnum):
    QUEUED = "queued"  # behind the job that runs: PAC runs one at a time
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    STOPPED = "stopped"  # on request: what had finished kept, nothing half-written


class WindowError(Model):
    """A window that failed: its middle, the error's type and message, and its traceback;
    `refused`, sigpipe's refusal of its data or settings (a ValueError, said so by the code that
    caught it: its words alone say why), not a failure."""

    xmid_m: float
    error_type: str
    message: str
    traceback: str
    refused: bool


class Job(Model):
    """A job as the pages follow it: what it runs on, its state and progress, and its errors."""

    id: str
    kind: JobKind
    mode: ProcessingMode | None = None  # a processing job's
    # What it runs on: a processing job's profile, an inversion's or a measuring's run folder,
    # a modeling's or a check's drawing, a wavefield's profile and shot (<profile>/<shot>).
    target: str
    state: JobState = JobState.QUEUED
    stopping: bool = False  # a stop was asked, and the job has not ended yet
    completed: int = 0
    total: int = 0
    phase: CheckPhase | None = None  # a check job's, once it counts: what completed and total count
    elapsed_s: float | None = None  # set when ended: from its start (0 when it never started)
    error: str | None = None
    errors: tuple[WindowError, ...] = ()  # per-window failures
    run: str | None = None  # a processing job's run, <profile>/<run_id>, once it has ended
    profile_check: ProfileCheck | None = None  # a check job's, once it has checked the profile


class RunHold(Model):
    """What holds a run while it changes it, nothing else changing it until it ends (its pages
    frozen, a change refused); None while none does."""

    holder: RunHolder | None
