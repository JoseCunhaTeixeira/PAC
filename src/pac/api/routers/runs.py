"""The runs every processing page picks from: each profile with its runs, newest first, what
holds a run while it changes it, a run's card (its settings and where each comes from, how far
each stage went, its profile), and a run erased."""

from fastapi import APIRouter
from sigpipe.applications.profile.folder import being_computed

from pac.api.answers import RunPath, answered
from pac.api.checks import check_no_job, live_job, works_on_run
from pac.bookkeeping.locks import RunBeingComputed, pacos_inversion
from pac.io.erasing import erase_run
from pac.io.paths import run_path
from pac.io.quality import runs
from pac.models.jobs import RunHold
from pac.models.visualization import ProfileRuns, RunCard

router = APIRouter(tags=["runs"])


@router.get("/runs")
def list_runs() -> tuple[ProfileRuns, ...]:
    """Every profile, with its runs, newest first (a folder of an earlier PAC's layout listed to
    be converted)."""
    return runs.list_runs()


# Before the run's card: its path ends as a run's might.
@router.get("/runs/{run:path}/hold")
def get_hold(run: RunPath) -> RunHold:
    """What holds the run while it changes it, nothing else changing it until it ends: PACo's job
    inverting it, sigpipe's profile runner computing it (as it starts too), else PAC's job queued or
    running on it (an inversion, its measuring); none while it is free. 404 where it is none."""
    return answered(lambda: _hold(run))


def _hold(run: RunPath) -> RunHold:
    """What holds run `run` (get_hold); run_path's errors where it is none."""
    try:
        run_folder = run_path(run)
    except RunBeingComputed:  # starting: its run.json not yet written
        return RunHold(holder="computing")
    if (inverting := pacos_inversion(run_folder)) is not None:
        return RunHold(holder=inverting)
    if being_computed(run_folder):
        return RunHold(holder="computing")
    job = live_job(lambda one: works_on_run(one, run))
    # A job working on a run is of a kind that works on one (works_on_run: RUN_JOBS).
    return RunHold(holder=None if job is None else job.kind)  # pyright: ignore[reportArgumentType]


@router.get("/runs/{run:path}")
def get_run(run: RunPath) -> RunCard:
    """What the run's windows and stages ran with and where each comes from, how far each stage
    went, and its profile."""
    return answered(lambda: runs.run_card(run))


@router.delete("/runs/{run:path}", status_code=204)
def delete_run(run: RunPath) -> None:
    """The run erased with its windows and all they hold (pac.io.erasing): 404 where it is none,
    409 while a job queued or running inverts or measures it, while it is computed, or while
    another program writes it (naming it)."""
    check_no_job(f"Run {run}", lambda job: works_on_run(job, run))
    answered(lambda: erase_run(run))
