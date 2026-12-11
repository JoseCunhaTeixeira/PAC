"""The runs every processing page picks from: each profile with its runs, newest first, a run's
card (its settings and where each comes from, how far each stage went, its line), and a run
erased."""

from fastapi import APIRouter

from pac.api.answers import answered
from pac.api.checks import check_no_job
from pac.io.erasing import erase_run
from pac.io.quality import runs
from pac.models.jobs import JobKind
from pac.models.visualization import ProfileRuns, RunCard

# The jobs that work on a run, named by its folder: its inversions and its measuring. A processing
# job computes its run under the run's lock: the erase is refused while sigpipe's line runner holds
# it.
RUN_JOBS: tuple[JobKind, ...] = ("inversion", "petro_inversion", "measuring")

router = APIRouter(tags=["runs"])


@router.get("/runs")
def list_runs() -> tuple[ProfileRuns, ...]:
    """Every profile, with its runs, newest first (a folder of an earlier PAC's layout listed to
    be converted)."""
    return runs.list_runs()


@router.get("/runs/{run:path}")
def get_run(run: str) -> RunCard:
    """What the run's windows and stages ran with and where each comes from, how far each stage
    went, and its line."""
    return answered(lambda: runs.run_card(run))


@router.delete("/runs/{run:path}", status_code=204)
def delete_run(run: str) -> None:
    """The run erased with its windows and all they hold (pac.io.erasing): 404 where it is none,
    409 while a job queued or running inverts or measures it, while it is computed, or while
    another program writes it (naming it)."""
    check_no_job(f"Run {run}", lambda job: job.kind in RUN_JOBS and job.target == run)
    answered(lambda: erase_run(run))
