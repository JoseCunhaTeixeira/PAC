"""The runs every processing page picks from: each profile with its runs, newest first, and a
run's card (its settings and where each comes from, how far each stage went, its line)."""

from fastapi import APIRouter

from pac.api.answers import answered
from pac.io.quality import runs
from pac.models.visualization import ProfileRuns, RunCard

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
