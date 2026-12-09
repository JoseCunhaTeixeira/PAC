import logging

from fastapi import APIRouter, HTTPException

from pac.api.jobs import TakesNoStop, job_manager
from pac.api.routers.config import check_request
from pac.models.jobs import Job
from pac.models.processing import ProcessingRequest

logger = logging.getLogger(__name__)

router = APIRouter(tags=["run"])


@router.post("/run", status_code=202)
def start_run(request: ProcessingRequest) -> Job:
    check_request(request)
    return job_manager.submit(request)


@router.get("/jobs")
def list_jobs() -> list[Job]:
    """The jobs queued or running and the latest ended ones: a page finds the one it left."""
    return job_manager.jobs()


@router.get("/jobs/{job_id}")
def get_job(job_id: str) -> Job:
    job = job_manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Unknown job: {job_id}")
    return job


@router.post("/jobs/{job_id}/stop")
def stop_job(job_id: str) -> Job:
    """Stop the job at once: what had finished kept, nothing half-written left; a job already
    ended is returned as it is; 409 for a job of a kind that takes no stop (a measuring)."""
    try:
        job = job_manager.stop(job_id)
    except TakesNoStop as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if job is None:
        raise HTTPException(status_code=404, detail=f"Unknown job: {job_id}")
    return job
