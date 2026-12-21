"""PAC's jobs, every page's one way: each started by its kind (POST /jobs/<kind>, its body what it
runs on, checked before it is queued: pac.api.checks), queued behind the one running, followed
and stopped by its id. A processing job processes a profile, an inversion or a petrophysical
inversion inverts a run's windows, a measuring measures a run again, a modeling models a drawing's
profile, a check checks it (timed where SPECFEM2D is found) and a wavefield models a modeled
profile's shot's run again for its waves."""

from fastapi import APIRouter, HTTPException

from pac.api.answers import answered
from pac.api.checks import (
    check_no_job,
    check_no_paco_job,
    check_placed,
    check_processing_request,
    check_run,
    edited_folder,
    modeled_profile,
    shot_of,
)
from pac.api.jobs import TakesNoStop, job_manager
from pac.io.drawings import save, saved_bytes
from pac.models.inversion import InversionRunConfig
from pac.models.jobs import Job
from pac.models.modeling import ModelingRequest, WavefieldRequest
from pac.models.petro_inversion import PetroInversionRunConfig
from pac.models.processing import ProcessingRequest
from pac.models.visualization import MeasuringRequest
from pac.runners.modeling import machine

router = APIRouter(tags=["jobs"])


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


@router.post("/jobs/processing", status_code=202)
def start_processing(request: ProcessingRequest) -> Job:
    """The profile processed: its processing checked against it first."""
    check_processing_request(request)
    return job_manager.submit(request)


@router.post("/jobs/inversion", status_code=202)
def start_inversion(config: InversionRunConfig) -> Job:
    """The run's windows at the positions given inverted seismically."""
    check_run(config.folder, config.positions_m)
    return job_manager.submit_inversion(config)


@router.post("/jobs/petro_inversion", status_code=202)
def start_petro_inversion(config: PetroInversionRunConfig) -> Job:
    """The run's windows at the positions given inverted petrophysically, by the Silex model
    named."""
    check_run(config.folder, config.positions_m, config.model_name)
    return job_manager.submit_petro_inversion(config)


@router.post("/jobs/measuring", status_code=202)
def start_measuring(request: MeasuringRequest) -> Job:
    """The run measured again (a run saved before its units' reports), each unit's report saved
    beside it."""
    check_run(request.folder)
    return job_manager.submit_measuring(request.folder)


@router.post("/jobs/modeling", status_code=202)
def start_modeling(request: ModelingRequest) -> Job:
    """The drawing saved as the page holds it, and its profile's records modeled into its folder;
    none while it places no receiver or no shot (check_placed: nothing saved), nor while a job
    queued or running models its profile (what that Model asked is what it models)."""
    folder = edited_folder(request.name, request)
    check_placed(request.profile)
    check_no_job(
        f"Drawing {request.name}",
        lambda job: job.kind == "modeling" and job.target == request.name,
        "model it again",
    )
    check_no_paco_job(f"Profile {request.name}", request.name, then="model it again")
    answered(
        lambda: save(folder, request.drawing, request.profile, request.shot), refused_status=422
    )
    return job_manager.submit_modeling(request.name, request.workers)


@router.post("/jobs/check", status_code=202)
def start_check(request: ModelingRequest) -> Job:
    """The drawing saved as the page holds it, as a modeling saves it, and its profile checked on
    the cores asked (its runs meshed and checked, then, where SPECFEM2D is found as /machine says,
    each round's layout tried, the drawing as it saved it: run_check); none while it places no
    receiver or no shot (check_placed: nothing saved), nor while a job queued or running models or
    checks its profile (the save waits for the modeling as the save route's does)."""
    folder = edited_folder(request.name, request)
    check_placed(request.profile)
    check_no_job(
        f"Drawing {request.name}",
        lambda job: job.kind in ("modeling", "check") and job.target == request.name,
        "check it again",
    )
    answered(
        lambda: save(folder, request.drawing, request.profile, request.shot), refused_status=422
    )
    timed = machine().specfem2d is not None
    return job_manager.submit_check(request.name, request.workers, saved_bytes(folder), timed)


@router.post("/jobs/wavefield", status_code=202)
def start_wavefield(request: WavefieldRequest) -> Job:
    """The run of the modeled profile's shot (one of the shots the profile drew) modeled again for
    its waves."""
    shot_of(modeled_profile(request.drawing)[1], request.record)
    return job_manager.submit_wavefield(request.drawing, request.record)
