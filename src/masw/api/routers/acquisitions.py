import logging

from fastapi import APIRouter, HTTPException

from masw.io.profiles import Acquisition, ListedProfile, listed_profiles, load_acquisition

logger = logging.getLogger(__name__)

router = APIRouter(tags=["acquisitions"])


@router.get("/profiles")
def list_profiles() -> list[ListedProfile]:
    """The profiles, each with its records: the field profiles, then the synthetic ones, each by
    name."""
    return listed_profiles()


@router.get("/acquisitions/{folder}")
def get_acquisition(folder: str) -> Acquisition:
    try:
        return load_acquisition(folder)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
