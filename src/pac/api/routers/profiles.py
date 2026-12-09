"""The profiles the processing pages list and read: each by its name, with its records (a field
profile's or a synthetic one's), and a profile as sigpipe reads it."""

from fastapi import APIRouter, HTTPException

from pac.io.profiles import listed_profiles, load_profile
from pac.models.processing import ListedProfile
from sigpipe.objects.acquisition.profile import Profile

router = APIRouter(tags=["profiles"])


@router.get("/profiles")
def list_profiles() -> list[ListedProfile]:
    """The profiles, each with its records: the field profiles, then the synthetic ones, each by
    name."""
    return listed_profiles()


@router.get("/profiles/{name}")
def get_profile(name: str) -> Profile:
    """Profile `name` as sigpipe reads it: its records and its receivers; a 404 when no profile
    has the name, or when it does not read."""
    try:
        return load_profile(name)[1]
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
