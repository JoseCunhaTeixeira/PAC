import logging

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from masw.io.paths import INPUT_DIR
from sigpipe.algorithms.acquisition.windowing import build_windows
from sigpipe.io.profile_folder import ProfileError, profile_folder, read_profile
from sigpipe.objects.acquisition.window import Windowing

logger = logging.getLogger(__name__)

router = APIRouter(tags=["windows"])


class WindowRequest(BaseModel):
    profile: str
    windowing: Windowing


class WindowSummary(BaseModel):
    xmid: float
    start_index: int
    end_index: int
    n_shots: int
    sources: list[
        float
    ]  # x of each shot the window stacks, m (a passive window's: its first receiver)


@router.post("/windows")
def preview_windows(request: WindowRequest) -> list[WindowSummary]:
    try:
        profile = read_profile(profile_folder(INPUT_DIR, request.profile))
        windows = build_windows(profile, request.windowing)
    except (ProfileError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return [
        WindowSummary(
            xmid=w.xmid,
            start_index=w.receiver_indices[0],
            end_index=w.receiver_indices[-1],
            n_shots=len(w.records),
            sources=[acquisition.source.x for acquisition in w.acquisitions],
        )
        for w in windows
    ]
