import logging

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from masw.io.paths import INPUT_DIR
from masw.models.request import Request
from sigpipe.algorithms.acquisition.windowing import build_windows
from sigpipe.io.profile_folder import ProfileError, profile_folder, read_profile
from sigpipe.objects.acquisition.window import Windowing

logger = logging.getLogger(__name__)

router = APIRouter(tags=["windows"])


class WindowRequest(Request):
    profile: str
    windowing: Windowing


class WindowSummary(BaseModel):
    xmid_m: float
    start_index: int
    end_index: int
    shot_count: int
    # Each shot the window stacks, its x (a passive window's: its first receiver).
    source_positions_m: list[float]


@router.post("/windows")
def preview_windows(request: WindowRequest) -> list[WindowSummary]:
    try:
        profile = read_profile(profile_folder(INPUT_DIR, request.profile))
        windows = build_windows(profile, request.windowing)
    except (ProfileError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return [
        WindowSummary(
            xmid_m=w.xmid_m,
            start_index=w.receiver_indices[0],
            end_index=w.receiver_indices[-1],
            shot_count=len(w.records),
            source_positions_m=[acquisition.source.x_m for acquisition in w.acquisitions],
        )
        for w in windows
    ]
