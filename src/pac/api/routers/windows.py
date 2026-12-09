import logging

from fastapi import APIRouter, HTTPException

from pac.io.profiles import load_profile
from pac.models.processing import WindowRequest, WindowSummary
from sigpipe.algorithms.acquisition.windowing import build_windows
from sigpipe.io.profile_folder import ProfileError

logger = logging.getLogger(__name__)

router = APIRouter(tags=["windows"])


@router.post("/windows")
def preview_windows(request: WindowRequest) -> list[WindowSummary]:
    try:
        profile = load_profile(request.profile)[1]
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
