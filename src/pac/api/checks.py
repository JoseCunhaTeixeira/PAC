"""What PAC's jobs on a run check before they are submitted, every route alike: a mistake said at
once (404, 409 or 422), not by a job that fails, nor by files written where there is no run."""

from collections.abc import Sequence

from fastapi import HTTPException

from pac.io.paths import XMID_MARGIN_M
from pac.io.quality.files import run_manifest
from pac.io.silex_models import model_folder


def check_run(
    folder: str, positions_m: Sequence[float] = (), model_name: str | None = None
) -> None:
    """Run `folder` (a 404 when it is none, a 409 when it is an earlier PAC's: FileUnreadable,
    pac.api.main), with a window at each of `positions_m` (a 422 naming those it has not) and,
    where one is named, the Silex model `model_name` among PAC's (a 422 naming those there
    are)."""
    try:
        manifest = run_manifest(folder)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if missing := [
        xmid_m
        for xmid_m in positions_m
        if not any(abs(window.xmid_m - xmid_m) <= XMID_MARGIN_M for window in manifest.windows)
    ]:
        raise HTTPException(
            status_code=422,
            detail=f"Run {folder} has no window at {', '.join(f'{x:g}' for x in missing)} m.",
        )
    if model_name is not None:
        try:
            model_folder(model_name)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
