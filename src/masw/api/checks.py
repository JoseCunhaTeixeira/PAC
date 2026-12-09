"""What PAC's jobs on a run check before they are submitted, every route alike: a mistake said at
once (404, 409 or 422), not by a job that fails, nor by files written where there is no run."""

from collections.abc import Sequence

from fastapi import HTTPException

from masw.io.paths import FileUnreadable
from masw.io.quality.files import run_manifest
from masw.io.silex_models import model_folder
from sigpipe.applications.line.folder import window_folder


def check_run(
    folder: str, positions_m: Sequence[float] = (), model_name: str | None = None
) -> None:
    """Run `folder` (a 404 when it is none, a 409 when its manifest is an earlier PAC's), with a
    window at each of `positions_m` (a 422 naming those it has not) and, where one is named, the
    Silex model `model_name` among PAC's (a 422 naming those there are)."""
    try:
        manifest = run_manifest(folder)
    except FileUnreadable as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    windows = {window.folder for window in manifest.windows}
    if missing := [xmid_m for xmid_m in positions_m if window_folder(xmid_m) not in windows]:
        raise HTTPException(
            status_code=422,
            detail=f"Run {folder} has no window at {', '.join(f'{x:g}' for x in missing)} m.",
        )
    if model_name is not None:
        try:
            model_folder(model_name)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
