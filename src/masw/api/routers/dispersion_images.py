import logging
from collections.abc import Callable

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, NonNegativeInt

from masw.bookkeeping.locks import RunBusy
from masw.bookkeeping.origin import Origin
from masw.io import dispersion_images as io
from masw.io.folders import get_run_folders, get_xmid_folders
from masw.io.paths import FileUnreadable
from masw.models.request import Request
from sigpipe.algorithms.dispersion.resolution import (
    longest_reached_wavelength,
    min_resolvable_wavelength,
)
from sigpipe.objects.dispersion.dispersion import DispersionCurve, DispersionImage
from sigpipe.objects.dispersion.sections import PseudoSection

logger = logging.getLogger(__name__)

router = APIRouter(tags=["dispersion_images"])


class WindowPicksOut(BaseModel):
    """A window's picks, beside its image: sigpipe's curves as saved, who picked each (by its
    mode: automatically, "auto", or by hand, "hand"), and where the checks' flags start: under
    min_wavelength_m (twice the smallest spacing) the aliasing zone, over max_wavelength_m (three
    window lengths) beyond the window's reach. Both along the ground, and undefined for an unknown
    geometry."""

    curves: list[DispersionCurve]
    picked_by: dict[int, Origin]
    min_wavelength_m: float | None
    max_wavelength_m: float | None


class LassoPickRequest(Request):
    polygon: list[tuple[float, float]]
    mode: NonNegativeInt


class BoxPickRequest(Request):
    min_frequency_hz: float | None = None
    max_frequency_hz: float | None = None
    min_velocity_m_per_s: float | None = None
    max_velocity_m_per_s: float | None = None
    min_wavelength_m: float | None = None
    max_wavelength_m: float | None = None
    mode: NonNegativeInt


class ModeCountOut(BaseModel):
    """A mode picked on the line, and the windows holding a curve of it."""

    mode: int
    window_count: int


class PositionPicksOut(BaseModel):
    xmid_m: float
    modes: list[int]
    picked_by: Origin | None = None  # automatically ("auto") or by hand ("hand")


def _served[T](answer: Callable[[], T]) -> T:
    """`answer()`, the errors as the page reads them: a run another program writes, or a file
    from an earlier PAC, refused (409), no curve found (422), nothing there (404)."""
    try:
        return answer()
    except (RunBusy, FileUnreadable) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except io.NoCurveFound as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def _picks(
    folder: str, xmid_m: float, change: Callable[[], object] | None = None
) -> WindowPicksOut:
    """The window's picks as saved, once `change` (a pick, a deletion) has made them."""

    def read() -> WindowPicksOut:
        if change is not None:
            change()
        image = io.load_dispersion_image(folder, xmid_m)
        return WindowPicksOut(
            curves=list(io.window_curves(folder, xmid_m)),
            picked_by=io.picked_by(folder, xmid_m),
            min_wavelength_m=min_resolvable_wavelength(image.acquisition),
            max_wavelength_m=longest_reached_wavelength(image.acquisition),
        )

    return _served(read)


@router.get("/runs")
def list_runs() -> list[str]:
    """The runs (<profile>/<run_id>, newest first), then the folders of the older layout."""
    return get_run_folders()


@router.get("/xmids/{folder:path}")
def get_xmids(folder: str) -> list[float]:
    try:
        return get_xmid_folders(folder)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/dispersion_images/{folder:path}/{xmid_m}")
def get_dispersion_image(folder: str, xmid_m: float) -> DispersionImage:
    return _served(lambda: io.load_dispersion_image(folder, xmid_m))


@router.get("/dispersion_picks/{folder:path}/{xmid_m}")
def get_dispersion_picks(folder: str, xmid_m: float) -> WindowPicksOut:
    return _picks(folder, xmid_m)


@router.post("/dispersion_images/{folder:path}/{xmid_m}/pick/lasso")
def pick_lasso(folder: str, xmid_m: float, request: LassoPickRequest) -> WindowPicksOut:
    return _picks(
        folder, xmid_m, lambda: io.pick_lasso(folder, xmid_m, request.polygon, request.mode)
    )


@router.post("/dispersion_images/{folder:path}/{xmid_m}/pick/box")
def pick_box(folder: str, xmid_m: float, request: BoxPickRequest) -> WindowPicksOut:
    return _picks(
        folder,
        xmid_m,
        lambda: io.pick_box(
            folder,
            xmid_m,
            min_frequency_hz=request.min_frequency_hz,
            max_frequency_hz=request.max_frequency_hz,
            min_velocity_m_per_s=request.min_velocity_m_per_s,
            max_velocity_m_per_s=request.max_velocity_m_per_s,
            min_wavelength_m=request.min_wavelength_m,
            max_wavelength_m=request.max_wavelength_m,
            mode=request.mode,
        ),
    )


@router.post("/dispersion_images/{folder:path}/{xmid_m}/pick/auto")
def pick_auto(folder: str, xmid_m: float) -> WindowPicksOut:
    """The window's modes picked automatically from the line's labels, replacing its mode 0."""
    return _picks(folder, xmid_m, lambda: io.auto_pick(folder, xmid_m))


@router.delete("/dispersion_images/{folder:path}/{xmid_m}/pick/{mode}")
def delete_pick(folder: str, xmid_m: float, mode: NonNegativeInt) -> WindowPicksOut:
    return _picks(folder, xmid_m, lambda: io.delete_curve(folder, xmid_m, mode))


@router.get("/dispersion_image_modes/{folder:path}")
def get_dispersion_image_modes(folder: str) -> list[ModeCountOut]:
    try:
        counts = io.mode_counts(folder)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return [ModeCountOut(mode=mode, window_count=count) for mode, count in counts.items()]


@router.get("/dispersion_picks_by_position/{folder:path}")
def get_dispersion_picks_by_position(folder: str) -> list[PositionPicksOut]:
    try:
        picks = io.modes_by_position(folder)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return [
        PositionPicksOut(xmid_m=xmid_m, modes=modes, picked_by=origin)
        for xmid_m, modes, origin in picks
    ]


@router.get("/dispersion_pseudo_section/{folder:path}/{mode}")
def get_pseudo_section(folder: str, mode: NonNegativeInt) -> PseudoSection:
    try:
        return io.get_pseudo_section(folder, mode)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
