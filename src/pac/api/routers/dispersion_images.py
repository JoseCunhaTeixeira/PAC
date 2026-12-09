import logging
from collections.abc import Callable

from fastapi import APIRouter, HTTPException
from pydantic import NonNegativeInt

from pac.bookkeeping.locks import RunBusy
from pac.io import dispersion_images as io
from pac.io.folders import run_folders, window_positions_m
from pac.models.picking import LassoPickRequest, ModeCount, PositionPicks, WindowPicks
from sigpipe.algorithms.dispersion.resolution import (
    longest_reached_wavelength,
    min_resolvable_wavelength,
)
from sigpipe.objects.dispersion.dispersion import DispersionImage
from sigpipe.objects.dispersion.picking import Box
from sigpipe.objects.dispersion.sections import PseudoSection

logger = logging.getLogger(__name__)

router = APIRouter(tags=["dispersion_images"])


def _served[T](answer: Callable[[], T]) -> T:
    """`answer()`, the errors as the page reads them: a run another program writes refused
    (409), no curve found (422), nothing there (404)."""
    try:
        return answer()
    except RunBusy as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except io.NoCurveFound as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def _picks(folder: str, xmid_m: float, change: Callable[[], object] | None = None) -> WindowPicks:
    """The window's picks as saved, once `change` (a pick, a deletion) has made them."""

    def read() -> WindowPicks:
        if change is not None:
            change()
        image = io.load_dispersion_image(folder, xmid_m)
        return WindowPicks(
            curves=list(io.window_curves(folder, xmid_m)),
            picked_by=io.picked_by(folder, xmid_m),
            min_wavelength_m=min_resolvable_wavelength(image.acquisition),
            max_wavelength_m=longest_reached_wavelength(image.acquisition),
        )

    return _served(read)


@router.get("/runs")
def list_runs() -> list[str]:
    """The runs (<profile>/<run_id>), newest first."""
    return run_folders()


@router.get("/xmids/{folder:path}")
def get_xmids(folder: str) -> list[float]:
    """The middles of the run's windows, in order."""
    try:
        return window_positions_m(folder)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/dispersion_images/{folder:path}/{xmid_m}")
def get_dispersion_image(folder: str, xmid_m: float) -> DispersionImage:
    return _served(lambda: io.load_dispersion_image(folder, xmid_m))


@router.get("/dispersion_picks/{folder:path}/{xmid_m}")
def get_dispersion_picks(folder: str, xmid_m: float) -> WindowPicks:
    return _picks(folder, xmid_m)


@router.post("/dispersion_images/{folder:path}/{xmid_m}/pick/lasso")
def pick_lasso(folder: str, xmid_m: float, request: LassoPickRequest) -> WindowPicks:
    return _picks(
        folder, xmid_m, lambda: io.pick_lasso(folder, xmid_m, request.polygon, request.mode)
    )


@router.post("/dispersion_images/{folder:path}/{xmid_m}/pick/box")
def pick_box(folder: str, xmid_m: float, bounds: Box) -> WindowPicks:
    """The window's curve of a mode picked within sigpipe's Box: a bound that bounds nothing
    refused (a 422 naming it), as sigpipe refuses it."""
    return _picks(folder, xmid_m, lambda: io.pick_box(folder, xmid_m, bounds))


@router.post("/dispersion_images/{folder:path}/{xmid_m}/pick/auto")
def pick_auto(folder: str, xmid_m: float) -> WindowPicks:
    """The window's modes picked automatically from the line's labels, replacing its mode 0."""
    return _picks(folder, xmid_m, lambda: io.auto_pick(folder, xmid_m))


@router.delete("/dispersion_images/{folder:path}/{xmid_m}/pick/{mode}")
def delete_pick(folder: str, xmid_m: float, mode: NonNegativeInt) -> WindowPicks:
    return _picks(folder, xmid_m, lambda: io.delete_curve(folder, xmid_m, mode))


@router.get("/dispersion_image_modes/{folder:path}")
def get_dispersion_image_modes(folder: str) -> list[ModeCount]:
    try:
        counts = io.mode_counts(folder)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return [ModeCount(mode=mode, window_count=count) for mode, count in counts.items()]


@router.get("/dispersion_picks_by_position/{folder:path}")
def get_dispersion_picks_by_position(folder: str) -> list[PositionPicks]:
    try:
        picks = io.modes_by_position(folder)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return [
        PositionPicks(xmid_m=xmid_m, modes=modes, picked_by=origin)
        for xmid_m, modes, origin in picks
    ]


@router.get("/dispersion_pseudo_section/{folder:path}/{mode}")
def get_pseudo_section(folder: str, mode: NonNegativeInt) -> PseudoSection:
    try:
        return io.get_pseudo_section(folder, mode)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
