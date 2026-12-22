"""The Dispersion picking page's routes: a run's windows (by their middles), the modes picked
along it and what each window holds picked, every window's curves, a mode's pseudo-section; a
window's image and its picks, a curve picked in it (with the lasso, a box or automatically: found
by sigpipe's tracker, the page starting from its picking's defaults, then picked along its
corridor as a lasso picks) and a mode's curve deleted."""

from collections.abc import Callable

from fastapi import APIRouter
from pydantic import NonNegativeInt
from sigpipe.algorithms.dispersion.resolution import (
    longest_reached_wavelength,
    min_resolvable_wavelength,
)
from sigpipe.objects.dispersion.dispersion import DispersionImage
from sigpipe.objects.dispersion.picking import (
    REACHED_WAVELENGTH_IN_WINDOW_LENGTHS,
    Box,
    Picking,
)
from sigpipe.objects.dispersion.sections import PseudoSection

from pac.api.answers import RunPath, answered
from pac.api.checks import check_no_job, works_on_run
from pac.io import dispersion_images as io
from pac.io.folders import window_positions_m
from pac.io.paths import window_path
from pac.models.picking import (
    LassoPickRequest,
    ModeCount,
    PositionPicks,
    WindowCurves,
    WindowPicks,
)

router = APIRouter(tags=["dispersion"])


def _picks(
    run: str, xmid_m: float, change: Callable[[], object] | None = None, refused_status: int = 422
) -> WindowPicks:
    """The window's picks as saved, once `change` (a pick, a deletion) has made them: none made
    while a job works on the run (check_no_job, a 409 naming it). No such run or window: a 404;
    the change refused (a lasso around too little): `refused_status`, its reason."""
    if change is not None:
        check_no_job(f"Run {run}", lambda job: works_on_run(job, run), "try again")
        answered(lambda: window_path(run, xmid_m))
        answered(change, refused_status)

    def read() -> WindowPicks:
        image = io.load_dispersion_image(run, xmid_m)
        return WindowPicks(
            curves=list(io.window_curves(run, xmid_m)),
            picked_by=io.picked_by(run, xmid_m),
            min_wavelength_m=min_resolvable_wavelength(image.acquisition),
            max_wavelength_m=longest_reached_wavelength(image.acquisition),
            max_wavelength_in_window_lengths=REACHED_WAVELENGTH_IN_WINDOW_LENGTHS,
        )

    return answered(read)


@router.get("/dispersion/defaults")
def get_defaults() -> Picking:
    """The picking Auto-pick starts from: sigpipe's."""
    return Picking()


@router.get("/dispersion/{run:path}/windows")
def get_windows(run: RunPath) -> list[float]:
    """The middles of the run's windows, in order."""
    return answered(lambda: window_positions_m(run))


@router.get("/dispersion/{run:path}/modes")
def get_modes(run: RunPath) -> list[ModeCount]:
    """The modes picked along the run, each with the windows holding a curve of it."""
    counts = answered(lambda: io.mode_counts(run))
    return [ModeCount(mode=mode, window_count=count) for mode, count in counts.items()]


@router.get("/dispersion/{run:path}/picked")
def get_picked(run: RunPath) -> list[PositionPicks]:
    """Each window's middle, the modes picked in it and who picked them."""
    picks = answered(lambda: io.modes_by_position(run))
    return [
        PositionPicks(xmid_m=xmid_m, modes=modes, picked_by=origin)
        for xmid_m, modes, origin in picks
    ]


@router.get("/dispersion/{run:path}/curves")
def get_curves(run: RunPath) -> list[WindowCurves]:
    """Every window's curves as saved, in the windows' order: the picks' question reads them at
    once."""
    return answered(
        lambda: [
            WindowCurves(xmid_m=xmid_m, curves=list(io.window_curves(run, xmid_m)))
            for xmid_m in window_positions_m(run)
        ]
    )


@router.get("/dispersion/{run:path}/pseudo_sections/{mode}")
def get_pseudo_section(run: RunPath, mode: NonNegativeInt) -> PseudoSection:
    return answered(lambda: io.get_pseudo_section(run, mode))


@router.get("/dispersion/{run:path}/windows/{xmid_m}/image")
def get_image(run: RunPath, xmid_m: float) -> DispersionImage:
    return answered(lambda: io.load_dispersion_image(run, xmid_m))


@router.get("/dispersion/{run:path}/windows/{xmid_m}/picks")
def get_picks(run: RunPath, xmid_m: float) -> WindowPicks:
    return _picks(run, xmid_m)


@router.post("/dispersion/{run:path}/windows/{xmid_m}/picks/lasso")
def pick_lasso(run: RunPath, xmid_m: float, request: LassoPickRequest) -> WindowPicks:
    return _picks(
        run, xmid_m, lambda: io.pick_lasso(run, xmid_m, request.lasso_vertices, request.mode)
    )


@router.post("/dispersion/{run:path}/windows/{xmid_m}/picks/box")
def pick_box(run: RunPath, xmid_m: float, bounds: Box) -> WindowPicks:
    """The window's curve of a mode picked within sigpipe's Box: a bound that bounds nothing
    refused (a 422 naming it), as sigpipe refuses it."""
    return _picks(run, xmid_m, lambda: io.pick_box(run, xmid_m, bounds))


@router.post("/dispersion/{run:path}/windows/{xmid_m}/picks/auto")
def pick_auto(run: RunPath, xmid_m: float, picking: Picking | None = None) -> WindowPicks:
    """The window's mode 0 picked automatically (io.auto_pick: found by sigpipe's tracker with
    `picking`, none given its defaults, then picked along its corridor as a lasso picks), replacing
    its own; a setting sigpipe refuses refused (a 422 naming it)."""
    return _picks(run, xmid_m, lambda: io.auto_pick(run, xmid_m, picking or Picking()))


@router.delete("/dispersion/{run:path}/windows/{xmid_m}/picks/{mode}")
def delete_pick(run: RunPath, xmid_m: float, mode: NonNegativeInt) -> WindowPicks:
    # A curve not there to delete: none such, a 404.
    return _picks(run, xmid_m, lambda: io.delete_curve(run, xmid_m, mode), refused_status=404)
