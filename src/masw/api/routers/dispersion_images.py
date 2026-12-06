import logging
from collections.abc import Callable, Mapping, Sequence

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from masw.io import dispersion_images as io
from masw.io.folders import get_output_folders, get_xmid_folders
from masw.io.paths import FileUnreadable
from sigpipe.algorithms.picking.dispersion.curve import (
    longest_reached_wavelength,
    min_resolvable_wavelength,
)
from sigpipe.dataio.run.origin import Origin
from sigpipe.dataio.run.writing import RunBusy
from sigpipe.objects.dispersion import DispersionCurve, DispersionImage, VelocityType

logger = logging.getLogger(__name__)

router = APIRouter(tags=["dispersion_images"])

# Up to 3 capital letters followed by a number, e.g. "M0", "AB12".
LABEL_PATTERN = r"^[A-Z]{1,3}[0-9]+$"


class DispersionCurveOut(BaseModel):
    label: str
    frequencies: list[float]
    velocities: list[float]
    velocity_stds: list[float] | None = None
    velocity_type: VelocityType
    picked_by: Origin | None = None  # automatically ("auto") or by hand ("hand")


class DispersionImageOut(BaseModel):
    energies: list[list[float]]
    frequencies: list[float]
    velocities: list[float]
    velocity_type: VelocityType
    curves: list[DispersionCurveOut]
    # Where the checks' flags start: under min_wavelength (twice the smallest spacing) the
    # aliasing zone, over max_wavelength (three window lengths) beyond the window's reach. Both
    # along the ground, and undefined for an unknown geometry.
    min_wavelength: float | None
    max_wavelength: float | None


class LassoPickRequest(BaseModel):
    polygon: list[tuple[float, float]]
    label: str = Field(pattern=LABEL_PATTERN)


class BoxPickRequest(BaseModel):
    fmin: float | None = None
    fmax: float | None = None
    vmin: float | None = None
    vmax: float | None = None
    lbdmin: float | None = None
    lbdmax: float | None = None
    label: str = Field(pattern=LABEL_PATTERN)


class PositionPicksOut(BaseModel):
    xmid: float
    labels: list[str]
    picked_by: Origin | None = None  # automatically ("auto") or by hand ("hand")


class PseudoSectionOut(BaseModel):
    positions: list[float]
    frequencies: list[float]
    phase_velocities_by_frequency: list[list[float | None]]
    wavelengths: list[float]
    phase_velocities_by_wavelength: list[list[float | None]]


def rounded(values: np.ndarray, decimals: int) -> list[float]:
    """`values` to `decimals` decimals, as JSON writes them short: float32 values made float64
    first, or 0.1234 would come out 0.12340000271797180."""
    result: list[float] = np.round(np.asarray(values, dtype=np.float64), decimals).tolist()
    return result


def nan_to_none(rows: np.ndarray, decimals: int | None = None) -> list[list[float | None]]:
    """`rows` with None for NaN, to `decimals` decimals when given: what a plot can show, and a
    response a few times shorter than full precision."""
    # A per-cell Python loop (math.isnan + float() on every element) is fine
    # for a small dispersion-image map but multi-second for a fine-grained
    # velocity section (hundreds of thousands to millions of cells) --
    # astype(object) + boolean-mask assignment does the same NaN->None swap
    # in vectorized C instead.
    arr = np.asarray(rows, dtype=np.float64)
    if decimals is not None:
        arr = np.round(arr, decimals)
    out = arr.astype(object)
    out[np.isnan(arr)] = None
    result: list[list[float | None]] = out.tolist()
    return result


def _to_curve_out(curve: DispersionCurve, picked_by: Origin | None) -> DispersionCurveOut:
    return DispersionCurveOut(
        label=curve.mode.label,
        frequencies=rounded(curve.frequencies, 3),
        velocities=rounded(curve.velocities, 3),
        velocity_stds=rounded(curve.velocity_stds, 3) if curve.velocity_stds is not None else None,
        velocity_type=curve.velocity_type,
        picked_by=picked_by,
    )


def _to_image_out(
    image: DispersionImage, curves: Sequence[DispersionCurve], picked: Mapping[str, Origin]
) -> DispersionImageOut:
    """The image, its window's `curves` each with who picked it (`picked`, by mode)."""
    return DispersionImageOut(
        # The energies normalized (0 to 1): four decimals finer than any colour step.
        energies=[rounded(row, 4) for row in image.energies],
        frequencies=rounded(image.frequencies, 3),
        velocities=rounded(image.velocities, 3),
        velocity_type=image.velocity_type,
        curves=[_to_curve_out(curve, picked.get(curve.mode.label)) for curve in curves],
        min_wavelength=min_resolvable_wavelength(image.acquisition),
        max_wavelength=longest_reached_wavelength(image.acquisition),
    )


def _window(
    folder: str, xmid: float, change: Callable[[], object] | None = None
) -> DispersionImageOut:
    """The window's image and its curves as saved, once `change` (a pick, a deletion) has made
    them; the errors as the page reads them: a run another program writes, or a file from an
    earlier PAC, refused (409), no curve found (422), nothing there (404)."""
    try:
        if change is not None:
            change()
        image = io.load_dispersion_image(folder, xmid)
        return _to_image_out(image, io.window_curves(folder, xmid), io.picked_by(folder, xmid))
    except (RunBusy, FileUnreadable) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except io.NoCurveFound as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/output_folders")
def list_output_folders() -> list[str]:
    return get_output_folders()


@router.get("/xmids/{folder:path}")
def get_xmids(folder: str) -> list[float]:
    try:
        return get_xmid_folders(folder)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/dispersion_images/{folder:path}/{xmid}")
def get_dispersion_image(folder: str, xmid: float) -> DispersionImageOut:
    return _window(folder, xmid)


@router.post("/dispersion_images/{folder:path}/{xmid}/pick/lasso")
def pick_lasso(folder: str, xmid: float, request: LassoPickRequest) -> DispersionImageOut:
    return _window(
        folder, xmid, lambda: io.pick_lasso(folder, xmid, request.polygon, request.label)
    )


@router.post("/dispersion_images/{folder:path}/{xmid}/pick/box")
def pick_box(folder: str, xmid: float, request: BoxPickRequest) -> DispersionImageOut:
    return _window(
        folder,
        xmid,
        lambda: io.pick_box(
            folder,
            xmid,
            fmin=request.fmin,
            fmax=request.fmax,
            vmin=request.vmin,
            vmax=request.vmax,
            lbdmin=request.lbdmin,
            lbdmax=request.lbdmax,
            label=request.label,
        ),
    )


@router.post("/dispersion_images/{folder:path}/{xmid}/pick/auto")
def pick_auto(folder: str, xmid: float) -> DispersionImageOut:
    """The window's modes picked automatically from the line's labels, replacing its M0."""
    return _window(folder, xmid, lambda: io.auto_pick(folder, xmid))


@router.delete("/dispersion_images/{folder:path}/{xmid}/pick/{label}")
def delete_pick(folder: str, xmid: float, label: str) -> DispersionImageOut:
    return _window(folder, xmid, lambda: io.delete_curve(folder, xmid, label))


@router.get("/dispersion_image_labels/{folder:path}")
def get_dispersion_image_labels(folder: str) -> dict[str, int]:
    try:
        return io.list_labels(folder)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/dispersion_picks_by_position/{folder:path}")
def get_dispersion_picks_by_position(folder: str) -> list[PositionPicksOut]:
    try:
        picks = io.list_labels_by_position(folder)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return [
        PositionPicksOut(xmid=xmid, labels=labels, picked_by=origin)
        for xmid, labels, origin in picks
    ]


@router.get("/dispersion_pseudo_section/{folder:path}/{label}")
def get_pseudo_section(folder: str, label: str) -> PseudoSectionOut:
    try:
        section = io.get_pseudo_section(folder, label)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return PseudoSectionOut(
        positions=rounded(section.positions, 3),
        frequencies=rounded(section.frequencies, 3),
        phase_velocities_by_frequency=nan_to_none(section.phase_velocities_by_frequency, 1),
        wavelengths=rounded(section.wavelengths, 3),
        phase_velocities_by_wavelength=nan_to_none(section.phase_velocities_by_wavelength, 1),
    )
