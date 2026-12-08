import logging
from collections.abc import Callable, Mapping, Sequence

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, NonNegativeInt

from masw.bookkeeping.locks import RunBusy
from masw.bookkeeping.origin import Origin
from masw.io import dispersion_images as io
from masw.io.folders import get_output_folders, get_xmid_folders
from masw.io.paths import FileUnreadable
from sigpipe.algorithms.dispersion.resolution import (
    longest_reached_wavelength,
    min_resolvable_wavelength,
)
from sigpipe.objects.dispersion.dispersion import (
    DispersionCurve,
    DispersionImage,
    VelocityType,
    WaveType,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["dispersion_images"])


class DispersionCurveOut(BaseModel):
    wave_type: WaveType
    velocity_type: VelocityType
    mode: int
    frequencies_hz: list[float]
    velocities_m_per_s: list[float]
    velocity_stds_m_per_s: list[float] | None = None
    picked_by: Origin | None = None  # automatically ("auto") or by hand ("hand")


class DispersionImageOut(BaseModel):
    energies: list[list[float]]
    frequencies_hz: list[float]
    velocities_m_per_s: list[float]
    wave_type: WaveType
    velocity_type: VelocityType
    curves: list[DispersionCurveOut]
    # Where the checks' flags start: under min_wavelength_m (twice the smallest spacing) the
    # aliasing zone, over max_wavelength_m (three window lengths) beyond the window's reach. Both
    # along the ground, and undefined for an unknown geometry.
    min_wavelength_m: float | None
    max_wavelength_m: float | None


class LassoPickRequest(BaseModel):
    polygon: list[tuple[float, float]]
    mode: NonNegativeInt


class BoxPickRequest(BaseModel):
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


class PseudoSectionOut(BaseModel):
    wave_type: WaveType
    mode: int
    positions_m: list[float]
    frequencies_hz: list[float]
    phase_velocities_by_frequency_m_per_s: list[list[float | None]]
    wavelengths_m: list[float]
    phase_velocities_by_wavelength_m_per_s: list[list[float | None]]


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
        wave_type=curve.wave_type,
        velocity_type=curve.velocity_type,
        mode=curve.mode,
        frequencies_hz=rounded(curve.frequencies_hz, 3),
        velocities_m_per_s=rounded(curve.velocities_m_per_s, 3),
        velocity_stds_m_per_s=rounded(curve.velocity_stds_m_per_s, 3)
        if curve.velocity_stds_m_per_s is not None
        else None,
        picked_by=picked_by,
    )


def _to_image_out(
    image: DispersionImage, curves: Sequence[DispersionCurve], picked: Mapping[int, Origin]
) -> DispersionImageOut:
    """The image, its window's `curves` each with who picked it (`picked`, by mode)."""
    return DispersionImageOut(
        # The energies normalized (0 to 1): four decimals finer than any colour step.
        energies=[rounded(row, 4) for row in image.energies],
        frequencies_hz=rounded(image.frequencies_hz, 3),
        velocities_m_per_s=rounded(image.velocities_m_per_s, 3),
        wave_type=image.wave_type,
        velocity_type=image.velocity_type,
        curves=[_to_curve_out(curve, picked.get(curve.mode)) for curve in curves],
        min_wavelength_m=min_resolvable_wavelength(image.acquisition),
        max_wavelength_m=longest_reached_wavelength(image.acquisition),
    )


def _window(
    folder: str, xmid_m: float, change: Callable[[], object] | None = None
) -> DispersionImageOut:
    """The window's image and its curves as saved, once `change` (a pick, a deletion) has made
    them; the errors as the page reads them: a run another program writes, or a file from an
    earlier PAC, refused (409), no curve found (422), nothing there (404)."""
    try:
        if change is not None:
            change()
        image = io.load_dispersion_image(folder, xmid_m)
        return _to_image_out(image, io.window_curves(folder, xmid_m), io.picked_by(folder, xmid_m))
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


@router.get("/dispersion_images/{folder:path}/{xmid_m}")
def get_dispersion_image(folder: str, xmid_m: float) -> DispersionImageOut:
    return _window(folder, xmid_m)


@router.post("/dispersion_images/{folder:path}/{xmid_m}/pick/lasso")
def pick_lasso(folder: str, xmid_m: float, request: LassoPickRequest) -> DispersionImageOut:
    return _window(
        folder, xmid_m, lambda: io.pick_lasso(folder, xmid_m, request.polygon, request.mode)
    )


@router.post("/dispersion_images/{folder:path}/{xmid_m}/pick/box")
def pick_box(folder: str, xmid_m: float, request: BoxPickRequest) -> DispersionImageOut:
    return _window(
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
def pick_auto(folder: str, xmid_m: float) -> DispersionImageOut:
    """The window's modes picked automatically from the line's labels, replacing its mode 0."""
    return _window(folder, xmid_m, lambda: io.auto_pick(folder, xmid_m))


@router.delete("/dispersion_images/{folder:path}/{xmid_m}/pick/{mode}")
def delete_pick(folder: str, xmid_m: float, mode: NonNegativeInt) -> DispersionImageOut:
    return _window(folder, xmid_m, lambda: io.delete_curve(folder, xmid_m, mode))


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
def get_pseudo_section(folder: str, mode: NonNegativeInt) -> PseudoSectionOut:
    try:
        section = io.get_pseudo_section(folder, mode)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return PseudoSectionOut(
        wave_type=section.wave_type,
        mode=section.mode,
        positions_m=rounded(section.positions_m, 3),
        frequencies_hz=rounded(section.frequencies_hz, 3),
        phase_velocities_by_frequency_m_per_s=nan_to_none(
            section.phase_velocities_by_frequency_m_per_s, 1
        ),
        wavelengths_m=rounded(section.wavelengths_m, 3),
        phase_velocities_by_wavelength_m_per_s=nan_to_none(
            section.phase_velocities_by_wavelength_m_per_s, 1
        ),
    )
