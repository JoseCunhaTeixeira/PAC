import logging
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import APIRouter, HTTPException
from obspy import read
from pydantic import BaseModel

from masw.io.paths import INPUT_DIR
from sigpipe.algorithms.records.spectra import trace_spectra
from sigpipe.io.profile_folder import ProfileError, profile_folder

logger = logging.getLogger(__name__)

router = APIRouter(tags=["gather"])


def _record_path(folder: str, file: str) -> Path:
    """Record `file` of profile `folder` in the input folder: a 404 where the profile (any name
    that is not one of the input folder's) or the file is not there."""
    try:
        path = profile_folder(INPUT_DIR, folder) / file
    except ProfileError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {file}")
    return path


class GatherResponse(BaseModel):
    time_step_s: float
    sample_count: int
    traces: list[list[float]]


@router.get("/gather/{folder}/{file}")
def get_gather(
    folder: str, file: str, norm: Literal["trace", "global"] = "trace"
) -> GatherResponse:
    stream = read(str(_record_path(folder, file)))
    time_step_s = float(stream[0].stats.delta)

    data = np.array([tr.data for tr in stream], dtype=float)

    # Downsample in time to keep the payload small.
    step = max(1, data.shape[1] // 800)
    data = data[:, ::step]
    time_step_s *= step

    # Normalise to [-1, 1] for display, either trace-by-trace or globally.
    if norm == "trace":
        peak = np.max(np.abs(data), axis=1, keepdims=True)
    else:
        peak = np.full((data.shape[0], 1), np.max(np.abs(data)))
    peak[peak == 0] = 1.0
    normalized = data / peak

    return GatherResponse(
        time_step_s=time_step_s,
        sample_count=normalized.shape[1],
        traces=np.round(normalized, 4).tolist(),
    )


class SpectrumResponse(BaseModel):
    frequencies_hz: list[float]  # 0 to Nyquist
    # Each trace's amplitude spectrum, in the file's order (traces x frequencies), 0 to 1 of its
    # largest.
    amplitudes: list[list[float]]


@router.get("/spectrum/{folder}/{file}")
def get_spectrum(folder: str, file: str) -> SpectrumResponse:
    """Each trace's amplitude spectrum as the record's saved figure has it (sigpipe's
    trace_spectra: its mean removed, the whole of it, 0 to Nyquist, each scaled to its own
    largest): where its energy lies, for a filter's band to be chosen by it (a computing page's
    preview)."""
    stream = read(str(_record_path(folder, file)))
    data = np.array([tr.data for tr in stream], dtype=float)
    frequencies_hz, amplitudes = trace_spectra(data, 1.0 / float(stream[0].stats.delta))
    return SpectrumResponse(
        frequencies_hz=np.round(frequencies_hz, 3).tolist(),
        amplitudes=np.round(amplitudes, 3).tolist(),
    )
