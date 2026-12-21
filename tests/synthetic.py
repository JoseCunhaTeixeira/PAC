"""Synthetic profiles for the MASW layer, written as PAC keeps them: records (MiniSEED here), a
receiver_positions.yaml, and for shots a source_positions.yaml; a profile's processing as PAC's
forms send it; a site's Silex model as the petro page imports it."""

import io
import json
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from obspy import Stream as ObspyStream
from obspy import Trace, UTCDateTime
from sigpipe.algorithms.inversion.dispersion.petro.catalog import (
    BUNDLED_FROM_SILEX,
    CARD_FILE,
    MODEL_FILES,
    bundled_silex_model_folder,
)
from sigpipe.applications.profile.processing import ProcessingMode
from sigpipe.pipelines.step import Step
from sigpipe.pipelines.steps.files import Save
from sigpipe.pipelines.steps.records import Shift

from pac.presets import preset

SAMPLING_FREQUENCY_HZ = 1_000.0
RECEIVER_COUNT = 12
RECEIVER_SPACING_M = 1.0
VELOCITY_M_PER_S = 200.0  # the surface wave of the shots
FREQUENCY_HZ = 20.0  # the wavelet's centre
SOURCE_POSITIONS_M = {"1.mseed": -2.0, "2.mseed": 13.0}  # before the profile and past it
ZIP = {"Content-Type": "application/zip"}  # a model's zip as the petro page sends it
# The Silex model the tests invert with, sigpipe's bundled one: where it is not copied in, the
# tests stop at once, saying how to get it (bundled_silex_model_folder).
BUNDLED_MODEL = bundled_silex_model_folder(next(iter(BUNDLED_FROM_SILEX))).name


def _write(path: Path, amplitudes: np.ndarray) -> None:
    traces = [
        Trace(
            data=row.astype(np.float32),
            header={
                "sampling_rate": SAMPLING_FREQUENCY_HZ,
                "starttime": UTCDateTime(0),
                "station": f"R{i:02d}",
            },
        )
        for i, row in enumerate(amplitudes)
    ]
    ObspyStream(traces).write(str(path), format="MSEED")


def _shot(source_x_m: float, rng: np.random.Generator) -> np.ndarray:
    """A causal wavelet moving out at VELOCITY_M_PER_S from `source_x_m`, over weak noise, 1 s
    long."""
    times_s = np.arange(int(SAMPLING_FREQUENCY_HZ)) / SAMPLING_FREQUENCY_HZ
    offsets_m = np.abs(np.arange(RECEIVER_COUNT) * RECEIVER_SPACING_M - source_x_m)
    amplitudes = rng.standard_normal((RECEIVER_COUNT, times_s.size)) * 0.01
    for i, offset_m in enumerate(offsets_m):
        delay_s = times_s - offset_m / VELOCITY_M_PER_S
        pulse = np.where(
            delay_s >= 0,
            delay_s
            * np.exp(-2 * FREQUENCY_HZ * delay_s)
            * np.cos(2 * np.pi * FREQUENCY_HZ * delay_s),
            0.0,
        )
        amplitudes[i] += pulse / (np.exp(-1) / (2 * FREQUENCY_HZ)) / np.sqrt(offset_m)
    return amplitudes


def write_profiles(root: Path) -> None:
    """Two profiles in `root`: `shots` (active: two shots, one at each end) and `noise` (passive:
    4 s of ambient noise)."""
    rng = np.random.default_rng(0)
    receivers = [{"x_m": i * RECEIVER_SPACING_M, "z_m": 0.0} for i in range(RECEIVER_COUNT)]

    shots = root / "shots"
    shots.mkdir()
    for name, x_m in SOURCE_POSITIONS_M.items():
        _write(shots / name, _shot(x_m, rng))
    (shots / "receiver_positions.yaml").write_text(yaml.safe_dump(receivers), encoding="utf-8")
    (shots / "source_positions.yaml").write_text(
        yaml.safe_dump(
            {name: {"x_m": x_m, "z_m": 0.0} for name, x_m in SOURCE_POSITIONS_M.items()}
        ),
        encoding="utf-8",
    )

    noise = root / "noise"
    noise.mkdir()
    _write(noise / "1.mseed", rng.standard_normal((RECEIVER_COUNT, int(4 * SAMPLING_FREQUENCY_HZ))))
    (noise / "receiver_positions.yaml").write_text(yaml.safe_dump(receivers), encoding="utf-8")


def processing(
    mode: str,
    *records: Step,
    windows: Mapping[type[Step], Step] | None = None,
    **windowing: float,
) -> dict[str, Any]:
    """sigpipe's preset of `mode` as PAC's forms send it: its windows `windowing`; the steps
    `records` added to each record's (a Shift first, the others before its Save); each of the
    windows' steps of a kind in `windows` replaced by the step it maps to."""
    processing = preset(ProcessingMode(mode))
    kept = processing.records.steps
    at = next(index for index, step in enumerate(kept) if isinstance(step, Save))
    shifts = tuple(step for step in records if isinstance(step, Shift))
    others = tuple(step for step in records if not isinstance(step, Shift))
    replacing = windows or {}
    processing = processing.replace(
        windowing=processing.windowing.replace(**windowing),
        records=processing.records.replace(steps=(*shifts, *kept[:at], *others, *kept[at:])),
        windows=processing.windows.replace(
            steps=tuple(replacing.get(type(step), step) for step in processing.windows.steps)
        ),
    )
    return processing.model_dump(mode="json")


def silex_model_zip(name: str, in_a_folder: bool = True, without: str | None = None) -> bytes:
    """A zip of a Silex model's folder: sigpipe's bundled model under card name `name`, its files
    in a folder of the zip (as a folder zipped) or at its root, file `without` left out."""
    bundled = bundled_silex_model_folder(BUNDLED_MODEL)
    card = json.loads((bundled / CARD_FILE).read_text(encoding="utf-8")) | {"name": name}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for file in MODEL_FILES:
            if file != without:
                data = json.dumps(card) if file == CARD_FILE else (bundled / file).read_bytes()
                archive.writestr(f"{name}/{file}" if in_a_folder else file, data)
    return buffer.getvalue()
