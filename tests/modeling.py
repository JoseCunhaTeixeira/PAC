"""The Modeling app's tests' helpers: a column of elastic layers written as tuples at a position
along a profile (layered), and a column's layers back as tuples (layers_of); a stand-in for
SPECFEM2D's runs (stub_simulate: their seismograms, stub_seismograms, and their dumps, stub_dumps)
and for a modeling's trials (stub_time_runs), which conftest's specfem_runs and the end-to-end
tests' backend put in sigpipe's place; stand-ins for SPECFEM2D's programs, and for a Docker that
does not answer (as sigpipe's own tests' specfem2d_fakes writes them: sh scripts, so that they run
on a PATH holding nothing else); and a wavelet's file as a person gives one (WAVELET_TEXT)."""

import io
import json
import threading
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
from sigpipe.algorithms.forward.waveform.fullwave import programs, runs
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.forward.modeling import ModelingRound, ModelingTime
from sigpipe.objects.grounds.velocity_model import VelocityModel
from sigpipe.running.tasks import ProgressCallback, check, threaded

# A column's thicknesses, shear and compressional velocities and densities.
type Layers = tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...], tuple[float, ...]]


def layered(
    thicknesses_m: tuple[float, ...],
    shear_velocities_m_per_s: tuple[float, ...],
    compressional_velocities_m_per_s: tuple[float, ...],
    densities_kg_per_m3: tuple[float, ...],
    position_m: float = 0.0,
) -> VelocityModel:
    """A column of these layers (the half-space last) at `position_m` (m along a profile), at
    elevation 0."""
    return VelocityModel(
        thicknesses_m=np.array(thicknesses_m, dtype=float),
        shear_velocities_m_per_s=np.array(shear_velocities_m_per_s, dtype=float),
        compressional_velocities_m_per_s=np.array(compressional_velocities_m_per_s, dtype=float),
        densities_kg_per_m3=np.array(densities_kg_per_m3, dtype=float),
        position=Coordinate(x_m=position_m, y_m=0.0, z_m=0.0),
    )


def layers_of(column: VelocityModel) -> Layers:
    """`column`'s thicknesses, shear and compressional velocities and densities, as tuples."""
    assert column.densities_kg_per_m3 is not None  # the tests' columns hold theirs
    return (
        tuple(column.thicknesses_m.tolist()),
        tuple(column.shear_velocities_m_per_s.tolist()),
        tuple(column.compressional_velocities_m_per_s.tolist()),
        tuple(column.densities_kg_per_m3.tolist()),
    )


# When the stub's wavelet peaks after the shot (s).
STUB_DELAY_S = 0.06


def stub_seismograms(run: runs.Run) -> np.ndarray:
    """A stand-in for SPECFEM2D's seismograms of `run`: a 20 Hz Ricker wavelet 60 ms after the
    shot (2e-5 of its peak at the shot: causal, as SPECFEM2D's), arriving at 200 m/s, falling as
    1/√r, at its stations' distances r and its rate."""
    rows = run.files["DATA/STATIONS"].decode().splitlines()
    r = np.abs([float(row.split()[2]) for row in rows])[:, None]  # a section's either way
    par_file_rows = run.files["DATA/Par_file"].decode().splitlines()
    entries = {key: value for key, _, value in (row.partition(" = ") for row in par_file_rows)}
    sample_interval_s = float(entries["DT"]) * int(entries["NTSTEP_BETWEEN_OUTPUT_SAMPLE"])
    times_s = np.arange(run.sample_count)[None, :] * sample_interval_s
    squared_argument = (np.pi * 20.0 * (times_s - STUB_DELAY_S - r / 200.0)) ** 2
    return ((1 - 2 * squared_argument) * np.exp(-squared_argument) / np.sqrt(r)).astype(np.float32)


# How fast the stub's waves leave the shot (m/s), and how wide their ring is (m).
STUB_WAVE_VELOCITY_M_PER_S = 50.0
STUB_RING_WIDTH_M = 2.0


def stub_dumps(run: runs.Run) -> tuple[np.ndarray, np.ndarray]:
    """A stand-in for the dumps of `run`, a run dumping its waves (sigpipe's runs.simulate hands
    them to its on_frames): its mesh's nodes, and at each of its frames a ring of upward motion
    STUB_RING_WIDTH_M wide leaving the source at STUB_WAVE_VELOCITY_M_PER_S, at the frame's time
    from the run's start."""
    points_m = np.loadtxt(io.StringIO(run.files["DATA/nodes_coords_file"].decode()), skiprows=1)
    rows = run.files["DATA/SOURCE"].decode().splitlines()
    source = dict(row.split(" = ") for row in rows)
    distances_m = np.hypot(points_m[:, 0], points_m[:, 1] - float(source["zs"]))
    times_s = (np.array(run.frame_steps) - 1) * run.time_step_s
    off_ring_m = distances_m[None, :] - STUB_WAVE_VELOCITY_M_PER_S * times_s[:, None]
    rings = np.exp(-((off_ring_m / STUB_RING_WIDTH_M) ** 2))
    return points_m, np.stack((np.zeros_like(rings), rings), axis=-1).astype(np.float32)


def stub_simulate(
    given: list[runs.Run],
    workers: int = 1,
    on_progress: ProgressCallback | None = None,
    stop: threading.Event | None = None,
    on_frames: Callable[[int, np.ndarray, np.ndarray], None] | None = None,
) -> list[np.ndarray]:
    """A stand-in for sigpipe's runs.simulate: the stub's seismograms of the runs `given`
    (stub_seismograms, `workers` at once, their progress told, stopped at will), and the dumps of
    those dumping their waves handed to `on_frames` once they are dumped, in their order, the stop
    heard between them (stub_dumps), as SPECFEM2D's."""
    seismograms = threaded(stub_seismograms, given, workers, on_progress, stop)
    for index, run in enumerate(given):
        if on_frames is not None and run.frame_steps:
            check(stop)
            on_frames(index, *stub_dumps(run))
    return seismograms


def stub_time_runs(
    given: list[runs.Run],
    workers: int = 1,
    on_progress: ProgressCallback | None = None,
    stop: threading.Event | None = None,
) -> ModelingTime:
    """A stand-in for sigpipe's runs.time_runs: the runs `given` (each once) tried in one round, a
    core each (no Open MPI), 100 steps at 1 s a step from no start, its progress told, stopped at
    will."""
    check(stop)
    count = len({run.key for run in given})
    if on_progress is not None:
        on_progress(0, 1)
    tried = ModelingRound(
        processes=(1,) * count, round_count=1, start_s=0.0, step_s=1.0, step_count=100
    )
    if on_progress is not None:
        on_progress(1, 1)
    return runs.modeling_time(workers, count, 0, [tried] if count else [], mpi=False)


# The install command's record of a build of the tested release, for the CPU.
TESTED = {
    "version": programs.SPECFEM2D_VERSION,
    "commit": programs.SPECFEM2D_COMMIT,
    "cuda": False,
}


def executable(path: Path, text: str) -> Path:
    """The sh script `text` as an executable `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/bin/sh\n{text}\n")
    path.chmod(0o755)
    return path


def fake_programs(folder: Path, record: Mapping[str, object] | None = None) -> Path:
    """SPECFEM2D's two programs in `folder` (they do nothing), the install command's record
    beside it where given."""
    for program in programs.PROGRAMS:
        executable(folder / program, "exit 0")
    if record is not None:
        (folder.parent / programs.BUILD_RECORD).write_text(json.dumps(record))
    return folder


# A wavelet's file as a person gives one (sigpipe's FileWavelet reads it): two columns, time (s)
# and amplitude, a sample a line. A 25 Hz Ricker sampled at 2_000 Hz from 0.08 s before its time
# zero (its peak) to as long after.
TIMES_S = np.arange(-0.08, 0.08, 5e-4)
RICKER = (1 - 2 * (np.pi * 25.0 * TIMES_S) ** 2) * np.exp(-((np.pi * 25.0 * TIMES_S) ** 2))
WAVELET_TEXT = "".join(
    f"{time_s:.6f} {amplitude:.9g}\n" for time_s, amplitude in zip(TIMES_S, RICKER, strict=True)
)
