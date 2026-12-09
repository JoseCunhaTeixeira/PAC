"""PAC's backend as the end-to-end tests serve it (playwright.config.ts): masw.api.main's app on
the port given, SPECFEM2D's runs stood in for as PAC's own tests stand in for them
(tests/modeling.py: the stub's seismograms for a line's making, its dumps for a shot's waves), all
else PAC's own: a line made and a shot's waves watched by PAC's jobs, into PAC's files, read by
PAC's routes. Its records folder holds PAC's tests' two small profiles (tests/synthetic.py: shots
and noise), which Processing's pages compute, pick and invert."""

import os
import sys
import threading
from pathlib import Path

import numpy as np
import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # PAC's folder: its tests' stand-ins

from tests.modeling import stub_frames, stub_seismograms
from tests.synthetic import write_profiles

from sigpipe.algorithms.forward.waveform.fullwave import runs, shots, wavefields
from sigpipe.running.tasks import ProgressCallback, threaded


def simulate(
    given: list[runs.Run],
    workers: int = 1,
    on_progress: ProgressCallback | None = None,
    stop: threading.Event | None = None,
) -> list[np.ndarray]:
    """The stub's seismograms of the runs `given`, as runs.simulate gives SPECFEM2D's."""
    return threaded(stub_seismograms, given, workers, on_progress, stop)


shots.simulate = simulate
wavefields.simulate_frames = stub_frames

# Not in the processes a processing job starts, which import this module again.
if __name__ == "__main__":
    write_profiles(Path(os.environ["MASW_RECORDS_DIR"]))
    uvicorn.run("masw.api.main:app", host="127.0.0.1", port=int(sys.argv[1]))
