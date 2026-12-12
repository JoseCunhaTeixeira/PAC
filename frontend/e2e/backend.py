"""PAC's backend as the end-to-end tests serve it (playwright.config.ts): pac.api.main's app on
the port given, SPECFEM2D's runs stood in for as PAC's own tests stand in for them
(tests/modeling.py's stub_simulate: the stub's seismograms, and its dumps for the runs' waves),
all else PAC's own: a line made with its waves, and a shot's run made again for its waves, by
PAC's jobs, into PAC's files, read by PAC's routes. Its records folder holds PAC's tests' two
small profiles (tests/synthetic.py: shots and noise), which Processing's pages compute, pick and
invert."""

import os
import sys
from pathlib import Path

import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # PAC's folder: its tests' stand-ins

from sigpipe.algorithms.forward.waveform.fullwave import shots
from tests.modeling import stub_simulate
from tests.synthetic import write_profiles

shots.simulate = stub_simulate

# Not in the processes a processing job starts, which import this module again.
if __name__ == "__main__":
    write_profiles(Path(os.environ["PAC_RECORDS_DIR"]))
    uvicorn.run("pac.api.main:app", host="127.0.0.1", port=int(sys.argv[1]))
