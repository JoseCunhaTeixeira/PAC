"""A line made by code, as sigpipe's users make one, for the end-to-end tests
(e2e/modeling-visualization.spec.ts): the blank drawing's ground as PAC begins it (pac.io.drawings'
blank: one layer, the half-space, over 0 to 100 m and 25 m down), 24 receivers 2 m apart from
x 26 m and an end shot a spacing past each end, each shot's run spun about it (sigpipe's
axisymmetric runs, which PAC's Computing page does not make), modeled by sigpipe, SPECFEM2D's runs
stood in for as PAC's tests stand in for them (tests/modeling.py's stub_simulate), and written as
line <name> of the modeling folder <modeling>, no waves kept."""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # PAC's folder: its tests' stand-ins

from sigpipe.algorithms.forward.waveform.fullwave import shots
from sigpipe.applications.line.modeling import Receivers, model_line, write_line
from sigpipe.objects.grounds.drawing import DrawingFile
from tests.modeling import stub_simulate

from pac.io.drawings import DRAWING_FILE, RECORDS_FOLDER, blank
from pac.presets import new_line

shots.simulate = stub_simulate


def main(modeling: Path, name: str) -> None:
    line = new_line()
    # The drawing's file read by model_line, the line's folder then holding its copy alone (no
    # drawing of PAC's: write_line's model folder).
    with tempfile.TemporaryDirectory(dir=modeling, prefix=".by-code-") as scratch:
        drawn = Path(scratch) / DRAWING_FILE
        blank().save(drawn)
        spun = line.replace(
            ground=DrawingFile(path=drawn),
            receivers=Receivers(
                positions_m=tuple(26.0 + 2.0 * i for i in range(24)), spacing_m=2.0
            ),
            shots=line.shots.replace(positions_m=None, end_spacing_count=1),
            specfem2d=line.specfem2d.replace(geometry="axisymmetric"),
        )
        write_line(model_line(spun, workers=1), modeling / name / RECORDS_FOLDER)


# Not in the processes the line's runs start, which import this module again.
if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
