"""A profile modeled by code, as sigpipe's users model one, for the end-to-end tests
(e2e/modeling-visualization.spec.ts): the blank drawing's ground as PAC begins it (pac.io.drawings'
blank: one layer, the half-space, over 0 to 100 m and 25 m down), 24 receivers 2 m apart from
x 26 m and an end shot a spacing past each end, each shot's run spun about it (sigpipe's
axisymmetric runs, which PAC's Drawing page does not model), modeled by sigpipe, SPECFEM2D's runs
stood in for as PAC's tests stand in for them (tests/modeling.py's stub_simulate), and written as
profile <name> of the modeling folder <modeling>, no waves kept."""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # PAC's folder: its tests' stand-ins

from sigpipe.algorithms.forward.waveform.fullwave import shots
from sigpipe.applications.profile.modeling import Receivers, model_profile, write_modeled_profile
from sigpipe.objects.grounds.drawing import DrawingFile
from tests.modeling import stub_simulate

from pac.io.drawings import DRAWING_FILE, RECORDS_FOLDER, blank
from pac.presets import new_profile

shots.simulate = stub_simulate


def main(modeling: Path, name: str) -> None:
    profile = new_profile()
    # The drawing's file read by model_profile, the profile's folder then holding its copy alone (no
    # drawing of PAC's: write_modeled_profile's model folder).
    with tempfile.TemporaryDirectory(dir=modeling, prefix=".by-code-") as scratch:
        drawn = Path(scratch) / DRAWING_FILE
        blank().save(drawn)
        spun = profile.replace(
            ground=DrawingFile(path=drawn),
            receivers=Receivers(
                positions_m=tuple(26.0 + 2.0 * i for i in range(24)), spacing_m=2.0
            ),
            shots=profile.shots.replace(positions_m=None, end_spacing_count=1),
            specfem2d=profile.specfem2d.replace(geometry="axisymmetric"),
        )
        write_modeled_profile(model_profile(spun, workers=1), modeling / name / RECORDS_FOLDER)


# Not in the processes the profile's runs start, which import this module again.
if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
