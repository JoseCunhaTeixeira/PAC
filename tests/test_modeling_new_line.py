"""What a new drawing's line begins with (pac.presets.new_line: PAC's new_line.yaml), a description
sigpipe reads, as sigpipe writes one, of the values the README says: no receiver nor shot placed
yet. A line's file, every key
shown, is sigpipe's guide's (docs/specfem2d.md), which sigpipe's tests hold to the code."""

from pathlib import Path

from sigpipe.applications.line.modeling import (
    LineNoise,
    Recording,
    Shots,
    ShotSource,
    receiver_positions_m,
    shot_count,
    unplaced,
)
from sigpipe.objects.forward.modeling import Specfem2D
from sigpipe.objects.forward.wavelet import BandWavelet
from sigpipe.objects.grounds.drawing import DrawingFile
from sigpipe.objects.model import save_yaml

from pac import presets
from pac.io.drawings import DRAWING_FILE
from pac.presets import new_line

PRESET = Path(presets.__file__).parent / "new_line.yaml"


def test_a_new_line_is_on_its_drawing_with_the_presets_values() -> None:
    line = new_line()

    assert line.ground == DrawingFile(path=Path(DRAWING_FILE)) and line.quality_factor == 30.0
    assert line.receivers is None
    assert line.shots == Shots(positions_m=())
    assert line.record == Recording(
        duration_s=1.5, sampling_frequency_hz=1_000.0, quantity="displacement"
    )
    assert line.source == ShotSource(
        wavelet=BandWavelet(min_frequency_hz=4.0, max_frequency_hz=80.0)
    )
    assert line.noise == LineNoise(snr_db=20.0)
    assert line.specfem2d == Specfem2D(geometry="plane_strain", source_type="vertical")
    assert line.seed == 0


def test_a_new_line_places_no_receiver_nor_shot_yet() -> None:
    line = new_line()

    assert receiver_positions_m(line.receivers) == () and shot_count(line) == 0
    assert unplaced(line) == "Place the receivers first"


def test_the_preset_is_the_new_line_as_sigpipe_writes_a_description(tmp_path: Path) -> None:
    save_yaml(new_line(), tmp_path / "line.yaml")

    assert (tmp_path / "line.yaml").read_text(encoding="utf-8") == PRESET.read_text(
        encoding="utf-8"
    )
