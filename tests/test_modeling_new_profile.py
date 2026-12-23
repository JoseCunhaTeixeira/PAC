"""What a new drawing's profile begins with (pac.presets.new_profile: PAC's new_profile.yaml), a
description sigpipe reads, as sigpipe writes one, of the values docs/development.md says: no
receiver nor shot placed yet. A profile's file, every key shown, is sigpipe's guide's
(docs/specfem2d.md), which sigpipe's tests hold to the code."""

from pathlib import Path

from sigpipe.applications.profile.modeling import (
    ProfileNoise,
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
from pac.presets import new_profile

PRESET = Path(presets.__file__).parent / "new_profile.yaml"


def test_a_new_profile_is_on_its_drawing_with_the_presets_values() -> None:
    profile = new_profile()

    assert profile.ground == DrawingFile(path=Path(DRAWING_FILE)) and profile.quality_factor == 30.0
    assert profile.receivers is None
    assert profile.shots == Shots(positions_m=())
    assert profile.record == Recording(
        duration_s=1.5, sampling_frequency_hz=1_000.0, quantity="displacement"
    )
    assert profile.source == ShotSource(
        wavelet=BandWavelet(min_frequency_hz=4.0, max_frequency_hz=80.0)
    )
    assert profile.noise == ProfileNoise(snr_db=20.0)
    assert profile.specfem2d == Specfem2D(geometry="plane_strain", source_type="vertical")
    assert profile.seed == 0


def test_a_new_profile_places_no_receiver_nor_shot_yet() -> None:
    profile = new_profile()

    assert receiver_positions_m(profile.receivers) == () and shot_count(profile) == 0
    assert unplaced(profile) == "Place the receivers first"


def test_the_preset_is_the_new_profile_as_sigpipe_writes_a_description(tmp_path: Path) -> None:
    save_yaml(new_profile(), tmp_path / "profile.yaml")

    assert (tmp_path / "profile.yaml").read_text(encoding="utf-8") == PRESET.read_text(
        encoding="utf-8"
    )
