"""What a new drawing's line begins with (pac.presets.new_line: PAC's new_line.yaml), a description
sigpipe reads, as sigpipe writes one; and the README's line file, which sigpipe reads too, showing
every key a new line's file holds."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml

from pac import presets
from pac.io.drawings import DRAWING_FILE
from pac.presets import new_line
from sigpipe.applications.line.modeling import (
    ColumnGround,
    LineDescription,
    LineNoise,
    Receivers,
    Recording,
    Shots,
    ShotSource,
    read_description,
    receiver_positions_m,
    shot_count,
)
from sigpipe.objects.forward.modeling import Specfem2D
from sigpipe.objects.forward.wavelet import BandWavelet
from sigpipe.objects.grounds.drawing import DrawingFile
from sigpipe.objects.model import save_yaml

from .modeling import layered

PRESET = Path(presets.__file__).parent / "new_line.yaml"
README = Path(__file__).parents[1] / "README.md"
# The README's line file: the first YAML block of its Modeling section.
README_LINE_FILE = (
    README.read_text(encoding="utf-8")
    .split("\n## Modeling\n")[1]
    .split("```yaml\n")[1]
    .split("```")[0]
)


def test_a_new_line_is_on_its_drawing_with_the_presets_values() -> None:
    line = new_line()

    assert line.ground == DrawingFile(path=Path(DRAWING_FILE)) and line.quality_factor == 30.0
    assert line.receivers == Receivers(count=24, spacing_m=2.0)
    assert line.shots == Shots()
    assert line.record == Recording(
        duration_s=1.5, sampling_frequency_hz=1_000.0, quantity="displacement"
    )
    assert line.source == ShotSource(
        wavelet=BandWavelet(min_frequency_hz=4.0, max_frequency_hz=80.0)
    )
    assert line.noise == LineNoise(snr_db=20.0)
    assert line.specfem2d == Specfem2D(geometry="plane_strain", source_type="vertical")
    assert line.seed == 0


def test_a_new_line_has_24_receivers_and_the_two_end_shots() -> None:
    line = new_line()

    assert receiver_positions_m(line.receivers) == tuple(2.0 * i for i in range(24))
    assert shot_count(line) == 2


def test_the_preset_is_the_new_line_as_sigpipe_writes_a_description(tmp_path: Path) -> None:
    save_yaml(new_line(), tmp_path / "line.yaml")

    assert (tmp_path / "line.yaml").read_text(encoding="utf-8") == PRESET.read_text(
        encoding="utf-8"
    )


def test_the_readmes_line_file_is_a_description_sigpipe_reads(tmp_path: Path) -> None:
    # The README's file: a column ground, an active line of the preset's quality factor,
    # receivers, shots, record, source, noise and settings, every other key at the value shown.
    (tmp_path / "line.yaml").write_text(README_LINE_FILE, encoding="utf-8")

    description = read_description(tmp_path / "line.yaml")

    column = layered(
        thicknesses_m=(2.0, 3.5, 1_000.0),
        shear_velocities_m_per_s=(150.0, 250.0, 450.0),
        compressional_velocities_m_per_s=(300.0, 500.0, 900.0),
        densities_kg_per_m3=(1_800.0, 1_900.0, 2_000.0),
    )
    assert description == new_line().replace(ground=ColumnGround(column=column))
    assert isinstance(description, LineDescription)


def _keys(mapping: dict[str, Any], at: tuple[str, ...] = ()) -> Iterator[tuple[str, ...]]:
    """The path of each key of `mapping` and of the mappings it holds."""
    for key, value in mapping.items():
        yield (*at, key)
        if isinstance(value, dict):  # a YAML mapping's keys are its text
            yield from _keys(value, (*at, key))  # pyright: ignore[reportUnknownArgumentType]


def test_the_readmes_line_file_shows_every_key_of_a_new_lines_file(tmp_path: Path) -> None:
    # Its ground its own (a column; a new line's is the drawing), each other key as a new line's
    # file writes it.
    save_yaml(new_line(), tmp_path / "line.yaml")
    written = yaml.safe_load((tmp_path / "line.yaml").read_text(encoding="utf-8"))

    shown = set(_keys(yaml.safe_load(README_LINE_FILE)))

    assert {key for key in _keys(written) if key[0] != "ground"} <= shown
