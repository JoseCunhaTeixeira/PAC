"""The Modeling app's bodies (PAC's Request: a field they do not know refused) and answers. The
Computing page's: a drawing, as the page holds it and as it is made into its line; the drawings
listed; a drawing as the page draws it; and what the machine offers the making. The Visualization
page's: a made line's model, and a shot's waves watched, without their frames and a frame."""

from pathlib import Path
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from masw.models.request import Request
from masw.views import CompressionalVelocityPicture, DensityPicture, ShearVelocityPicture
from sigpipe.algorithms.forward.waveform.fullwave.programs import Programs
from sigpipe.applications.line.modeling import LineDescription, shot_count
from sigpipe.objects.forward.wavelet import AnyWavelet
from sigpipe.objects.grounds.drawing import Shapes
from sigpipe.objects.model import Array, Float32Array, Float64Array

# A drawing's name, or a file's: a name of its folder's own (no separator; not hidden, nor `..`).
NAME_PATTERN = r"^[^/\\.][^/\\]*$"


class New(Request):
    """A new drawing: its `name`, and the file of MODELING_DIR it begins from (`start`, relative
    to it; None: blank)."""

    name: Annotated[str, StringConstraints(pattern=NAME_PATTERN)]
    start: Path | None = None


class Drawing(Request):
    """A drawing as the page holds it: its `shapes` and its `line` (sigpipe's LineDescription),
    and the `shot` (from 0) whose domain the section draws and whose mesh the checks and the save
    make."""

    shapes: Shapes
    line: LineDescription
    shot: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _a_shot(self) -> Self:
        if not self.shot < (count := shot_count(self.line)):
            raise ValueError(
                f"shot must be one of the line's {count} shots (from 0), got {self.shot}"
            )
        return self


class ModelingRequest(Drawing):
    """A drawing's line made: the drawing as the page holds it, its SPECFEM2D runs `workers` at
    once (a core each)."""

    workers: int = Field(default=1, gt=0)


class WaveletToPlot(Request):
    """The `wavelet` to plot, a file's named relative to the drawing's folder."""

    wavelet: AnyWavelet


class DrawingsAndStarts(BaseModel):
    """The `drawings` of MODELING_DIR (its folders that hold one) and its files a drawing begins
    from (`starts`: a line's, a grid's or a section's), by name."""

    model_config = ConfigDict(frozen=True)

    drawings: tuple[str, ...]
    starts: tuple[str, ...]


class DrawnSection(BaseModel):
    """What a page draws of a drawn section: each region's curve as drawn (`curves_m`:
    drawing.drawn_curve's points, x and depth (m), in the regions' order), its `surface_curve_m`
    and `water_table_curve_m` as drawn (None: none), and its receivers' and shots' positions (m
    along the line)."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    curves_m: tuple[Array, ...]
    surface_curve_m: Array | None
    water_table_curve_m: Array | None
    receiver_positions_m: tuple[float, ...]
    shot_positions_m: tuple[float, ...]


class Preview(DrawnSection):
    """A drawing as the Computing page draws it: its painted `grid` (views' drawn_grid_picture) and
    what it leaves `empty` (drawing.empty_cells')."""

    grid: ShearVelocityPicture
    empty: str | None


class LineModel(DrawnSection):
    """A made line's model as the Visualization page draws it, from the line's own files (its
    records' folder, as sigpipe's read_line_files and described_ground read it): its drawing
    (`shapes`: its regions, each its material, a soil drawing's soils among them as the Computing
    page names them, its surface and its water table); each region's soil as sigpipe names it
    (`soil_names`: soil_name's, in the regions' order; None for a region of no soil) and their
    legend (`soil_colors`: sigpipe's soil_colors of those names, each soil's colour, in the
    legend's order); the grid it paints, a picture a property (views' ground_pictures:
    `shear_velocity_picture`, `compressional_velocity_picture` and `density_picture`, None where
    it holds no densities); its receivers' and shots' depths (m below the surface where each
    stands), in the order of their positions; and the record each shot made (`shot_records`, its
    file's name, in the shots' order)."""

    shapes: Shapes
    soil_names: tuple[str | None, ...]
    soil_colors: dict[str, str]
    shear_velocity_picture: ShearVelocityPicture
    compressional_velocity_picture: CompressionalVelocityPicture
    density_picture: DensityPicture | None
    receiver_depths_m: tuple[float, ...]
    shot_depths_m: tuple[float, ...]
    shot_records: tuple[str, ...]


class WavefieldAxes(BaseModel):
    """A shot's waves watched, as the page plays them (views' wavefield_view), without their
    frames: its grid's `positions_m` (its columns, m along the line, increasing) and
    `elevations_m` (its rows, m, from the top down), and its frames' `times_s` (s in the shot's
    record) and `frame_count`."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    positions_m: Float64Array
    elevations_m: Float64Array
    times_s: Float64Array
    frame_count: int


class WavefieldFrame(BaseModel):
    """A frame of a shot's waves watched: its `time_s` (s in the shot's record) and the ground's
    motion on the view's grid, `vertical_amplitudes` (downward positive) and
    `horizontal_amplitudes` (toward the line's increasing positions), each (rows, columns), scaled
    as the view is (its clip level 1, its louder points beyond), null above the surface."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    time_s: float
    vertical_amplitudes: Float32Array
    horizontal_amplitudes: Float32Array


class Machine(BaseModel):
    """What this machine offers a line's making: its `cores`; SPECFEM2D's programs as sigpipe
    finds them (`specfem2d`, sigpipe's Programs: where, their release and commit, whether built
    for NVIDIA's GPUs; None: not found); and sigpipe's word on them (`specfem2d_check`: where
    they are, their release, for the CPU or the GPU; where they are not found, how to install
    them)."""

    model_config = ConfigDict(frozen=True)

    cores: int
    specfem2d: Programs | None
    specfem2d_check: str
