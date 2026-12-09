"""The Modelling page's bodies (PAC's Request: a field they do not know refused) and answers: a
drawing, as the page holds it and as it is made into its line; the drawings listed; a drawing as
the page draws it; and what the machine offers the making."""

from pathlib import Path
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from masw.models.request import Request
from masw.views import GridPicture
from sigpipe.algorithms.forward.waveform.fullwave.programs import Programs
from sigpipe.applications.line.modelling import LineDescription, shot_count
from sigpipe.objects.forward.wavelet import AnyWavelet
from sigpipe.objects.grounds.drawing import Shapes
from sigpipe.objects.model import Array

# A drawing's name, or a file's: a name of its folder's own (no separator; not hidden, nor `..`).
NAME_PATTERN = r"^[^/\\.][^/\\]*$"


class New(Request):
    """A new drawing: its `name`, and the file of DRAWINGS_DIR it begins from (`start`, relative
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


class ModellingRequest(Drawing):
    """A drawing's line made: the drawing as the page holds it, its SPECFEM2D runs `workers` at
    once (a core each)."""

    workers: int = Field(default=1, gt=0)


class WaveletToPlot(Request):
    """The `wavelet` to plot, a file's named relative to the drawing's folder."""

    wavelet: AnyWavelet


class DrawingsAndStarts(BaseModel):
    """The `drawings` of DRAWINGS_DIR (its folders that hold one) and its files a drawing begins
    from (`starts`: a line's, a grid's or a section's), by name."""

    model_config = ConfigDict(frozen=True)

    drawings: tuple[str, ...]
    starts: tuple[str, ...]


class Preview(BaseModel):
    """A drawing as the page draws it: its painted `grid` (views' drawn_grid_picture), each
    region's curve as drawn (`curves_m`: drawing.drawn_curve's points, x and depth (m), in the
    regions' order), its `surface_curve_m` and `water_table_curve_m` as drawn (None: none), its
    receivers' and shots' positions (m along the line) and what it leaves `empty`
    (drawing.empty_cells')."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    grid: GridPicture
    curves_m: tuple[Array, ...]
    surface_curve_m: Array | None
    water_table_curve_m: Array | None
    receiver_positions_m: tuple[float, ...]
    shot_positions_m: tuple[float, ...]
    empty: str | None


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
