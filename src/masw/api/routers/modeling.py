"""The Modeling page: grounds drawn over a line in MODELING_DIR, a folder a drawing
(masw.io.drawings), each begun blank or from one of its files. The page holds a drawing and its
edits; PAC has sigpipe sample every curve and paint the grid (so that the drawing is the ground),
pictures the grid (masw.views), checks (the grid's checks and the chosen shot's mesh's) and saves
the drawing, lays out its chosen shot's domain and plots its source's wavelet (masw.views), keeps
its wavelet's file, and makes the records of its line in a PAC job (masw.runners.modeling), a
synthetic profile in its folder that PAC's processing pages list, read and process as any
(masw.io.profiles).

Its routes:

- GET /modeling/drawings: the drawings and the files a drawing begins from (DrawingsAndStarts);
- POST /modeling/drawings {name, start}: a new drawing (New), blank or begun from `start`, saved:
  201, its Drawing; 409 where MODELING_DIR holds its name already, or the records folder a field
  profile of its name (its records would be a profile of that name too);
- GET /modeling/drawings/{drawing}: the Drawing;
- POST /modeling/drawings/{drawing}/preview, /checks, /domain and /save, the page's Drawing: its
  Preview; its checks (the grid's, and the shot's mesh's); its shot's domain (views' ShotDomain:
  where the run's mesh lies, its absorbing layers and its half-space); saved, 204;
- POST /modeling/drawings/{drawing}/run, the page's Drawing and `workers` (ModelingRequest):
  saved, and its records made into its folder by a job: 202, the Job (GET /jobs/{id}, POST
  /jobs/{id}/stop);
- POST /modeling/drawings/{drawing}/wavelet {wavelet}: a source's wavelet as the page plots it
  (views' WaveletPlot), a file's read in the drawing's folder;
- PUT /modeling/drawings/{drawing}/wavelet_file?name={its file's name}, the file as the body: the
  wavelet's file kept in the drawing's folder (drawings.keep_wavelet), the wavelet that names it
  (sigpipe's FileWavelet);
- GET /modeling/machine: what the machine offers the making (Machine);
- GET /modeling/soils: each soil type's properties (sigpipe's SOILS), which the Ground panel shows
  and a soil of its own starts from.

The files a request names (the drawing's background, its line's ground's and wavelet's, a wavelet's
to plot) are read in the drawing's folder where their path is relative, and only inside
MODELING_DIR, as a start (_inside): the page reaches PAC over the network. A body refused is 422,
pydantic's errors each at its field; a drawing, a start or a file refused (one outside
MODELING_DIR, an empty cell saved, a file sigpipe cannot read) 422 too, the reason its detail; a
drawing that is not there 404."""

from collections.abc import Callable
from pathlib import Path
from typing import Annotated

import fastapi
from fastapi import APIRouter, HTTPException, Query, Request

from masw.api.jobs import Job, job_manager
from masw.io.drawings import DRAWING_FILE, STARTS, begin, keep_wavelet, save
from masw.io.paths import MODELING_DIR
from masw.io.profiles import records_by_profile
from masw.models.modeling import (
    NAME_PATTERN,
    Drawing,
    DrawingsAndStarts,
    Machine,
    ModelingRequest,
    New,
    Preview,
    WaveletToPlot,
)
from masw.runners.modeling import machine
from masw.views import ShotDomain, WaveletPlot, drawn_grid_picture, shot_domains, wavelet_plot
from sigpipe.algorithms.forward.waveform.fullwave.checks import grid_check, mesh_checks, shot_mesh
from sigpipe.algorithms.grounds.drawing import (
    background_cells,
    cells_grid,
    drawn_curve,
    drawn_ground,
    empty_cells,
    painted,
)
from sigpipe.applications.line.modeling import (
    located_in,
    receiver_depths_m,
    receiver_positions_m,
    shot_depths_m,
    shot_positions_m,
)
from sigpipe.objects.forward.checks import Check
from sigpipe.objects.forward.wavelet import FileWavelet
from sigpipe.objects.grounds.drawing import DrawingFile, DrawnGround, Shapes
from sigpipe.objects.grounds.ground import GridFile, SectionFile
from sigpipe.objects.grounds.petro_model import SOILS, SoilProperties, SoilType
from sigpipe.objects.model import Array, Model

router = APIRouter(tags=["modeling"])

# A drawing's name, or a file's, in a route's path: a name of its folder's own.
type PathName = Annotated[str, fastapi.Path(pattern=NAME_PATTERN)]


@router.get("/modeling/drawings")
def list_drawings() -> DrawingsAndStarts:
    """The drawings (the folders holding one) and the files a drawing begins from, by name."""
    entries = sorted(MODELING_DIR.iterdir()) if MODELING_DIR.is_dir() else []
    return DrawingsAndStarts(
        drawings=tuple(entry.name for entry in entries if (entry / DRAWING_FILE).is_file()),
        starts=tuple(
            entry.name for entry in entries if entry.is_file() and entry.suffix.lower() in STARTS
        ),
    )


@router.post("/modeling/drawings", status_code=201)
def new_drawing(asked: New) -> Drawing:
    """A new drawing, blank or begun from a file of MODELING_DIR (none outside it), saved; never
    one named as a field profile (its records would be a profile of that name too)."""
    folder = MODELING_DIR / asked.name
    if folder.exists():
        raise HTTPException(
            status_code=409, detail=f"{asked.name!r} is in the modeling folder already"
        )
    if records_by_profile().get(asked.name) == "field":
        raise HTTPException(
            status_code=409,
            detail=f"The records folder holds a field profile {asked.name!r}: a drawing's records "
            "are a profile named as the drawing. Name the drawing otherwise.",
        )
    start = None if asked.start is None else (MODELING_DIR / asked.start).resolve()
    if start is not None and not (_within_modeling_folder(start) and start.is_file()):
        raise HTTPException(
            status_code=422,
            detail=f"{asked.start}: a drawing begins from a file of the modeling folder",
        )
    shapes, line = refused(lambda: begin(folder, start))
    _inside(folder, shapes.background, line.ground, line.source.wavelet)
    refused(lambda: save(folder, shapes, line, 0))
    return Drawing(shapes=shapes, line=line)


@router.get("/modeling/drawings/{drawing}")
def open_drawing(drawing: PathName) -> Drawing:
    folder = _drawing_folder(drawing)
    shapes, line = refused(lambda: begin(folder, None))
    return Drawing(shapes=shapes, line=line)


@router.post("/modeling/drawings/{drawing}/preview")
def preview_drawing(drawing: PathName, edited: Drawing) -> Preview:
    folder = _edited_folder(drawing, edited)
    return refused(lambda: _preview(edited, folder))


@router.post("/modeling/drawings/{drawing}/checks")
def check_drawing(drawing: PathName, edited: Drawing) -> list[Check]:
    folder = _edited_folder(drawing, edited)
    return refused(lambda: _checks(edited, folder))


@router.post("/modeling/drawings/{drawing}/domain")
def shot_domain(drawing: PathName, edited: Drawing) -> ShotDomain:
    """The domain of the drawing's chosen shot."""
    folder = _edited_folder(drawing, edited)
    return refused(lambda: _domain(edited, folder))


@router.post("/modeling/drawings/{drawing}/save", status_code=204)
def save_drawing(drawing: PathName, edited: Drawing) -> None:
    folder = _edited_folder(drawing, edited)
    refused(lambda: save(folder, edited.shapes, edited.line, edited.shot))


@router.post("/modeling/drawings/{drawing}/run", status_code=202)
def make_line(drawing: PathName, request: ModelingRequest) -> Job:
    """The drawing saved, and its records made into its folder by a job, queued behind PAC's
    other jobs."""
    folder = _edited_folder(drawing, request)
    refused(lambda: save(folder, request.shapes, request.line, request.shot))
    return job_manager.submit_modeling(drawing, request.workers)


@router.post("/modeling/drawings/{drawing}/wavelet")
def plot_wavelet(drawing: PathName, asked: WaveletToPlot) -> WaveletPlot:
    folder, wavelet = _drawing_folder(drawing), asked.wavelet
    _inside(folder, wavelet)
    if isinstance(wavelet, FileWavelet):  # read in the folder, as located_in reads a line's
        wavelet = wavelet.replace(path=folder / wavelet.path)
    return refused(lambda: wavelet_plot(wavelet))


@router.put("/modeling/drawings/{drawing}/wavelet_file")
async def keep_wavelet_file(
    drawing: PathName, name: Annotated[str, Query(pattern=NAME_PATTERN)], request: Request
) -> FileWavelet:
    """The wavelet's file `name` (the request's body) kept beside the drawing, once sigpipe reads
    it: the wavelet that names it."""
    folder, data = _drawing_folder(drawing), await request.body()
    return refused(lambda: keep_wavelet(folder, name, data))


@router.get("/modeling/machine")
def get_machine() -> Machine:
    return machine()


@router.get("/modeling/soils")
def get_soils() -> dict[SoilType, SoilProperties]:
    return SOILS


def refused[T](do: Callable[[], T]) -> T:
    """`do()`, a drawing, a line or a file refused (a ValueError, an OSError) as a 422 saying
    why."""
    try:
        return do()
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _drawing_folder(drawing: str) -> Path:
    """The folder of drawing `drawing`; 404 where MODELING_DIR holds no such drawing."""
    folder = MODELING_DIR / drawing
    if not (folder / DRAWING_FILE).is_file():
        raise HTTPException(status_code=404, detail=f"No drawing {drawing!r}")
    return folder


def _edited_folder(drawing: str, edited: Drawing) -> Path:
    """The folder of drawing `drawing` (_drawing_folder), `edited` (the page's drawing) naming
    files inside MODELING_DIR alone (_inside)."""
    folder = _drawing_folder(drawing)
    _inside(folder, edited.shapes.background, edited.line.ground, edited.line.source.wavelet)
    return folder


def _inside(folder: Path, *named: Model | None) -> None:
    """422 where one of `named` (what a request gives: a drawing's background, a line's ground,
    a wavelet) names a file (a ground's, a drawing's or a wavelet's) whose path, read in `folder`
    where it is relative, lies outside MODELING_DIR: the page reads and writes the modeling
    folder's files alone, as it reaches PAC over the network."""
    for file in named:
        if isinstance(file, GridFile | SectionFile | DrawingFile | FileWavelet) and not (
            _within_modeling_folder(folder / file.path)
        ):
            raise HTTPException(
                status_code=422,
                detail=f"{file.path}: a drawing names files of the modeling folder alone",
            )


def _within_modeling_folder(path: Path) -> bool:
    """Whether `path` lies inside MODELING_DIR, its links followed."""
    return path.resolve().is_relative_to(MODELING_DIR.resolve())


def drawn_curves(shapes: Shapes) -> tuple[tuple[Array, ...], Array | None, Array | None]:
    """The curves of the drawing `shapes` as drawn (sigpipe's drawn_curve): each region's, in the
    regions' order, its surface's and its water table's (None: none)."""
    return (
        tuple(drawn_curve(region, shapes) for region in shapes.regions),
        None if shapes.surface is None else drawn_curve(shapes.surface, shapes),
        None if shapes.water_table is None else drawn_curve(shapes.water_table, shapes),
    )


def _preview(drawing: Drawing, folder: Path) -> Preview:
    shapes, line = drawing.shapes, drawing.line
    cells = painted(shapes, background_cells(shapes, folder))
    curves_m, surface_curve_m, water_table_curve_m = drawn_curves(shapes)
    return Preview(
        grid=drawn_grid_picture(shapes, cells),
        curves_m=curves_m,
        surface_curve_m=surface_curve_m,
        water_table_curve_m=water_table_curve_m,
        receiver_positions_m=receiver_positions_m(line.receivers),
        shot_positions_m=shot_positions_m(line),
        empty=empty_cells(shapes, cells),
    )


def _checks(drawing: Drawing, folder: Path) -> list[Check]:
    """The drawing's checks as the ground of its line (its files read in `folder` where their
    path is relative): its grid's (sigpipe's grid_check) and, where it holds, those of its chosen
    shot's mesh, run by the line's settings for its records (shot_mesh, mesh_checks). ValueError
    where its cells cannot be painted (painted, background_cells)."""
    shapes, line = drawing.shapes, located_in(drawing.line, folder)
    cells = painted(shapes, background_cells(shapes, folder))
    grid = grid_check(shapes, cells)
    if not grid.holds:
        return [grid]
    wavelet, settings, record = line.source.wavelet, line.specfem2d, line.record
    mesh = shot_mesh(
        DrawnGround(shapes=shapes, grid=cells_grid(shapes, cells)),
        shot_positions_m(line),
        shot_depths_m(line),
        receiver_positions_m(line.receivers),
        receiver_depths_m(line.receivers),
        wavelet,
        settings,
        drawing.shot,
    )
    return [
        grid,
        *mesh_checks(mesh, wavelet, settings, record.sampling_frequency_hz, record.duration_s),
    ]


def _domain(drawing: Drawing, folder: Path) -> ShotDomain:
    line = located_in(drawing.line, folder)
    return shot_domains(
        drawn_ground(drawing.shapes, folder),
        shot_positions_m(line),
        shot_depths_m(line),
        receiver_positions_m(line.receivers),
        receiver_depths_m(line.receivers),
        line.source.wavelet,
        line.specfem2d,
    )[drawing.shot]
