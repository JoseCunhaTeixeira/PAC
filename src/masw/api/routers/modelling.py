"""The Modelling page: grounds drawn over a line in DRAWINGS_DIR, a folder a drawing
(masw.io.drawings), each begun blank or from one of its files. The page holds a drawing and its
edits; PAC has sigpipe sample every curve and paint the grid (so that the drawing is the ground),
pictures the grid (masw.views), checks (the grid's checks and the chosen shot's mesh's) and saves
the drawing, lays out its chosen shot's domain and plots its source's wavelet (masw.views), keeps
its wavelet's file, and makes its line into a profile of the input folder in a PAC job
(masw.runners.modelling), whose records PAC's gather route shows.

Its routes:

- GET /modelling/drawings: the drawings and the files a drawing begins from (DrawingsAndStarts);
- POST /modelling/drawings {name, start}: a new drawing (New), blank or begun from `start`, saved:
  201, its Drawing; 409 where DRAWINGS_DIR holds its name already, or the input folder a profile
  of its name that no drawing made;
- GET /modelling/drawings/{drawing}: the Drawing;
- POST /modelling/drawings/{drawing}/preview, /checks, /domain and /save, the page's Drawing: its
  Preview; its checks (the grid's, and the shot's mesh's); its shot's domain (views' ShotDomain:
  where the run's mesh lies, its absorbing layers and its half-space); saved, 204;
- POST /modelling/drawings/{drawing}/run, the page's Drawing and `workers` (ModellingRequest):
  saved, and its line made into the input folder by a job: 202, the Job (GET /jobs/{id}, POST
  /jobs/{id}/stop); 409 where the input folder holds a profile of its name that no drawing made;
- POST /modelling/drawings/{drawing}/wavelet {wavelet}: a source's wavelet as the page plots it
  (views' WaveletPlot), a file's read in the drawing's folder;
- PUT /modelling/drawings/{drawing}/wavelet_file?name={its file's name}, the file as the body: the
  wavelet's file kept in the drawing's folder (drawings.keep_wavelet), the wavelet that names it
  (sigpipe's FileWavelet);
- GET /modelling/machine: what the machine offers the making (Machine);
- GET /modelling/soils: each soil type's properties (sigpipe's SOILS), which the Ground panel shows
  and a soil of its own starts from.

The files a request names (the drawing's background, its line's ground's and wavelet's, a wavelet's
to plot) are read in the drawing's folder where their path is relative, and only inside
DRAWINGS_DIR, as a start (_inside): the page reaches PAC over the network. A body refused is 422,
pydantic's errors each at its field; a drawing, a start or a file refused (one outside
DRAWINGS_DIR, an empty cell saved, a file sigpipe cannot read) 422 too, the reason its detail; a
drawing that is not there 404."""

from collections.abc import Callable
from pathlib import Path
from typing import Annotated

import fastapi
from fastapi import APIRouter, HTTPException, Query, Request

from masw.api.jobs import Job, job_manager
from masw.io.drawings import DRAWING_FILE, STARTS, begin, keep_wavelet, save
from masw.io.paths import DRAWINGS_DIR
from masw.models.modelling import (
    NAME_PATTERN,
    Drawing,
    DrawingsAndStarts,
    Machine,
    ModellingRequest,
    New,
    Preview,
    WaveletToPlot,
)
from masw.runners.modelling import ProfileTaken, check_replaceable, machine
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
from sigpipe.applications.line.modelling import (
    located_in,
    receiver_depths_m,
    receiver_positions_m,
    shot_depths_m,
    shot_positions_m,
)
from sigpipe.objects.forward.checks import Check
from sigpipe.objects.forward.wavelet import FileWavelet
from sigpipe.objects.grounds.drawing import DrawingFile, DrawnGround
from sigpipe.objects.grounds.ground import GridFile, SectionFile
from sigpipe.objects.grounds.petro_model import SOILS, SoilProperties, SoilType
from sigpipe.objects.model import Model

router = APIRouter(tags=["modelling"])

# A drawing's name in a route's path.
type DrawingName = Annotated[str, fastapi.Path(pattern=NAME_PATTERN)]


@router.get("/modelling/drawings")
def list_drawings() -> DrawingsAndStarts:
    """The drawings (the folders holding one) and the files a drawing begins from, by name."""
    entries = sorted(DRAWINGS_DIR.iterdir()) if DRAWINGS_DIR.is_dir() else []
    return DrawingsAndStarts(
        drawings=tuple(entry.name for entry in entries if (entry / DRAWING_FILE).is_file()),
        starts=tuple(
            entry.name for entry in entries if entry.is_file() and entry.suffix.lower() in STARTS
        ),
    )


@router.post("/modelling/drawings", status_code=201)
def new_drawing(asked: New) -> Drawing:
    """A new drawing, blank or begun from a file of DRAWINGS_DIR (none outside it), saved; never
    one named as a profile of the user's (its line would not be made)."""
    folder = DRAWINGS_DIR / asked.name
    if folder.exists():
        raise HTTPException(
            status_code=409, detail=f"{asked.name!r} is in the drawings' folder already"
        )
    _replaceable(asked.name)
    start = None if asked.start is None else (DRAWINGS_DIR / asked.start).resolve()
    if start is not None and not (_within_drawings(start) and start.is_file()):
        raise HTTPException(
            status_code=422,
            detail=f"{asked.start}: a drawing begins from a file of the drawings' folder",
        )
    shapes, line = _refused(lambda: begin(folder, start))
    _inside(folder, shapes.background, line.ground, line.source.wavelet)
    _refused(lambda: save(folder, shapes, line, 0))
    return Drawing(shapes=shapes, line=line)


@router.get("/modelling/drawings/{drawing}")
def open_drawing(drawing: DrawingName) -> Drawing:
    folder = _drawing_folder(drawing)
    shapes, line = _refused(lambda: begin(folder, None))
    return Drawing(shapes=shapes, line=line)


@router.post("/modelling/drawings/{drawing}/preview")
def preview_drawing(drawing: DrawingName, edited: Drawing) -> Preview:
    folder = _edited_folder(drawing, edited)
    return _refused(lambda: _preview(edited, folder))


@router.post("/modelling/drawings/{drawing}/checks")
def check_drawing(drawing: DrawingName, edited: Drawing) -> list[Check]:
    folder = _edited_folder(drawing, edited)
    return _refused(lambda: _checks(edited, folder))


@router.post("/modelling/drawings/{drawing}/domain")
def shot_domain(drawing: DrawingName, edited: Drawing) -> ShotDomain:
    """The domain of the drawing's chosen shot."""
    folder = _edited_folder(drawing, edited)
    return _refused(lambda: _domain(edited, folder))


@router.post("/modelling/drawings/{drawing}/save", status_code=204)
def save_drawing(drawing: DrawingName, edited: Drawing) -> None:
    folder = _edited_folder(drawing, edited)
    _refused(lambda: save(folder, edited.shapes, edited.line, edited.shot))


@router.post("/modelling/drawings/{drawing}/run", status_code=202)
def make_line(drawing: DrawingName, request: ModellingRequest) -> Job:
    """The drawing saved, and its line made into the input folder by a job, queued behind PAC's
    other jobs: refused (409) where the input folder holds a profile of its name that no drawing
    made, which it never replaces."""
    folder = _edited_folder(drawing, request)
    _replaceable(drawing)
    _refused(lambda: save(folder, request.shapes, request.line, request.shot))
    return job_manager.submit_modelling(drawing, request.workers)


@router.post("/modelling/drawings/{drawing}/wavelet")
def plot_wavelet(drawing: DrawingName, asked: WaveletToPlot) -> WaveletPlot:
    folder, wavelet = _drawing_folder(drawing), asked.wavelet
    _inside(folder, wavelet)
    if isinstance(wavelet, FileWavelet):  # read in the folder, as located_in reads a line's
        wavelet = wavelet.replace(path=folder / wavelet.path)
    return _refused(lambda: wavelet_plot(wavelet))


@router.put("/modelling/drawings/{drawing}/wavelet_file")
async def keep_wavelet_file(
    drawing: DrawingName, name: Annotated[str, Query(pattern=NAME_PATTERN)], request: Request
) -> FileWavelet:
    """The wavelet's file `name` (the request's body) kept beside the drawing, once sigpipe reads
    it: the wavelet that names it."""
    folder, data = _drawing_folder(drawing), await request.body()
    return _refused(lambda: keep_wavelet(folder, name, data))


@router.get("/modelling/machine")
def get_machine() -> Machine:
    return machine()


@router.get("/modelling/soils")
def get_soils() -> dict[SoilType, SoilProperties]:
    return SOILS


def _refused[T](do: Callable[[], T]) -> T:
    """`do()`, a drawing, a line or a file refused (a ValueError, an OSError) as a 422 saying
    why."""
    try:
        return do()
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _drawing_folder(drawing: str) -> Path:
    """The folder of drawing `drawing`; 404 where DRAWINGS_DIR holds no such drawing."""
    folder = DRAWINGS_DIR / drawing
    if not (folder / DRAWING_FILE).is_file():
        raise HTTPException(status_code=404, detail=f"No drawing {drawing!r}")
    return folder


def _edited_folder(drawing: str, edited: Drawing) -> Path:
    """The folder of drawing `drawing` (_drawing_folder), `edited` (the page's drawing) naming
    files inside DRAWINGS_DIR alone (_inside)."""
    folder = _drawing_folder(drawing)
    _inside(folder, edited.shapes.background, edited.line.ground, edited.line.source.wavelet)
    return folder


def _inside(folder: Path, *named: Model | None) -> None:
    """422 where one of `named` (what a request gives: a drawing's background, a line's ground,
    a wavelet) names a file (a ground's, a drawing's or a wavelet's) whose path, read in `folder`
    where it is relative, lies outside DRAWINGS_DIR: the page reads and writes the drawings'
    folder's files alone, as it reaches PAC over the network."""
    for file in named:
        if isinstance(file, GridFile | SectionFile | DrawingFile | FileWavelet) and not (
            _within_drawings(folder / file.path)
        ):
            raise HTTPException(
                status_code=422,
                detail=f"{file.path}: a drawing names files of the drawings' folder alone",
            )


def _within_drawings(path: Path) -> bool:
    """Whether `path` lies inside DRAWINGS_DIR, its links followed."""
    return path.resolve().is_relative_to(DRAWINGS_DIR.resolve())


def _replaceable(drawing: str) -> None:
    """409 where the input folder holds a profile named `drawing` that no drawing made
    (check_replaceable's ProfileTaken), which a drawing's line never replaces."""
    try:
        check_replaceable(drawing)
    except ProfileTaken as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


def _preview(drawing: Drawing, folder: Path) -> Preview:
    shapes, line = drawing.shapes, drawing.line
    cells = painted(shapes, background_cells(shapes, folder))
    return Preview(
        grid=drawn_grid_picture(shapes, cells),
        curves_m=tuple(drawn_curve(region, shapes) for region in shapes.regions),
        surface_curve_m=None if shapes.surface is None else drawn_curve(shapes.surface, shapes),
        water_table_curve_m=(
            None if shapes.water_table is None else drawn_curve(shapes.water_table, shapes)
        ),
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
