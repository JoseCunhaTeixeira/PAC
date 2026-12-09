"""The Modeling page: grounds drawn over a line in MODELING_DIR, a folder a drawing
(pac.io.drawings), each begun blank or from one of its files. The page holds a drawing and its
edits; PAC has sigpipe sample every curve and paint the grid (so that the drawing is the ground),
pictures the grid (pac.views), checks (the grid's checks and the chosen shot's mesh's) and saves
the drawing, lays out its chosen shot's domain and plots its source's wavelet (pac.views), keeps
its wavelet's file, and makes the records of its line in a PAC job (pac.runners.modeling), a
synthetic profile in its folder that PAC's processing pages list, read and process as any
(pac.io.profiles).

Its routes:

- GET /modeling/drawings: the drawings and the files a drawing begins from (DrawingsAndStarts);
- POST /modeling/drawings {name, start}: a new drawing (New), blank or begun from `start`, saved:
  201, its Drawing; 409 where MODELING_DIR holds its name already, or the records folder a field
  profile of its name (its records would be a profile of that name too);
- GET /modeling/drawings/{drawing}: the Drawing;
- POST /modeling/drawings/{drawing}/preview, /checks, /domain and /save, the page's Drawing: its
  Preview; its checks (the grid's, and the shot's mesh's); its shot's domain (views' ShotDomain:
  where the run's mesh lies, its absorbing layers and its half-space); saved, 204;
- POST /modeling/drawings/{drawing}/wavelet {wavelet}: a source's wavelet as the page plots it
  (views' WaveletPlot), a file's read in the drawing's folder;
- PUT /modeling/drawings/{drawing}/wavelet_file?name={its file's name}, the file as the body: the
  wavelet's file kept in the drawing's folder (drawings.keep_wavelet), the wavelet that names it
  (sigpipe's FileWavelet);
- GET /modeling/soils: each soil type by its name (sigpipe's soil_name) with its properties
  (sigpipe's SOILS), which the Ground panel offers and shows, and a soil of its own starts from;
- GET /modeling/wavelets: each kind of wavelet as the Source panel begins it (sigpipe's
  defaults).

A drawing's line is made by a job, POST /jobs/modeling (pac.api.routers.jobs): the page's Drawing,
its name and `workers` (ModelingRequest), saved, and its records made into its folder. What the
machine offers the making (SPECFEM2D's programs, its cores) is every page's: GET /machine
(pac.api.main).

The files a request names (the drawing's background, its line's ground's and wavelet's, a wavelet's
to plot) are read in the drawing's folder where their path is relative, and only inside
MODELING_DIR, as a start (pac.api.checks.inside): the page reaches PAC over the network. A body refused is 422,
pydantic's errors each at its field; a drawing, a start or a file refused (one outside
MODELING_DIR, an empty cell saved, a file sigpipe cannot read) 422 too, the reason its detail; a
drawing that is not there 404."""

from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Body, HTTPException, Query

from pac.api.answers import PathName, answered
from pac.api.checks import drawing_folder, edited_folder, inside, within_modeling_folder
from pac.io.drawings import DRAWING_FILE, STARTS, begin, keep_wavelet, save
from pac.io.paths import MODELING_DIR
from pac.io.profiles import record_kinds
from pac.models.modeling import (
    NAME_PATTERN,
    Drawing,
    DrawingsAndStarts,
    New,
    Preview,
    ShotDomain,
    SoilChoice,
    WaveletPlot,
    WaveletToPlot,
)
from pac.views import drawn_curves, drawn_grid_picture, shot_domains, wavelet_plot
from sigpipe.algorithms.forward.waveform.fullwave.checks import grid_check, mesh_checks, shot_mesh
from sigpipe.algorithms.grounds.drawing import (
    background_cells,
    cells_grid,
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
from sigpipe.objects.forward.wavelet import (
    BandWavelet,
    FileWavelet,
    Klauder,
    Ormsby,
    Ricker,
    Sinusoid,
)
from sigpipe.objects.grounds.drawing import DrawnGround
from sigpipe.objects.grounds.petro_model import SOILS, soil_name

router = APIRouter(tags=["modeling"])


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
    if record_kinds().get(asked.name) == "field":
        raise HTTPException(
            status_code=409,
            detail=f"The records folder holds a field profile {asked.name!r}: a drawing's records "
            "are a profile named as the drawing. Name the drawing otherwise.",
        )
    start = None if asked.start is None else (MODELING_DIR / asked.start).resolve()
    if start is not None and not (within_modeling_folder(start) and start.is_file()):
        raise HTTPException(
            status_code=422,
            detail=f"{asked.start}: a drawing begins from a file of the modeling folder",
        )
    shapes, line = answered(lambda: begin(folder, start), refused_status=422)
    inside(folder, shapes.background, line.ground, line.source.wavelet)
    answered(lambda: save(folder, shapes, line, 0), refused_status=422)
    return Drawing(shapes=shapes, line=line)


@router.get("/modeling/drawings/{drawing}")
def open_drawing(drawing: PathName) -> Drawing:
    folder = drawing_folder(drawing)
    shapes, line = answered(lambda: begin(folder, None), refused_status=422)
    return Drawing(shapes=shapes, line=line)


@router.post("/modeling/drawings/{drawing}/preview")
def preview_drawing(drawing: PathName, edited: Drawing) -> Preview:
    folder = edited_folder(drawing, edited)
    return answered(lambda: _preview(edited, folder), refused_status=422)


@router.post("/modeling/drawings/{drawing}/checks")
def check_drawing(drawing: PathName, edited: Drawing) -> list[Check]:
    folder = edited_folder(drawing, edited)
    return answered(lambda: _checks(edited, folder), refused_status=422)


@router.post("/modeling/drawings/{drawing}/domain")
def shot_domain(drawing: PathName, edited: Drawing) -> ShotDomain:
    """The domain of the drawing's chosen shot."""
    folder = edited_folder(drawing, edited)
    return answered(lambda: _domain(edited, folder), refused_status=422)


@router.post("/modeling/drawings/{drawing}/save", status_code=204)
def save_drawing(drawing: PathName, edited: Drawing) -> None:
    folder = edited_folder(drawing, edited)
    answered(lambda: save(folder, edited.shapes, edited.line, edited.shot), refused_status=422)


@router.post("/modeling/drawings/{drawing}/wavelet")
def plot_wavelet(drawing: PathName, asked: WaveletToPlot) -> WaveletPlot:
    folder, wavelet = drawing_folder(drawing), asked.wavelet
    inside(folder, wavelet)
    if isinstance(wavelet, FileWavelet):  # read in the folder, as located_in reads a line's
        wavelet = wavelet.replace(path=folder / wavelet.path)
    return answered(lambda: wavelet_plot(wavelet), refused_status=422)


@router.put("/modeling/drawings/{drawing}/wavelet_file")
def keep_wavelet_file(
    drawing: PathName,
    name: Annotated[str, Query(pattern=NAME_PATTERN)],
    data: Annotated[bytes, Body(media_type="application/octet-stream")],
) -> FileWavelet:
    """The wavelet's file `name` (the request's body, sent as application/octet-stream) kept
    beside the drawing, once sigpipe reads it: the wavelet that names it."""
    folder = drawing_folder(drawing)
    return answered(lambda: keep_wavelet(folder, name, data), refused_status=422)


@router.get("/modeling/soils")
def get_soils() -> list[SoilChoice]:
    """Each soil type, in sigpipe's order, by its name and with its properties."""
    return [
        SoilChoice(type=soil, name=soil_name(soil), properties=properties)
        for soil, properties in SOILS.items()
    ]


@router.get("/modeling/wavelets")
def get_wavelets() -> list[BandWavelet | Ricker | Sinusoid | Ormsby | Klauder]:
    """Each kind of wavelet as it begins when chosen: sigpipe's defaults (a file's is the file
    given)."""
    return [BandWavelet(), Ricker(), Sinusoid(), Ormsby(), Klauder()]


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
