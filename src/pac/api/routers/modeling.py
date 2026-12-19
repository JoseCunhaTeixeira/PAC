"""The Modeling app: grounds drawn over a line in MODELING_DIR, a folder a drawing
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
  201, its DrawingAndLine; 409 where MODELING_DIR holds its name already, or the records folder a
  field profile of its name (its records would be a profile of that name too);
- GET /modeling/drawings/{drawing}: the DrawingAndLine;
- DELETE /modeling/drawings/{drawing}: the drawing erased (pac.io.erasing) with what it made (its
  line's records and their waves) and the files it keeps, its runs kept in the processing folder:
  204; 409 while a job queued or running makes its line, computes its records or makes a shot's
  run again for its waves (works_on_drawing);
- POST /modeling/drawings/{drawing}/preview, /checks, /domain, /mesh and /save, the page's
  EditedDrawing (its receivers within the model; a drawing saved with some past it opens so,
  and none begins from its line): its Preview (of the view its `shown` asks, the soils' by
  default); its checks (the grid's, and the shot's mesh's); its shot's domain
  (views' ShotDomain: where the run's mesh lies, its absorbing layers and its half-space); its
  shot's mesh (views' MeshLines: its elements' edges, the C-PML's apart); saved, 204 (without a
  mesh while its line places no receiver or no shot). The checks, the domain and the mesh wait
  for the line's receivers and a shot: 422 until then (check_placed); the save, 409 while a job
  queued or running makes the drawing's line;
- POST /modeling/drawings/{drawing}/wavelet {wavelet}: a source's wavelet as the page plots it
  (views' WaveletPlot), a file's read in the drawing's folder;
- PUT /modeling/drawings/{drawing}/wavelet_file?name={its file's name}, the file as the body: the
  wavelet's file kept in the drawing's folder (drawings.keep_wavelet), the wavelet that names it
  (sigpipe's FileWavelet);
- GET /modeling/soils: each soil type by its name (sigpipe's soil_name) with its properties
  (sigpipe's SOILS), which the Ground panel offers and shows, and a soil of its own starts from;
- GET /modeling/wavelets: each kind of wavelet as the Source panel begins it (PAC's
  NEW_WAVELETS: its band PAC's, sigpipe requiring one).

A drawing's line is made by a job, POST /jobs/modeling (pac.api.routers.jobs): the page's
DrawingAndLine, its name and `workers` (ModelingRequest), saved, and its records made into its
folder. What the machine offers the making (SPECFEM2D's programs, its cores) is every page's: GET
/machine (pac.api.main).

The files a request names (the drawing's background, its line's ground's and wavelet's, a wavelet's
to plot) are read in the drawing's folder where their path is relative, and only inside
MODELING_DIR, as a start (pac.api.checks.inside): the page reaches PAC over the network. A body refused is 422,
pydantic's errors each at its field; a drawing, a start or a file refused (one outside
MODELING_DIR, an empty cell saved, a file sigpipe cannot read) 422 too, the reason its detail; a
drawing that is not there 404."""

import shutil
import uuid
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Body, HTTPException, Query
from sigpipe.algorithms.forward.waveform.fullwave.checks import (
    grid_check,
    line_cost_check,
    mesh_checks,
)
from sigpipe.algorithms.grounds.drawing.ground import drawn_ground
from sigpipe.algorithms.grounds.drawing.picture import (
    background_cells,
    background_ground,
    empty_cells,
    painted,
)
from sigpipe.applications.line.modeling import (
    located_in,
    receiver_positions_m,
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
from sigpipe.objects.grounds.petro_model import SOILS, soil_name

from pac.api.answers import PathName, answered
from pac.api.checks import (
    check_no_job,
    check_no_paco_job,
    check_placed,
    check_run,
    drawing_folder,
    edited_folder,
    inside,
    within_modeling_folder,
    works_on_drawing,
)
from pac.io.drawings import (
    DRAWING_FILE,
    STARTS,
    begin,
    from_run_section,
    keep_wavelet,
    line_places,
    save,
    shot_mesh_of,
)
from pac.io.erasing import erase_drawing
from pac.io.paths import MODELING_DIR
from pac.io.profiles import record_kinds
from pac.models.modeling import (
    NAME_PATTERN,
    DrawingAndLine,
    DrawingsAndStarts,
    EditedDrawing,
    MeshLines,
    New,
    Preview,
    ShotDomain,
    Shown,
    SoilChoice,
    WaveletPlot,
    WaveletToPlot,
    paintable,
    receivers_within,
)
from pac.presets import NEW_WAVELETS
from pac.views import (
    drawn_pictures,
    drawn_soils,
    mesh_lines,
    section_interfaces,
    shot_domains,
    wavelet_plot,
)

router = APIRouter(tags=["modeling"])


@router.get("/modeling/drawings")
def list_drawings() -> DrawingsAndStarts:
    """The drawings (the folders holding one) and the files a drawing begins from, by name; none
    hidden (a drawing being made, new_drawing's)."""
    entries = sorted(
        entry
        for entry in (MODELING_DIR.iterdir() if MODELING_DIR.is_dir() else ())
        if not entry.name.startswith(".")
    )
    return DrawingsAndStarts(
        drawings=tuple(entry.name for entry in entries if (entry / DRAWING_FILE).is_file()),
        starts=tuple(
            entry.name for entry in entries if entry.is_file() and entry.suffix.lower() in STARTS
        ),
    )


def _taken(name: str) -> HTTPException:
    """The 409 of a new drawing named `name` while the modeling folder holds that name."""
    return HTTPException(
        status_code=409, detail=f"{name!r} is in the modeling folder already. Choose another name."
    )


@router.post("/modeling/drawings", status_code=201)
def new_drawing(asked: New) -> DrawingAndLine:
    """A new drawing, blank, begun from a file of MODELING_DIR (none outside it) or over a run's
    inverted section (from_run_section; check_run's refusals: a run computed, or a job working on
    it), saved; never one named as a field profile (its records would be a profile of that name
    too). It is made aside, in a hidden folder beside the drawings (the files it names, relative
    to its folder, read the same), and renamed in whole: until then no folder holds its name, which
    a drawing made meanwhile under it takes (409)."""
    folder = MODELING_DIR / asked.name
    if folder.exists():
        raise _taken(asked.name)
    if record_kinds().get(asked.name) == "field":
        raise HTTPException(
            status_code=409,
            detail=(
                f"A field profile named {asked.name!r} exists in the records folder, and the "
                "drawing's records would take its name. Choose another name for the drawing."
            ),
        )
    start = None if asked.start is None else (MODELING_DIR / asked.start).resolve()
    if start is not None and not (within_modeling_folder(start) and start.is_file()):
        raise HTTPException(
            status_code=422,
            detail=(
                f"{asked.start} is not a file in the modeling folder. A drawing begins from a file "
                "in it."
            ),
        )
    section = asked.section
    if section is not None:
        check_run(section.folder)
    # Hidden, a mkdir's (as open as any folder made here, unlike a temporary folder).
    aside = MODELING_DIR / f".making-{uuid.uuid4().hex}"
    aside.mkdir(parents=True)
    try:
        if section is None:
            drawn, line = answered(lambda: begin(aside, start), refused_status=422)
        else:
            drawn, line = answered(
                lambda: from_run_section(
                    aside, section.folder, section.lateral_smoothing, section.density_kg_per_m3
                ),
                refused_status=422,
            )
        inside(aside, drawn.background, line.ground, line.source.wavelet)
        answered(lambda: paintable(drawn), refused_status=422)
        answered(lambda: receivers_within(drawn, line), refused_status=422)
        answered(lambda: save(aside, drawn, line, 0), refused_status=422)
        try:
            aside.rename(folder)
        except OSError as exc:
            raise _taken(asked.name) from exc
    except Exception:
        shutil.rmtree(aside, ignore_errors=True)
        raise
    return DrawingAndLine(drawing=drawn, line=line)


@router.get("/modeling/drawings/{drawing}")
def open_drawing(drawing: PathName) -> DrawingAndLine:
    folder = drawing_folder(drawing)
    drawn, line = answered(lambda: begin(folder, None), refused_status=422)
    answered(lambda: paintable(drawn), refused_status=422)
    return DrawingAndLine(drawing=drawn, line=line)


@router.delete("/modeling/drawings/{drawing}", status_code=204)
def delete_drawing(drawing: PathName) -> None:
    folder = drawing_folder(drawing)
    check_no_job(f"Drawing {drawing}", lambda job: works_on_drawing(job, drawing))
    check_no_paco_job(f"Drawing {drawing}", drawing)
    answered(lambda: erase_drawing(folder))


@router.post("/modeling/drawings/{drawing}/preview")
def preview_drawing(drawing: PathName, edited: EditedDrawing, shown: Shown = "soils") -> Preview:
    folder = edited_folder(drawing, edited)
    return answered(lambda: _preview(edited, folder, shown), refused_status=422)


@router.post("/modeling/drawings/{drawing}/checks")
def check_drawing(drawing: PathName, edited: EditedDrawing) -> list[Check]:
    folder = edited_folder(drawing, edited)
    check_placed(edited.line)
    return answered(lambda: _checks(edited, folder), refused_status=422)


@router.post("/modeling/drawings/{drawing}/domain")
def shot_domain(drawing: PathName, edited: EditedDrawing) -> ShotDomain:
    """The domain of the drawing's chosen shot."""
    folder = edited_folder(drawing, edited)
    check_placed(edited.line)
    return answered(lambda: _domain(edited, folder), refused_status=422)


@router.post("/modeling/drawings/{drawing}/mesh")
def shot_mesh_lines(drawing: PathName, edited: EditedDrawing) -> MeshLines:
    """The mesh of the drawing's chosen shot, as the section draws it."""
    folder = edited_folder(drawing, edited)
    check_placed(edited.line)
    return answered(lambda: _mesh(edited, folder), refused_status=422)


@router.post("/modeling/drawings/{drawing}/save", status_code=204)
def save_drawing(drawing: PathName, edited: EditedDrawing) -> None:
    folder = edited_folder(drawing, edited)
    # The line made of the drawing as it was asked, its page saying so.
    check_no_job(
        f"Drawing {drawing}", lambda job: job.kind == "modeling" and job.target == drawing, "save"
    )
    answered(lambda: save(folder, edited.drawing, edited.line, edited.shot), refused_status=422)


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
    """Each kind of wavelet as it begins when chosen: PAC's (NEW_WAVELETS; a file's is the file
    given)."""
    return list(NEW_WAVELETS)


def _preview(edited: EditedDrawing, folder: Path, shown: Shown) -> Preview:
    drawing, line = edited.drawing, edited.line
    cells = painted(drawing, background_cells(drawing, background_ground(drawing, folder)))
    soil_names, soil_colors = drawn_soils(drawing)
    shear, compressional, density = drawn_pictures(drawing, cells, shown)
    return Preview(
        **section_interfaces(drawing).model_dump(),
        soil_names=soil_names,
        soil_colors=soil_colors,
        shown=shown,
        shear_velocity_picture=shear,
        compressional_velocity_picture=compressional,
        density_picture=density,
        receiver_positions_m=receiver_positions_m(line.receivers),
        shot_positions_m=shot_positions_m(line),
        empty=empty_cells(drawing, cells),
    )


def _checks(edited: EditedDrawing, folder: Path) -> list[Check]:
    """The drawing's checks as the ground of its line (its files read in `folder` where their
    path is relative): its grid's (sigpipe's grid_check) and, where it holds, those of its chosen
    shot's mesh, run by the line's settings for its records (shot_mesh_of, mesh_checks), then what
    the line costs, in plane strain meshed either way (line_cost_check). ValueError where its cells
    cannot be painted (painted, background_cells) or the settings' meshing does not mesh the
    ground."""
    drawing, line = edited.drawing, located_in(edited.line, folder)
    grid = grid_check(
        drawing, painted(drawing, background_cells(drawing, background_ground(drawing, folder)))
    )
    if not grid.holds:
        return [grid]
    ground = drawn_ground(drawing, folder)
    mesh = shot_mesh_of(ground, line, edited.shot)
    wavelet, settings, record = line.source.wavelet, line.specfem2d, line.record
    sampling_frequency_hz, duration_s = record.sampling_frequency_hz, record.duration_s
    return [
        grid,
        *mesh_checks(
            mesh, wavelet, line.quality_factor, settings, sampling_frequency_hz, duration_s
        ),
        line_cost_check(
            mesh,
            ground,
            *line_places(line),
            wavelet,
            line.quality_factor,
            settings,
            sampling_frequency_hz,
            duration_s,
            edited.shot,
        ),
    ]


def _domain(edited: EditedDrawing, folder: Path) -> ShotDomain:
    line = located_in(edited.line, folder)
    return shot_domains(
        drawn_ground(edited.drawing, folder),
        *line_places(line),
        line.source.wavelet,
        line.specfem2d,
    )[edited.shot]


def _mesh(edited: EditedDrawing, folder: Path) -> MeshLines:
    """The chosen shot's mesh (shot_mesh_of's) along the line, where it lies."""
    line = located_in(edited.line, folder)
    mesh = shot_mesh_of(drawn_ground(edited.drawing, folder), line, edited.shot)
    return mesh_lines(mesh, shot_positions_m(line)[edited.shot], line.specfem2d.absorbing_boundary)
