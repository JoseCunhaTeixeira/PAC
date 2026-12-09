"""The Modeling app's Visualization page: the lines made of the drawings (a drawing's records,
made by its job into its RECORDS_FOLDER, sigpipe's write_line's folder: the synthetic profiles of
GET /profiles), each shown from its own files alone (sigpipe's read_line_files and
described_ground), never from its drawing as it is edited since; and a shot's waves, watched on
demand.

Its routes, `{line}` a drawing's name and `{shot}` a record's file name (as GET
/gather/{folder}/{file} takes it):

- GET /modeling/lines/{line}/model: the line's model (LineModel): its drawing, its soils as
  sigpipe names and colours them, the grid it paints pictured (its shear and compressional
  velocities and densities), its curves as drawn, its receivers' and shots' positions and depths;
- GET /modeling/lines/{line}/meshes: its SPECFEM2D runs' meshes, by name (write_line's: shot<n>,
  all_shots, shots_<depth>_m_down), as a person counts them (_counted);
- GET /modeling/lines/{line}/meshes/{file}: a mesh's picture (<name>.png) or Gmsh's file
  (<name>.msh, an attachment), as written;
- POST /modeling/lines/{line}/wavefields/{shot}: Watch: 202, the Job (kind wavefield, its target
  <line>/<shot>; GET /jobs/{id}, POST /jobs/{id}/stop): the shot's waves made by a SPECFEM2D run
  of their own (pac.runners.modeling.run_wavefield), queued behind PAC's other jobs, a shot
  watched before watched again;
- GET /modeling/lines/{line}/wavefields: the shots watched, by their records' names, in the
  shots' order;
- GET /modeling/lines/{line}/wavefields/{shot}: the shot's waves without their frames
  (WavefieldAxes);
- GET /modeling/lines/{line}/wavefields/{shot}/frames/{frame}: one of their frames, from 0
  (WavefieldFrame): the whole view is too much for one answer.

A line, a shot, a mesh, a shot's waves or a frame that is not there: 404; a name that is not one
of its folder's own: 422. Every file a request names is read inside its line's drawing's folder;
a line's files that do not read: 422, the reason its detail."""

import re
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from pac.api.jobs import job_manager
from pac.api.routers.modeling import PathName, drawn_curves, refused
from pac.io.drawings import RECORDS_FOLDER, shot_index, view_file
from pac.io.paths import MODELING_DIR
from pac.models.jobs import Job
from pac.models.modeling import LineModel, WavefieldAxes, WavefieldFrame
from pac.views import ground_pictures
from sigpipe.applications.line.modeling import (
    DESCRIPTION_FILE,
    MESH_FOLDER,
    DrawnLine,
    LineDescription,
    described_ground,
    read_line_files,
    receiver_depths_m,
    receiver_positions_m,
    shot_depths_m,
)
from sigpipe.figures.style import soil_colors
from sigpipe.objects.forward.wavefield import Wavefield
from sigpipe.objects.grounds.drawing import DrawnGround
from sigpipe.objects.grounds.petro_model import Soil, soil_name

router = APIRouter(tags=["modeling"])

# What each run's mesh is kept as (write_line): its picture and Gmsh's file.
_PICTURE_SUFFIX = ".png"
_MESH_SUFFIXES = (_PICTURE_SUFFIX, ".msh")


@router.get("/modeling/lines/{line}/model")
def line_model(line: PathName) -> LineModel:
    description, drawn = _line_files(line)
    return refused(lambda: _model(description, drawn))


@router.get("/modeling/lines/{line}/meshes")
def line_meshes(line: PathName) -> list[str]:
    folder = _records_folder(line) / MESH_FOLDER
    files = folder.iterdir() if folder.is_dir() else ()
    names = {path.stem for path in files if path.suffix in _MESH_SUFFIXES and _held(path, line)}
    return sorted(names, key=_counted)


@router.get("/modeling/lines/{line}/meshes/{file}")
def line_mesh_file(line: PathName, file: PathName) -> FileResponse:
    path = _records_folder(line) / MESH_FOLDER / file
    if path.suffix not in _MESH_SUFFIXES or not _held(path, line):
        raise HTTPException(status_code=404, detail=f"No mesh file {file!r} of line {line!r}")
    if path.suffix == _PICTURE_SUFFIX:
        return FileResponse(path, media_type="image/png")
    return FileResponse(path, media_type="application/octet-stream", filename=file)


@router.post("/modeling/lines/{line}/wavefields/{shot}", status_code=202)
def watch_shot(line: PathName, shot: PathName) -> Job:
    """The shot's waves made by a job, queued behind PAC's other jobs."""
    _, drawn = _line_files(line)
    _shot(drawn, shot)
    return job_manager.submit_wavefield(line, shot)


@router.get("/modeling/lines/{line}/wavefields")
def watched_shots(line: PathName) -> list[str]:
    _, drawn = _line_files(line)
    return [
        one.record for one in drawn.shots if _held(view_file(MODELING_DIR / line, one.record), line)
    ]


@router.get("/modeling/lines/{line}/wavefields/{shot}")
def shot_waves(line: PathName, shot: PathName) -> WavefieldAxes:
    view = _view(line, shot)
    return WavefieldAxes(
        positions_m=view.positions_m,
        elevations_m=view.elevations_m,
        times_s=view.times_s,
        frame_count=view.times_s.size,
    )


@router.get("/modeling/lines/{line}/wavefields/{shot}/frames/{frame}")
def shot_waves_frame(line: PathName, shot: PathName, frame: int) -> WavefieldFrame:
    view = _view(line, shot)
    count = view.times_s.size
    if not 0 <= frame < count:
        raise HTTPException(
            status_code=404,
            detail=f"The waves of shot {shot!r} of line {line!r} hold {count} frames (from 0), "
            f"not {frame}",
        )
    return WavefieldFrame(
        time_s=float(view.times_s[frame]),
        vertical_amplitudes=view.vertical_amplitudes[frame],
        horizontal_amplitudes=view.horizontal_amplitudes[frame],
    )


def _counted(name: str) -> list[str | float]:
    """`name` as a person counts it, its numbers compared as numbers: shots_2_m_down before
    shots_10_m_down (re.split's captured numbers at its odd places, text at its even ones)."""
    parts = re.split(r"(\d+(?:\.\d+)?)", name)
    return [float(part) if place % 2 else part for place, part in enumerate(parts)]


def _records_folder(line: str) -> Path:
    """The records' folder of the line made in drawing `line`'s folder; 404 where the drawing made
    none (its RECORDS_FOLDER holds no DESCRIPTION_FILE: write_line writes one)."""
    folder = MODELING_DIR / line / RECORDS_FOLDER
    if not (folder / DESCRIPTION_FILE).is_file():
        raise HTTPException(status_code=404, detail=f"No line made of drawing {line!r}")
    return folder


def _line_files(line: str) -> tuple[LineDescription, DrawnLine]:
    """The description and what the line drew of the line made in drawing `line`'s folder
    (_records_folder; sigpipe's read_line_files, its errors 422)."""
    folder = _records_folder(line)
    return refused(lambda: read_line_files(folder))


def _shot(drawn: DrawnLine, shot: str) -> int:
    """The index of shot `shot` (its record's file name) among those the line drew; 404 where
    it drew none."""
    try:
        return shot_index(drawn, shot)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def _held(path: Path, line: str) -> bool:
    """Whether `path` is a file inside drawing `line`'s folder, its links followed."""
    return path.is_file() and path.resolve().is_relative_to((MODELING_DIR / line).resolve())


def _view(line: str, shot: str) -> Wavefield:
    """The view of the waves of shot `shot` of the line made in drawing `line`'s folder, read
    from its file at each request (2 ms at the view's caps); 404 where the line drew no such shot,
    or where its waves are not watched."""
    _shot(_line_files(line)[1], shot)
    path = view_file(MODELING_DIR / line, shot)
    if not _held(path, line):
        raise HTTPException(
            status_code=404,
            detail=f"The waves of shot {shot!r} of line {line!r} are not watched: Watch runs them",
        )
    return refused(lambda: Wavefield.load(path))


def _model(description: LineDescription, drawn: DrawnLine) -> LineModel:
    """The model of the line `description` describes, which drew `drawn`: its drawing, as sigpipe
    paints it (described_ground), its soils as sigpipe names them and colours their legend;
    ValueError for a line whose ground is not a drawing."""
    ground = described_ground(description)
    if not isinstance(ground, DrawnGround):
        raise ValueError(f"The line's ground is a {description.ground.kind} ground, not a drawing")
    shapes = ground.shapes
    soil_names = tuple(
        soil_name(region.material.soil) if isinstance(region.material, Soil) else None
        for region in shapes.regions
    )
    shear_velocity_picture, compressional_velocity_picture, density_picture = ground_pictures(
        ground
    )
    curves_m, surface_curve_m, water_table_curve_m = drawn_curves(shapes)
    receivers = description.receivers
    return LineModel(
        curves_m=curves_m,
        surface_curve_m=surface_curve_m,
        water_table_curve_m=water_table_curve_m,
        receiver_positions_m=receiver_positions_m(receivers),
        shot_positions_m=tuple(one.position_m for one in drawn.shots),
        shapes=shapes,
        soil_names=soil_names,
        soil_colors=soil_colors(name for name in soil_names if name is not None),
        shear_velocity_picture=shear_velocity_picture,
        compressional_velocity_picture=compressional_velocity_picture,
        density_picture=density_picture,
        receiver_depths_m=receiver_depths_m(receivers),
        shot_depths_m=shot_depths_m(description),
        shot_records=tuple(one.record for one in drawn.shots),
    )
