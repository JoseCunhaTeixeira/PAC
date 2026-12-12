"""The Modeling app's Visualization page: the lines made of the drawings (a drawing's records,
made by its job into its RECORDS_FOLDER, sigpipe's write_line's folder: the synthetic profiles of
GET /profiles), each shown from its own files alone (sigpipe's read_line_files and
described_ground), never from its drawing as it is edited since; and a shot's waves, watched on
demand.

Its routes, `{drawing}` the drawing whose line was made and `{record}` a shot's record's file
name (as GET /profiles/{profile}/records/{record}/gather takes it):

- GET /modeling/lines/{drawing}/model: the line's model (LineModel): its drawing, its soils as
  sigpipe names and colours them, the grid it paints pictured (its shear and compressional
  velocities and densities), its curves as drawn, its receivers' and shots' positions and depths;
  a ground not drawn (a line made by code) by its frame, its grid there and its boundaries;
- GET /modeling/lines/{drawing}/meshes: its SPECFEM2D runs' meshes, by name (write_line's:
  shot<n>, all_shots, shots_<depth>_m_down), as a person counts them (_counted);
- GET /modeling/lines/{drawing}/meshes/{file}: a mesh's picture (<name>.png) or Gmsh's file
  (<name>.msh, an attachment), as written;
- GET /modeling/lines/{drawing}/wavefields: the shots watched, by their records' names, in the
  shots' order;
- GET /modeling/lines/{drawing}/wavefields/{record}: the shot's waves without their frames
  (WavefieldAxes);
- GET /modeling/lines/{drawing}/wavefields/{record}/frames/{frame}: one of their frames, from 0
  (WavefieldFrame): the whole view is too much for one answer.

A shot is watched by a job, POST /jobs/wavefield (pac.api.routers.jobs): the shot's waves made by
a SPECFEM2D run of their own (pac.runners.modeling.run_wavefield), queued behind PAC's other
jobs, a shot watched before watched again.

A line, a shot, a mesh, a shot's waves or a frame that is not there: 404; a name that is not one
of its folder's own: 422. Every file a request names is read inside its line's drawing's folder;
a line's files that do not read: 422, the reason its detail."""

import re
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from sigpipe.applications.line.modeling import (
    MESH_FOLDER,
    DrawnLine,
    LineDescription,
    described_ground,
    receiver_depths_m,
    receiver_positions_m,
    shot_depths_m,
)
from sigpipe.figures.style import soil_colors
from sigpipe.objects.forward.wavefield import Wavefield
from sigpipe.objects.grounds.drawing import DrawnGround
from sigpipe.objects.grounds.petro_model import Soil, soil_name

from pac.api.answers import PathName, answered
from pac.api.checks import made_line, made_line_folder, shot_of
from pac.io.drawings import view_file
from pac.io.paths import MODELING_DIR
from pac.models.modeling import LineModel, WavefieldAxes, WavefieldFrame
from pac.views import ground_curves, ground_frame, ground_pictures, section_curves, shown_grid

router = APIRouter(tags=["modeling"])

# What each run's mesh is kept as (write_line): its picture and Gmsh's file.
_PICTURE_SUFFIX = ".png"
_MESH_SUFFIXES = (_PICTURE_SUFFIX, ".msh")


@router.get("/modeling/lines/{drawing}/model")
def line_model(drawing: PathName) -> LineModel:
    description, drawn = made_line(drawing)
    return answered(lambda: _model(description, drawn), refused_status=422)


@router.get("/modeling/lines/{drawing}/meshes")
def line_meshes(drawing: PathName) -> list[str]:
    folder = made_line_folder(drawing) / MESH_FOLDER
    files = folder.iterdir() if folder.is_dir() else ()
    names = {path.stem for path in files if path.suffix in _MESH_SUFFIXES and _held(path, drawing)}
    return sorted(names, key=_counted)


@router.get("/modeling/lines/{drawing}/meshes/{file}")
def line_mesh_file(drawing: PathName, file: PathName) -> FileResponse:
    path = made_line_folder(drawing) / MESH_FOLDER / file
    if path.suffix not in _MESH_SUFFIXES or not _held(path, drawing):
        raise HTTPException(status_code=404, detail=f"No mesh file {file!r} of line {drawing!r}")
    if path.suffix == _PICTURE_SUFFIX:
        return FileResponse(path, media_type="image/png")
    return FileResponse(path, media_type="application/octet-stream", filename=file)


@router.get("/modeling/lines/{drawing}/wavefields")
def watched_shots(drawing: PathName) -> list[str]:
    _, drawn = made_line(drawing)
    return [
        one.record
        for one in drawn.shots
        if _held(view_file(MODELING_DIR / drawing, one.record), drawing)
    ]


@router.get("/modeling/lines/{drawing}/wavefields/{record}")
def shot_waves(drawing: PathName, record: PathName) -> WavefieldAxes:
    view = _view(drawing, record)
    return WavefieldAxes(
        positions_m=view.positions_m,
        elevations_m=view.elevations_m,
        times_s=view.times_s,
        frame_count=view.times_s.size,
    )


@router.get("/modeling/lines/{drawing}/wavefields/{record}/frames/{frame}")
def shot_waves_frame(drawing: PathName, record: PathName, frame: int) -> WavefieldFrame:
    view = _view(drawing, record)
    count = view.times_s.size
    if not 0 <= frame < count:
        raise HTTPException(
            status_code=404,
            detail=f"The waves of shot {record!r} of line {drawing!r} hold {count} frames (from "
            f"0), not {frame}",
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


def _held(path: Path, drawing: str) -> bool:
    """Whether `path` is a file inside drawing `drawing`'s folder, its links followed."""
    return path.is_file() and path.resolve().is_relative_to((MODELING_DIR / drawing).resolve())


def _view(drawing: str, record: str) -> Wavefield:
    """The view of the waves of shot `record` (its record's file name) of the line made in drawing
    `drawing`'s folder, read from its file at each request (2 ms at the view's caps); 404 where the
    line drew no such shot, or where its waves are not watched."""
    shot_of(made_line(drawing)[1], record)
    path = view_file(MODELING_DIR / drawing, record)
    if not _held(path, drawing):
        raise HTTPException(
            status_code=404,
            detail=f"The waves of shot {record!r} of line {drawing!r} are not watched: Watch runs "
            "them",
        )
    return answered(lambda: Wavefield.load(path), refused_status=422)


def _model(description: LineDescription, drawn: DrawnLine) -> LineModel:
    """The model of the line `description` describes, which drew `drawn`: its ground as sigpipe
    reads it (described_ground): a drawing as it paints it, the soil of each layer and shape that
    is one, as sigpipe names it, layers first, and their legend as it colours it; a ground not
    drawn over its frame (views' ground_frame, shown_grid and ground_curves). ValueError for a
    ground the frame refuses."""
    ground = described_ground(description)
    receivers = description.receivers
    positions_m = receiver_positions_m(receivers)
    shots_m = tuple(one.position_m for one in drawn.shots)
    if isinstance(ground, DrawnGround):
        drawing = ground.drawing
        span_m, depth_m = drawing.span_m, drawing.depth_m
        curves, grid, cell_m = section_curves(drawing), ground.grid, drawing.cell_m
    else:
        drawing = None
        span_m, depth_m = ground_frame(ground, (*positions_m, *shots_m))
        curves = ground_curves(ground, span_m, depth_m)
        grid, cell_m = shown_grid(ground, span_m, depth_m)
    soil_names = {
        owner.name: soil_name(owner.material.soil)
        for owner in (() if drawing is None else (*drawing.layers, *drawing.shapes))
        if isinstance(owner.material, Soil)
    }
    shear_velocity_picture, compressional_velocity_picture, density_picture = ground_pictures(
        grid, cell_m
    )
    return LineModel(
        **curves.model_dump(),
        span_m=span_m,
        depth_m=depth_m,
        receiver_positions_m=positions_m,
        shot_positions_m=shots_m,
        drawing=drawing,
        soil_names=soil_names,
        soil_colors=soil_colors(soil_names.values()),
        shear_velocity_picture=shear_velocity_picture,
        compressional_velocity_picture=compressional_velocity_picture,
        density_picture=density_picture,
        receiver_depths_m=receiver_depths_m(receivers),
        shot_depths_m=shot_depths_m(description),
        shot_records=tuple(one.record for one in drawn.shots),
        shot_left_out_receiver_indices=tuple(one.left_out_receiver_indices for one in drawn.shots),
    )
