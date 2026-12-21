"""The Modeling app's Visualization page: the profiles modeled from the drawings (a drawing's
records, modeled by its job into its RECORDS_FOLDER, sigpipe's write_modeled_profile's folder: the
synthetic profiles of GET /profiles), each shown from its own files alone (sigpipe's
read_profile_files and described_ground), never from its drawing as it is edited since; and a shot's
waves, its run's kept at the profile's modeling.

Its routes, `{drawing}` the drawing whose profile was modeled and `{record}` a shot's record's file
name (as GET /profiles/{profile}/records/{record}/gather takes it):

- GET /modeling/profiles/{drawing}/model: the profile's model (ProfileModel): its drawing, its soils
  as sigpipe names and colours them, the grid it paints pictured (its shear and compressional
  velocities and densities), its interfaces as drawn, its receivers' and shots' positions and
  depths; a ground not drawn (a profile modeled by code) by its frame, its grid there and its
  boundaries;
- GET /modeling/profiles/{drawing}/meshes: the SPECFEM2D run modeling each of its shots, by the
  shot's record's name, in the shots' order: the run by its files' name (write_modeled_profile's:
  shot<n>, all_shots, shots_<depth>_m_down, shots<n>_<m>...; a run each Gmsh's file of its mesh),
  its shots read back from it (sigpipe's run_shot_indices), a file named as none of its runs no
  shot's;
- GET /modeling/profiles/{drawing}/meshes/{run}/drawn: a run's mesh as Visualization draws it
  (views' RunMesh, read from the run's own mesh: sigpipe's MeshedRun, <run>.hdf5), on its profile:
  its shots and receivers where the profile places them, its ground's frame the Model tab's; its
  files served none, the profile's folder holding them (Gmsh's, <run>.msh, beside it);
- GET /modeling/profiles/{drawing}/wavefields: the shots whose waves are kept, by their records'
  names, in the shots' order;
- GET /modeling/profiles/{drawing}/wavefields/{record}: the shot's waves without their frames
  (WavefieldAxes): its run's view (views' run_waves_view, kept at the modeling) placed at the shot
  (sigpipe's shot_waves: its position along the profile, its time in its record);
- GET /modeling/profiles/{drawing}/wavefields/{record}/frames/{frame}: one of their frames, from 0
  (WavefieldFrame): the whole view is too much for one answer;
- DELETE /modeling/profiles/{drawing}: the profile erased (pac.io.erasing's erase_profile): its
  records and its shots' waves, its drawing kept to model it again, its runs kept in the processing
  folder; its folder too where it holds nothing else (a profile modeled without a drawing): 204; 409
  while a job queued or running works on it (works_on_drawing).

A profile modeled before PAC kept its runs' waves gets a shot's by a job, POST /jobs/wavefield
(pac.api.routers.jobs): the shot's run modeled again alone (pac.runners.modeling.run_wavefield),
queued behind PAC's other jobs, its waves those of every shot it models.

A profile, a shot, a run, a run's mesh or a shot's waves (a profile modeled before PAC kept them:
modeled again, it holds them), or a frame that is not there: 404; a name that is not one of its
folder's own: 422. Every file a request names is read inside its profile's drawing's folder; a
profile's files that do not read: 422, the reason its detail."""

from pathlib import Path

from fastapi import APIRouter, HTTPException
from sigpipe.algorithms.forward.waveform.fullwave.wavefields import shot_waves
from sigpipe.applications.profile.modeling import (
    MESH_FOLDER,
    DrawnProfile,
    ProfileDescription,
    described_ground,
    receiver_depths_m,
    receiver_positions_m,
    run_shot_indices,
    shot_depths_m,
)
from sigpipe.objects.forward.mesh import MeshedRun
from sigpipe.objects.forward.wavefield import Wavefield
from sigpipe.objects.grounds.drawing import DrawnGround

from pac.api.answers import PathName, RunPath, answered
from pac.api.checks import (
    check_no_job,
    check_no_paco_job,
    modeled_profile,
    modeled_profile_folder,
    shot_of,
    works_on_drawing,
)
from pac.io.drawings import DRAWING_FILE, kept_waves, run_waves_file
from pac.io.erasing import erase_profile
from pac.io.paths import MODELING_DIR
from pac.models.modeling import ProfileModel, RunMesh, WavefieldAxes, WavefieldFrame
from pac.views import (
    drawn_soils,
    ground_frame,
    ground_interfaces,
    ground_pictures,
    run_mesh_view,
    section_interfaces,
    shown_grid,
    within_record,
)

router = APIRouter(tags=["modeling"])

# What each run's mesh is kept as (write_modeled_profile): the mesh itself (sigpipe's MeshedRun) and
# Gmsh's file of it.
_MESH_SUFFIX = ".hdf5"
_GMSH_SUFFIX = ".msh"


@router.get("/modeling/profiles/{drawing}/model")
def profile_model(drawing: PathName) -> ProfileModel:
    description, drawn = modeled_profile(drawing)
    return answered(lambda: _model(description, drawn), refused_status=422)


@router.delete("/modeling/profiles/{drawing}", status_code=204)
def delete_profile(drawing: PathName) -> None:
    folder = modeled_profile_folder(drawing).parent
    check_no_job(f"Profile {drawing}", lambda job: works_on_drawing(job, drawing))
    check_no_paco_job(f"Profile {drawing}", drawing)
    answered(lambda: erase_profile(folder))


@router.get("/modeling/profiles/{drawing}/meshes")
def profile_meshes(drawing: PathName) -> dict[str, str]:
    description, drawn = modeled_profile(drawing)
    folder = modeled_profile_folder(drawing) / MESH_FOLDER
    files = folder.iterdir() if folder.is_dir() else ()
    runs = {path.stem for path in files if path.suffix == _GMSH_SUFFIX and _held(path, drawing)}
    shots = {shot: run for run in runs for shot in _run_shots(run, description)}
    return {one.record: shots[index] for index, one in enumerate(drawn.shots) if index in shots}


@router.get("/modeling/profiles/{drawing}/meshes/{run}/drawn")
def profile_mesh_drawn(drawing: PathName, run: PathName) -> RunMesh:
    folder = modeled_profile_folder(drawing) / MESH_FOLDER
    path = folder / f"{run}{_MESH_SUFFIX}"
    if not _held(path, drawing):
        if _held(folder / f"{run}{_GMSH_SUFFIX}", drawing):
            # Modeled again from its drawing; one without (a library's) only by its script.
            again = (
                "Model it again to see its meshes."
                if (MODELING_DIR / drawing / DRAWING_FILE).is_file()
                else "It has no drawing, so only a script can model it again."
            )
            raise HTTPException(
                status_code=404,
                detail=f"Profile {drawing} was modeled before PAC kept meshes. {again}",
            )
        raise HTTPException(status_code=404, detail=f"No run {run!r} of profile {drawing!r}")
    description, drawn = modeled_profile(drawing)
    return answered(lambda: _mesh(MeshedRun.load(path), description, drawn), refused_status=422)


def _mesh(run: MeshedRun, description: ProfileDescription, drawn: DrawnProfile) -> RunMesh:
    """`run`'s mesh on the profile `description` describes, which drew `drawn` (views'
    run_mesh_view): its shots and receivers where the profile places them, its ground's frame the
    Model tab's (ground_frame). ValueError for a ground the frame refuses."""
    receivers = description.receivers
    positions_m = receiver_positions_m(receivers)
    shots_m = tuple(one.position_m for one in drawn.shots)
    frame = ground_frame(described_ground(description), (*positions_m, *shots_m))
    return run_mesh_view(run, shots_m, positions_m, receiver_depths_m(receivers), frame)


@router.get("/modeling/profiles/{drawing}/wavefields")
def shots_with_waves(drawing: PathName) -> list[str]:
    _, drawn = modeled_profile(drawing)
    folder = MODELING_DIR / drawing
    runs = _kept_waves(drawing)
    return [
        one.record
        for one in drawn.shots
        if one.record in runs and _held(run_waves_file(folder, runs[one.record]), drawing)
    ]


@router.get("/modeling/profiles/{drawing}/wavefields/{record}")
def shot_waves_axes(drawing: PathName, record: PathName) -> WavefieldAxes:
    view = _view(drawing, record)
    return WavefieldAxes(
        positions_m=view.positions_m,
        elevations_m=view.elevations_m,
        times_s=view.times_s,
        frame_count=view.times_s.size,
    )


@router.get("/modeling/profiles/{drawing}/wavefields/{record}/frames/{frame}")
def shot_waves_frame(drawing: PathName, record: PathName, frame: int) -> WavefieldFrame:
    view = _view(drawing, record)
    count = view.times_s.size
    if not 0 <= frame < count:
        raise HTTPException(
            status_code=404,
            detail=(
                f"The waves of shot {record!r} of profile {drawing!r} have {count} frames, numbered "
                f"from 0. Frame {frame} does not exist."
            ),
        )
    return WavefieldFrame(
        time_s=float(view.times_s[frame]),
        vertical_amplitudes=view.vertical_amplitudes[frame],
        horizontal_amplitudes=view.horizontal_amplitudes[frame],
    )


def _run_shots(run: RunPath, description: ProfileDescription) -> tuple[int, ...]:
    """The shots (from 0) the run named `run` of the profile `description` describes models
    (sigpipe's run_shot_indices); none where no run of it is named so (a file another put in its
    folder)."""
    try:
        return run_shot_indices(run, description)
    except ValueError:
        return ()


def _held(path: Path, drawing: str) -> bool:
    """Whether `path` is a file inside drawing `drawing`'s folder, its links followed."""
    return path.is_file() and path.resolve().is_relative_to((MODELING_DIR / drawing).resolve())


def _kept_waves(drawing: str) -> dict[str, str]:
    """The waves the profile modeled in drawing `drawing`'s folder keeps (drawings' kept_waves); 422
    where their list does not read, the reason its detail."""
    return answered(lambda: kept_waves(MODELING_DIR / drawing), refused_status=422)


def _view(drawing: str, record: str) -> Wavefield:
    """The waves of shot `record` (its record's file name) of the profile modeled in drawing
    `drawing`'s folder: its run's view, read from its file at each request (2 ms at the view's
    caps), placed at the shot (sigpipe's shot_waves: at its position along the profile, at its time
    in its record less the wavelet's lead), its frames those its record holds (within_record); 404
    where the profile drew no such shot, or keeps no waves of it."""
    description, drawn = modeled_profile(drawing)
    shot = drawn.shots[shot_of(drawn, record)]
    folder = MODELING_DIR / drawing
    run = _kept_waves(drawing).get(record)
    path = None if run is None else run_waves_file(folder, run)
    if path is None or not _held(path, drawing):
        raise HTTPException(
            status_code=404,
            detail=(
                f"No waves are kept for shot {record!r} of profile {drawing!r}, as the profile was modeled "
                "before PAC kept them. Run the shot again to get its waves."
            ),
        )
    wavelet = description.source.wavelet
    return answered(
        lambda: within_record(
            shot_waves(Wavefield.load(path), shot.position_m, shot.time_s, wavelet),
            description.record,
        ),
        refused_status=422,
    )


def _model(description: ProfileDescription, drawn: DrawnProfile) -> ProfileModel:
    """The model of the profile `description` describes, which drew `drawn`: its ground as sigpipe
    reads it (described_ground): a drawing as it paints it, the soil of each layer and shape that
    is one, as sigpipe names it, layers first, and their legend as it colours it; a ground not
    drawn over its frame (views' ground_frame, shown_grid and ground_interfaces). ValueError for a
    ground the frame refuses."""
    ground = described_ground(description)
    receivers = description.receivers
    positions_m = receiver_positions_m(receivers)
    shots_m = tuple(one.position_m for one in drawn.shots)
    span_m, depth_m = ground_frame(ground, (*positions_m, *shots_m))
    if isinstance(ground, DrawnGround):
        drawing = ground.drawing
        interfaces, grid, cell_m = section_interfaces(drawing), ground.grid, drawing.cell_m
    else:
        drawing = None
        interfaces = ground_interfaces(ground, span_m, depth_m)
        grid, cell_m = shown_grid(ground, span_m, depth_m)
    soil_names, soil_colors = drawn_soils(drawing)
    shear_velocity_picture, compressional_velocity_picture, density_picture = ground_pictures(
        grid, cell_m
    )
    return ProfileModel(
        **interfaces.model_dump(),
        span_m=span_m,
        depth_m=depth_m,
        receiver_positions_m=positions_m,
        shot_positions_m=shots_m,
        drawing=drawing,
        soil_names=soil_names,
        soil_colors=soil_colors,
        shear_velocity_picture=shear_velocity_picture,
        compressional_velocity_picture=compressional_velocity_picture,
        density_picture=density_picture,
        receiver_depths_m=receiver_depths_m(receivers),
        shot_depths_m=shot_depths_m(description),
        shot_records=tuple(one.record for one in drawn.shots),
        shot_left_out_receiver_indices=tuple(one.left_out_receiver_indices for one in drawn.shots),
    )
