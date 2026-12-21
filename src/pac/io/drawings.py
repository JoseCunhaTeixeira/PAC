"""A drawing's folder, a folder of MODELING_DIR: the drawing (DRAWING_FILE: sigpipe's Drawing, its
JSON), its profile's description (sigpipe's DESCRIPTION_FILE: the profile on that drawing), the
source's wavelet file where one is given (sigpipe's WAVELET_FILE and its file's suffix:
keep_wavelet), the chosen shot's mesh (SHOT_MESH_FOLDER: a folder for the shot holding its SPECFEM2D
mesh and model files), the records the Modeling app's job models for its profile (RECORDS_FOLDER:
sigpipe's write_modeled_profile's folder, a synthetic profile, pac.runners.modeling) and the waves
of its runs kept with them (WAVEFIELDS_FOLDER: each run's view, run_waves_file; which run's each
shot's are, SHOT_RUNS_FILE: kept_waves, keep_shot_runs). A drawing begins blank (one half-space, its
profile placing nothing yet), or from a profile's, a grid's or a section's file (STARTS), named
relative to its folder (the drawings a profile begins from: blank, framed, from_layers, over_ground,
from_drawing); it is opened and saved, the files its profile names named relative to the folder."""

import tempfile
from collections.abc import Mapping
from pathlib import Path

from sigpipe.algorithms.forward.waveform.fullwave.checks import shot_mesh
from sigpipe.algorithms.forward.waveform.fullwave.runs import mesh_files
from sigpipe.algorithms.grounds.drawing.ground import drawn_ground
from sigpipe.algorithms.grounds.sections.velocity import ground_corners, uniform_density
from sigpipe.applications.profile.inversion import inversion_section
from sigpipe.applications.profile.modeling import (
    DESCRIPTION_FILE,
    GROUND_FILES,
    WAVELET_FILE,
    ChangingGround,
    ColumnGround,
    DrawnProfile,
    ProfileDescription,
    located_in,
    placed_as,
    read_description,
    receiver_depths_m,
    receiver_positions_m,
    shot_count,
    shot_depths_m,
    shot_positions_m,
    unplaced,
)
from sigpipe.objects.coordinate import POSITION_MARGIN_M
from sigpipe.objects.forward.mesh import Mesh
from sigpipe.objects.forward.wavelet import FileWavelet
from sigpipe.objects.grounds.drawing import (
    Drawing,
    DrawingFile,
    Interface,
    Layer,
    ModeledGround,
)
from sigpipe.objects.grounds.ground import GridFile, SectionFile
from sigpipe.objects.grounds.velocity_model import Elastic, VelocityGrid, VelocityModel
from sigpipe.objects.model import replacing, save_yaml

from pac.io.paths import run_path
from pac.io.quality.files import run_manifest
from pac.models.modeling import KeptWaves, as_pac_takes
from pac.presets import new_profile

DRAWING_FILE = GROUND_FILES["drawing"]
# A drawing begun over a run's inverted section: the section's grid, its background, in its
# folder (from_run_section).
SECTION_GRID_FILE = "section.hdf5"
# The chosen shot's mesh, checked before the profile is modeled (the profile's records keep each
# run's own mesh in sigpipe's MESH_FOLDER).
SHOT_MESH_FOLDER = "shot_mesh"
# The records modeled for the drawing's profile, a synthetic profile; the waves of its runs kept
# with them: each run's view (views' run_waves_view), named as its mesh (sigpipe's run_name), and
# which run's each shot's waves are (KeptWaves).
RECORDS_FOLDER = "records"
WAVEFIELDS_FOLDER = "wavefields"
# The profile's description as an earlier PAC named it, before the seismic line was a profile
# (DESCRIPTION_FILE since): a drawing holding it must be converted.
EARLIER_DESCRIPTION_FILE = "line.yaml"
SHOT_RUNS_FILE = "shots.json"
# A blank drawing: its span (m along the profile) and depth (m), and its one layer, the half-space,
# its name and its ground.
BLANK_SPAN_M = (0.0, 100.0)
BLANK_DEPTH_M = 25.0
HALF_SPACE = "half-space"
BLANK_GROUND = Elastic(
    shear_velocity_m_per_s=400.0, compressional_velocity_m_per_s=800.0, density_kg_per_m3=2_000.0
)
# A drawing over a column's layers or a section is this many times as deep as its deepest
# interface, at least.
_DEPTH_IN_INTERFACES = 1.5
# What a start is, by its file's suffix: a profile's file, a grid's (sigpipe's VelocityGrid), a
# section's (its VelocitySection).
_PROFILE_SUFFIXES = (".yaml", ".yml")
_GRID_SUFFIXES = (".hdf5", ".h5")
_SECTION_SUFFIXES = (".json",)
STARTS = _PROFILE_SUFFIXES + _GRID_SUFFIXES + _SECTION_SUFFIXES


def begin(folder: Path, start: Path | None) -> tuple[Drawing, ProfileDescription]:
    """The drawing in `folder` and its profile: the one saved there (no `start` then), else a new
    one, blank or begun from `start` by its suffix: a profile's file, its profile and its ground
    (its column's layers drawn, their bases its interfaces: from_layers; a grid's or a section's
    file the background; a drawing itself; a ground that changes refused), or a grid's file or a
    section's, the background, named relative to `folder`. A new profile is PAC's
    (pac.presets.new_profile: nothing placed yet). The profile's ground is the drawing, DRAWING_FILE
    beside its file, and its wavelet's file, where it has one, is named relative to `folder`
    (_named_in). ValueError where `folder` holds other files, or where the start or the drawing is
    refused, a profile PAC does not take too (as_pac_takes: its receivers or shots given depths, or
    its runs axisymmetric), or an earlier PAC's drawing (EARLIER_DESCRIPTION_FILE)."""
    if (folder / DRAWING_FILE).exists():
        if start is not None:
            raise ValueError(f"{folder} already holds a drawing. Open it without a start file.")
        if (folder / EARLIER_DESCRIPTION_FILE).exists() and not (
            folder / DESCRIPTION_FILE
        ).exists():
            raise ValueError("This drawing is from an earlier PAC and must be converted.")
        return Drawing.load(folder / DRAWING_FILE), _named_in(
            as_pac_takes(read_description(folder / DESCRIPTION_FILE)), folder
        )
    if folder.exists() and any(folder.iterdir()):
        raise ValueError(f"{folder} already has files. Begin the drawing in a new or empty folder.")
    profile = new_profile()
    if start is None:
        return blank(), profile
    suffix = start.suffix.lower()
    if suffix in _GRID_SUFFIXES:
        return over_ground(GridFile(path=start), folder, profile), profile
    if suffix in _SECTION_SUFFIXES:
        return over_ground(SectionFile(path=start), folder, profile), profile
    if suffix not in _PROFILE_SUFFIXES:
        raise ValueError(
            f"{start} cannot start a drawing. Use a profile file (.yaml), a grid (.hdf5) or a section "
            "(.json)."
        )
    given = as_pac_takes(read_description(start))
    profile = _named_in(given, folder)
    match given.ground:
        case ColumnGround(column=column):
            return from_layers(column, profile), profile
        case GridFile() | SectionFile() as file:
            return over_ground(file, folder, profile), profile
        case DrawingFile() as file:
            return from_drawing(file, folder), profile
        case ChangingGround():
            raise ValueError(
                f"{start} holds a ground that changes (two columns and the change between them). "
                "PAC cannot draw over it. Begin from a grid or section file."
            )


def save(folder: Path, drawing: Drawing, profile: ProfileDescription, shot: int) -> None:
    """Write the drawing into `folder` (made where missing), each file in place of its own:
    DRAWING_FILE, DESCRIPTION_FILE (`profile`, the files it names relative to `folder`, on that
    drawing) and SHOT_MESH_FOLDER: the mesh of its shot `shot` (from 0: shot_mesh_of), a folder
    shot<n> holding its SPECFEM2D mesh and model files (sigpipe's
    algorithms.forward.waveform.fullwave.runs.mesh_files), none while the profile waits for its
    receivers or a shot (sigpipe's unplaced). The drawing is read as a ground (sigpipe's
    drawn_ground), which the mesh follows, first: where it is refused (an empty cell, a file it
    cannot read), nothing is written. The files are written aside, then renamed over the old
    ones: a failure while writing them leaves the drawing as it was."""
    ground = drawn_ground(drawing, folder)
    mesh = None if unplaced(profile) else shot_mesh_of(ground, located_in(profile, folder), shot)
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder, prefix=".saving-") as scratch:
        aside = Path(scratch)
        drawing.save(aside / DRAWING_FILE)
        save_yaml(_on_drawing(profile), aside / DESCRIPTION_FILE)
        if mesh is not None:
            named = aside / SHOT_MESH_FOLDER / f"shot{shot + 1:0{len(str(shot_count(profile)))}d}"
            for name, data in mesh_files(mesh).items():
                (named / name).parent.mkdir(parents=True, exist_ok=True)
                (named / name).write_bytes(data)
        if (folder / SHOT_MESH_FOLDER).exists():
            (folder / SHOT_MESH_FOLDER).rename(aside / "replaced")
        for name in (SHOT_MESH_FOLDER, DESCRIPTION_FILE, DRAWING_FILE):
            if (aside / name).exists():
                (aside / name).replace(folder / name)


def saved_bytes(folder: Path) -> tuple[bytes, bytes]:
    """The drawing saved in `folder` as a job reads it, its DRAWING_FILE's and DESCRIPTION_FILE's
    bytes: compared later, whether it was saved since."""
    return (folder / DRAWING_FILE).read_bytes(), (folder / DESCRIPTION_FILE).read_bytes()


def shot_mesh_of(ground: ModeledGround, profile: ProfileDescription, shot: int) -> Mesh:
    """The mesh of the run that models `profile`'s shot `shot` (from 0) over `ground`, the files the
    profile names located (located_in), as its records' runs mesh it (sigpipe's shot_mesh)."""
    return shot_mesh(
        ground, *profile_places(profile), profile.source.wavelet, profile.specfem2d, shot
    )


def profile_places(
    profile: ProfileDescription,
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    """Where `profile`'s shots and receivers stand, as SPECFEM2D's runs take them: the shots'
    positions (m along the profile) and depths (m below the ground's surface where each stands),
    then the receivers'."""
    receivers = profile.receivers
    return (
        shot_positions_m(profile),
        shot_depths_m(profile),
        receiver_positions_m(receivers),
        receiver_depths_m(receivers),
    )


def keep_wavelet(folder: Path, name: str, data: bytes) -> FileWavelet:
    """The wavelet's file `name` (a file's own name) holding `data`, kept in `folder` as
    WAVELET_FILE with its suffix, in place of an earlier one: the wavelet a profile on the drawing
    names, its path relative to `folder`. sigpipe reads it first, as a profile reads it
    (FileWavelet), under its name in a scratch folder, and where it refuses it (ValueError, its
    sentence naming the file as it was given), nothing is kept."""
    with tempfile.TemporaryDirectory() as checking:
        given = Path(checking, name)
        given.write_bytes(data)
        try:
            FileWavelet(path=given).sampled()
        except ValueError as refusal:
            raise ValueError(str(refusal).replace(str(given), name)) from None
    kept = folder / f"{WAVELET_FILE}{given.suffix}"
    with replacing(kept) as partial:
        partial.write_bytes(data)
    for earlier in folder.iterdir():
        if earlier.is_file() and earlier.stem == WAVELET_FILE and earlier != kept:
            earlier.unlink()
    return FileWavelet(path=Path(kept.name))


def profile_modeled(folder: Path) -> bool:
    """Whether the drawing in `folder` has modeled its profile: its RECORDS_FOLDER holds the
    profile's file (DESCRIPTION_FILE, written with its records by sigpipe's write_modeled_profile,
    the folder renamed in once modeled: pac.runners.modeling)."""
    return (folder / RECORDS_FOLDER / DESCRIPTION_FILE).is_file()


def shot_index(drawn: DrawnProfile, shot: str) -> int:
    """The index (from 0, in the records' order) of the shot whose record is `shot` (its file's
    name) among those a modeled profile drew (`drawn`, its DRAWN_FILE's); ValueError where it drew
    none."""
    records = [one.record for one in drawn.shots]
    if shot not in records:
        raise ValueError(f"The profile has no shot {shot!r}. Its shots are {', '.join(records)}.")
    return records.index(shot)


def run_waves_file(folder: Path, run: str) -> Path:
    """Where the view of the waves of run `run` (its name: sigpipe's run_name) of the profile
    modeled in drawing folder `folder` is kept: in WAVEFIELDS_FOLDER, named as the run's mesh."""
    return folder / WAVEFIELDS_FOLDER / f"{run}.hdf5"


def kept_waves(folder: Path) -> dict[str, str]:
    """The waves the profile modeled in drawing folder `folder` keeps, by each shot's record its
    run's (SHOT_RUNS_FILE's KeptWaves): none where it keeps none (a profile modeled before PAC kept
    them)."""
    path = folder / WAVEFIELDS_FOLDER / SHOT_RUNS_FILE
    return KeptWaves.load(path).runs if path.is_file() else {}


def keep_shot_runs(folder: Path, runs: Mapping[str, str]) -> None:
    """The waves the profile modeled in drawing folder `folder` keeps, `runs` (by each shot's
    record, its run's) added to those kept (kept_waves), written whole or not at all
    (SHOT_RUNS_FILE): once the runs' views are (run_waves_file)."""
    path = folder / WAVEFIELDS_FOLDER / SHOT_RUNS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    KeptWaves(runs=kept_waves(folder) | dict(runs)).save(path)


def _on_drawing(profile: ProfileDescription) -> ProfileDescription:
    """`profile` on the drawing: DRAWING_FILE, beside its file."""
    return profile.replace(ground=DrawingFile(path=Path(DRAWING_FILE)))


def _named_in(profile: ProfileDescription, folder: Path) -> ProfileDescription:
    """`profile`, the files it names located (read_description's), as the drawing in `folder` names
    them: on the drawing (_on_drawing), its wavelet's file, where it has one, named relative to
    `folder` (up out of it where it lies outside)."""
    profile = _on_drawing(profile)
    wavelet = profile.source.wavelet
    if not isinstance(wavelet, FileWavelet):
        return profile
    path = _relative(wavelet.path, folder)
    return profile.replace(source=profile.source.replace(wavelet=wavelet.replace(path=path)))


def blank() -> Drawing:
    """A new drawing: one layer, the half-space (HALF_SPACE, BLANK_GROUND's values), over
    BLANK_SPAN_M, BLANK_DEPTH_M deep, on sigpipe's cells (the page shows none: the mesh follows
    the interfaces)."""
    return Drawing(
        span_m=BLANK_SPAN_M,
        depth_m=BLANK_DEPTH_M,
        layers=(Layer(name=HALF_SPACE, material=BLANK_GROUND),),
    )


def framed(profile: ProfileDescription) -> Drawing:
    """blank's drawing around `profile` where its receivers are placed: over its receivers and shots
    and a tenth of its length past them, half its length deep; blank's where they are not."""
    receivers = profile.receivers
    if receivers is None:
        return blank()
    placed_m = (*receiver_positions_m(receivers), *shot_positions_m(profile))
    first_m, *_, last_m = receiver_positions_m(receivers)
    length_m = last_m - first_m
    return blank().replace(
        span_m=(min(placed_m) - length_m / 10, max(placed_m) + length_m / 10),
        depth_m=length_m / 2,
    )


def from_layers(column: VelocityModel, profile: ProfileDescription) -> Drawing:
    """The drawing of `column`'s layers around `profile` (framed's), _DEPTH_IN_INTERFACES times as
    deep as its deepest base at least: each layer's base over the half-space an interface, flat
    across the span, the top one first; its layers "layer 1", "layer 2"..., the last the
    half-space (HALF_SPACE). ValueError for a column without densities: the layers' materials
    need them."""
    if column.densities_kg_per_m3 is None:
        raise ValueError("The column has no densities. The layers need them.")
    drawing = framed(profile)
    start_m, end_m = drawing.span_m
    bases_m: list[float] = column.depths_m[:-1].tolist()  # the bases over the half-space
    materials = (
        Elastic(
            shear_velocity_m_per_s=shear_velocity_m_per_s,
            compressional_velocity_m_per_s=compressional_velocity_m_per_s,
            density_kg_per_m3=density_kg_per_m3,
        )
        for shear_velocity_m_per_s, compressional_velocity_m_per_s, density_kg_per_m3 in zip(
            column.shear_velocities_m_per_s.tolist(),
            column.compressional_velocities_m_per_s.tolist(),
            column.densities_kg_per_m3.tolist(),
            strict=True,
        )
    )
    names = [f"layer {number}" for number in range(1, len(bases_m) + 1)] + [HALF_SPACE]
    return drawing.replace(
        depth_m=max(drawing.depth_m, _DEPTH_IN_INTERFACES * max(bases_m, default=0.0)),
        interfaces=tuple(
            Interface(points_m=((start_m, base_m), (end_m, base_m))) for base_m in bases_m
        ),
        layers=tuple(
            Layer(name=name, material=material)
            for name, material in zip(names, materials, strict=True)
        ),
    )


def over_ground(file: GridFile | SectionFile, folder: Path, profile: ProfileDescription) -> Drawing:
    """The drawing over the ground of `file`, its background (its path relative to `folder`), no
    interface nor layer: over the ground's span, as deep as its grid or _DEPTH_IN_INTERFACES times
    a section's deepest base (blank's depth where none is), and around `profile` too where its
    receivers are placed (framed's frame); on framed's cells."""
    ground = file.read()
    frame = framed(profile)
    span_m = ground.span_m
    if isinstance(ground, VelocityGrid):
        elevations_m = ground.elevations_m
        depth_m = float(elevations_m[0] - elevations_m[-1] + (elevations_m[0] - elevations_m[1]))
    else:
        bases_m = [model.depths_m[-2] for model in ground.models if model.layer_count > 1]
        depth_m = _DEPTH_IN_INTERFACES * max(bases_m) if bases_m else BLANK_DEPTH_M
    if profile.receivers is not None:
        (start_m, end_m), (first_m, last_m) = span_m, frame.span_m
        span_m = (min(start_m, first_m), max(end_m, last_m))
        depth_m = max(depth_m, frame.depth_m)
    return Drawing(
        span_m=span_m,
        depth_m=depth_m,
        cell_m=frame.cell_m,
        background=file.replace(path=_relative(file.path, folder)),
    )


def over_section(grid: VelocityGrid, folder: Path, profile: ProfileDescription) -> Drawing:
    """The drawing over `grid` (a run's inverted section, its Vp and densities given) around
    `profile` (over_ground's): `grid` its background, saved into `folder` (made where missing) as
    SECTION_GRID_FILE from its highest ground down (at 0, the drawing's top, from which a drawing
    reads its background). Where its ground is level (it spreads no more than POSITION_MARGIN_M),
    the drawing has no surface and the saved ground lies at 0; elsewhere the drawing's surface
    runs along it, a point where it bends (sigpipe's ground_corners), straight between them as the
    grid's ground is (VelocityGrid.column)."""
    top_m = float(grid.ground_elevations_m.max())
    level = top_m - float(grid.ground_elevations_m.min()) <= POSITION_MARGIN_M
    ground_elevations_m = grid.ground_elevations_m - top_m
    if level:
        ground_elevations_m.fill(0.0)  # the drawing's top, its ground
    saved = grid.replace(
        elevations_m=grid.elevations_m - top_m,
        ground_elevations_m=ground_elevations_m,
        floor_elevations_m=grid.floor_elevations_m - top_m,
    )
    folder.mkdir(parents=True, exist_ok=True)
    saved.save(folder / SECTION_GRID_FILE)
    drawing = over_ground(GridFile(path=folder / SECTION_GRID_FILE), folder, profile)
    if level:
        return drawing
    surface_m = tuple(
        (position_m, -elevation_m + 0.0)  # no -0.0
        for position_m, elevation_m in ground_corners(saved)
    )
    return drawing.replace(surface=Interface(points_m=surface_m))


def from_run_section(
    folder: Path, run: str, lateral_smoothing: bool, density_kg_per_m3: float
) -> tuple[Drawing, ProfileDescription]:
    """The drawing in `folder` over run `run`'s inverted section (over_section), and its profile:
    PAC's new profile placed as the run's profile stands (sigpipe's placed_as). The section is
    sigpipe's of the run's windows now, with their Vp, asked of them here alone (inversion_section;
    the run's saved section holds none), smoothed along the profile or the windows' columns
    (`lateral_smoothing`), of density `density_kg_per_m3` (kg/m³) wherever it holds a Vs
    (uniform_density). ValueError where fewer than two windows are inverted."""
    sections = inversion_section(run_path(run), compressional_velocities=True)
    section = sections.smoothed if lateral_smoothing else sections.plain
    if section is None:
        raise ValueError("Needs 2 inverted windows.")
    profile = placed_as(new_profile(), run_manifest(run).profile)
    return over_section(uniform_density(section.grid, density_kg_per_m3), folder, profile), profile


def from_drawing(file: DrawingFile, folder: Path) -> Drawing:
    """The drawing `file` holds, for a drawing in `folder` begun from it: its background, named
    relative to the folder of `file`, named relative to `folder`."""
    drawing = file.read()
    if (background := drawing.background) is None:
        return drawing
    return drawing.replace(
        background=background.replace(path=_relative(file.path.parent / background.path, folder))
    )


def _relative(path: Path, folder: Path) -> Path:
    """`path` named relative to `folder`, up out of it where it lies outside."""
    return path.resolve().relative_to(folder.resolve(), walk_up=True)
