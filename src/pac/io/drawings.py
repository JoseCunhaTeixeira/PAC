"""A drawing's folder, a folder of MODELING_DIR: the drawing (DRAWING_FILE: sigpipe's Drawing, its
JSON), its line's description (sigpipe's DESCRIPTION_FILE: the line on that drawing), the
source's wavelet file where one is given (sigpipe's WAVELET_FILE and its file's suffix:
keep_wavelet), the chosen shot's mesh (SHOT_MESH_FOLDER: a folder for the shot holding its SPECFEM2D
mesh and model files), the records the Modeling app's job makes of its line (RECORDS_FOLDER:
sigpipe's write_line's folder, a synthetic profile, pac.runners.modeling) and the shots' waves
watched from them (WAVEFIELDS_FOLDER: a folder a shot, named by its record's stem, holding its
view as VIEW_FILE: view_file). A drawing begins blank, or from a line's, a grid's or a
section's file (STARTS), named relative to its folder (the drawings a line begins from: blank,
from_layers, over_ground, from_drawing); it is opened and saved, the files its line names named
relative to the folder."""

import tempfile
from collections.abc import Sequence
from pathlib import Path

from sigpipe.algorithms.forward.waveform.fullwave.checks import shot_mesh
from sigpipe.algorithms.forward.waveform.fullwave.runs import mesh_files
from sigpipe.algorithms.grounds.drawing import drawn_ground
from sigpipe.applications.line.modeling import (
    DESCRIPTION_FILE,
    GROUND_FILES,
    WAVELET_FILE,
    ChangingGround,
    ColumnGround,
    DrawnLine,
    LineDescription,
    located_in,
    read_description,
    receiver_depths_m,
    receiver_positions_m,
    receiver_spacing_m,
    shot_count,
    shot_depths_m,
    shot_positions_m,
)
from sigpipe.objects.forward.mesh import Mesh
from sigpipe.objects.forward.wavelet import FileWavelet
from sigpipe.objects.grounds.drawing import Drawing, DrawingFile, Layer, ModeledGround
from sigpipe.objects.grounds.ground import GridFile, SectionFile
from sigpipe.objects.grounds.velocity_model import Elastic, VelocityGrid, VelocityModel
from sigpipe.objects.model import replacing, save_yaml

from pac.presets import new_line

DRAWING_FILE = GROUND_FILES["drawing"]
# The chosen shot's mesh, checked before the line is made (the line's records keep each run's own
# mesh in sigpipe's MESH_FOLDER).
SHOT_MESH_FOLDER = "shot_mesh"
# The records made of the drawing's line, a synthetic profile; the shots' waves watched from them,
# a folder a shot holding their view (views' wavefield_view).
RECORDS_FOLDER = "records"
WAVEFIELDS_FOLDER = "wavefields"
VIEW_FILE = "view.hdf5"
# A blank drawing's ground.
BLANK_GROUND = Elastic(
    shear_velocity_m_per_s=400.0, compressional_velocity_m_per_s=800.0, density_kg_per_m3=2_000.0
)
# A drawing over a column's layers or a section is this many times as deep as its deepest
# interface, at least.
_DEPTH_IN_INTERFACES = 1.5
# What a start is, by its file's suffix: a line's file, a grid's (sigpipe's VelocityGrid), a
# section's (its VelocitySection).
_LINE_SUFFIXES = (".yaml", ".yml")
_GRID_SUFFIXES = (".hdf5", ".h5")
_SECTION_SUFFIXES = (".json",)
STARTS = _LINE_SUFFIXES + _GRID_SUFFIXES + _SECTION_SUFFIXES


def begin(folder: Path, start: Path | None) -> tuple[Drawing, LineDescription]:
    """The drawing in `folder` and its line: the one saved there (no `start` then), else a new
    one, blank or begun from `start` by its suffix: a line's file, its line and its ground (its
    column's layers drawn as regions, a grid's or a section's file the background, a drawing
    itself; a ground that changes refused), or a grid's file or a section's, the background,
    named relative to `folder`. A new line is PAC's (pac.presets.new_line). The line's ground is
    the drawing, DRAWING_FILE beside its file, and its wavelet's file, where it has one, is named
    relative to `folder` (_named_in). ValueError where `folder` holds other files, or where the
    start or the drawing is refused."""
    if (folder / DRAWING_FILE).exists():
        if start is not None:
            raise ValueError(f"{folder} holds a drawing already: open it without a start")
        return Drawing.load(folder / DRAWING_FILE), _named_in(
            read_description(folder / DESCRIPTION_FILE), folder
        )
    if folder.exists() and any(folder.iterdir()):
        raise ValueError(f"{folder} holds other files: a drawing begins in a new or empty folder")
    line = new_line()
    if start is None:
        return blank(*_around(line)), line
    suffix = start.suffix.lower()
    if suffix in _GRID_SUFFIXES:
        return _over(GridFile(path=start), folder, line), line
    if suffix in _SECTION_SUFFIXES:
        return _over(SectionFile(path=start), folder, line), line
    if suffix not in _LINE_SUFFIXES:
        raise ValueError(
            f"{start}: a drawing begins from a line's file (.yaml), a grid's (.hdf5) or a "
            "section's (.json)"
        )
    given = read_description(start)
    line = _named_in(given, folder)
    match given.ground:
        case ColumnGround(column=column):
            return from_layers(column, *_around(line)), line
        case GridFile() | SectionFile() as file:
            return _over(file, folder, line), line
        case DrawingFile() as file:
            return from_drawing(file, folder), line
        case ChangingGround():
            raise ValueError(
                f"{start}: a ground that changes (two columns and the change between them) is "
                "not drawn over: begin from a grid's file or a section's"
            )


def save(folder: Path, drawing: Drawing, line: LineDescription, shot: int) -> None:
    """Write the drawing into `folder` (made where missing), each file in place of its own:
    DRAWING_FILE, DESCRIPTION_FILE (`line`, the files it names relative to `folder`, on that
    drawing) and SHOT_MESH_FOLDER: the mesh of its shot `shot` (from 0: shot_mesh_of), a folder
    shot<n> holding its SPECFEM2D mesh and model files (sigpipe's
    algorithms.forward.waveform.fullwave.runs.mesh_files). The mesh follows what is drawn
    (sigpipe's drawn_ground) and is made first: where it is refused (an empty cell, a wavelet's
    file it cannot read), nothing is written. The files are written aside, then renamed over the
    old ones: a failure while writing them leaves the drawing as it was."""
    mesh = shot_mesh_of(drawn_ground(drawing, folder), located_in(line, folder), shot)
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder, prefix=".saving-") as scratch:
        aside = Path(scratch)
        drawing.save(aside / DRAWING_FILE)
        save_yaml(_on_drawing(line), aside / DESCRIPTION_FILE)
        named = aside / SHOT_MESH_FOLDER / f"shot{shot + 1:0{len(str(shot_count(line)))}d}"
        for name, data in mesh_files(mesh).items():
            (named / name).parent.mkdir(parents=True, exist_ok=True)
            (named / name).write_bytes(data)
        if (folder / SHOT_MESH_FOLDER).exists():
            (folder / SHOT_MESH_FOLDER).rename(aside / "replaced")
        for name in (SHOT_MESH_FOLDER, DESCRIPTION_FILE, DRAWING_FILE):
            (aside / name).replace(folder / name)


def shot_mesh_of(ground: ModeledGround, line: LineDescription, shot: int) -> Mesh:
    """The mesh of the run that makes `line`'s shot `shot` (from 0) over `ground`, the files the
    line names located (located_in), as its records' runs mesh it (sigpipe's shot_mesh)."""
    return shot_mesh(ground, *line_places(line), line.source.wavelet, line.specfem2d, shot)


def line_places(
    line: LineDescription,
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    """Where `line`'s shots and receivers stand, as SPECFEM2D's runs take them: the shots'
    positions (m along the line) and depths (m below the ground's surface where each stands), then
    the receivers'."""
    receivers = line.receivers
    return (
        shot_positions_m(line),
        shot_depths_m(line),
        receiver_positions_m(receivers),
        receiver_depths_m(receivers),
    )


def keep_wavelet(folder: Path, name: str, data: bytes) -> FileWavelet:
    """The wavelet's file `name` (a file's own name) holding `data`, kept in `folder` as
    WAVELET_FILE with its suffix, in place of an earlier one: the wavelet a line on the drawing
    names, its path relative to `folder`. sigpipe reads it first, as a line reads it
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


def line_made(folder: Path) -> bool:
    """Whether the drawing in `folder` has made its line: its RECORDS_FOLDER holds the line's file
    (DESCRIPTION_FILE, written with its records by sigpipe's write_line, the folder renamed in
    once made: pac.runners.modeling)."""
    return (folder / RECORDS_FOLDER / DESCRIPTION_FILE).is_file()


def shot_index(drawn: DrawnLine, shot: str) -> int:
    """The index (from 0, in the records' order) of the shot whose record is `shot` (its file's
    name) among those a made line drew (`drawn`, its DRAWN_FILE's); ValueError where it drew
    none."""
    records = [one.record for one in drawn.shots]
    if shot not in records:
        raise ValueError(f"The line has no shot {shot!r}: its shots are {', '.join(records)}")
    return records.index(shot)


def view_file(folder: Path, shot: str) -> Path:
    """Where the view of the waves of shot `shot` (its record's file name) of the line made in
    drawing folder `folder` is kept: in WAVEFIELDS_FOLDER, a folder named by the record's stem, as
    VIEW_FILE."""
    return folder / WAVEFIELDS_FOLDER / Path(shot).stem / VIEW_FILE


def _on_drawing(line: LineDescription) -> LineDescription:
    """`line` on the drawing: DRAWING_FILE, beside its file."""
    return line.replace(ground=DrawingFile(path=Path(DRAWING_FILE)))


def _named_in(line: LineDescription, folder: Path) -> LineDescription:
    """`line`, the files it names located (read_description's), as the drawing in `folder` names
    them: on the drawing (_on_drawing), its wavelet's file, where it has one, named relative to
    `folder` (up out of it where it lies outside)."""
    line = _on_drawing(line)
    wavelet = line.source.wavelet
    if not isinstance(wavelet, FileWavelet):
        return line
    path = _relative(wavelet.path, folder)
    return line.replace(source=line.source.replace(wavelet=wavelet.replace(path=path)))


def _around(line: LineDescription) -> tuple[tuple[float, ...], float, tuple[float, ...]]:
    """What a drawing around `line` takes: its receivers' positions (m), their spacing (m) and
    its shots' positions (m)."""
    return (
        receiver_positions_m(line.receivers),
        receiver_spacing_m(line.receivers),
        shot_positions_m(line),
    )


def _over(file: GridFile | SectionFile, folder: Path, line: LineDescription) -> Drawing:
    """A drawing in `folder` around `line` (blank's, without its region) over the ground of
    `file` (named relative to `folder`), as over_ground draws it."""
    return over_ground(blank(*_around(line)), file, folder)


def blank(
    receiver_positions_m: Sequence[float],
    receiver_spacing_m: float,
    shot_positions_m: Sequence[float],
) -> Drawing:
    """A drawing around a line of one layer down to its bottom (BLANK_GROUND's values), over its
    receivers and shots and a tenth of its length past them, half its length deep, on cells of
    half a spacing across and a quarter down."""
    first_m, last_m = float(receiver_positions_m[0]), float(receiver_positions_m[-1])
    length_m = last_m - first_m
    margin_m = length_m / 10
    span_m = (
        min(first_m, *shot_positions_m) - margin_m,
        max(last_m, *shot_positions_m) + margin_m,
    )
    depth_m = length_m / 2
    ground = Layer(name="ground", points_m=((span_m[0], depth_m),), material=BLANK_GROUND)
    return Drawing(
        span_m=span_m,
        depth_m=depth_m,
        cell_m=(receiver_spacing_m / 2, receiver_spacing_m / 4),
        regions=(ground,),
    )


def from_layers(
    column: VelocityModel,
    receiver_positions_m: Sequence[float],
    receiver_spacing_m: float,
    shot_positions_m: Sequence[float],
) -> Drawing:
    """The drawing of `column`'s layers around a line, as blank's, _DEPTH_IN_INTERFACES times as
    deep as its deepest interface at least: each layer a region, the top one first ("layer 1"),
    its base flat across the span; the half-space ("half-space") down to the bottom. ValueError
    for a column without densities: the regions' materials need them."""
    if column.densities_kg_per_m3 is None:
        raise ValueError("the column holds no densities, and the regions' materials need them")
    drawing = blank(receiver_positions_m, receiver_spacing_m, shot_positions_m)
    start_m, end_m = drawing.span_m
    interfaces_m: list[float] = column.depths_m[:-1].tolist()  # the bases over the half-space
    depth_m = max(drawing.depth_m, _DEPTH_IN_INTERFACES * max(interfaces_m, default=0.0))
    bases_m = [((start_m, d_m), (end_m, d_m)) for d_m in interfaces_m] + [((start_m, depth_m),)]
    names = [f"layer {i + 1}" for i in range(len(interfaces_m))] + ["half-space"]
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
    regions = tuple(
        Layer(name=name, points_m=base_m, material=material)
        for name, base_m, material in zip(names, bases_m, materials, strict=True)
    )
    return drawing.replace(depth_m=depth_m, regions=regions)


def over_ground(drawing: Drawing, file: GridFile | SectionFile, folder: Path) -> Drawing:
    """`drawing` (blank's, its regions dropped) over the ground of `file`, which becomes its
    background (its path relative to `folder`): over the ground's span too, and as deep as its
    grid, or _DEPTH_IN_INTERFACES times a section's deepest interface."""
    ground = file.read()
    first_m, last_m = ground.span_m
    if isinstance(ground, VelocityGrid):
        elevations_m = ground.elevations_m
        deep_m = float(elevations_m[0] - elevations_m[-1] + (elevations_m[0] - elevations_m[1]))
    else:
        interfaces_m = [model.depths_m[-2] for model in ground.models if model.layer_count > 1]
        deep_m = _DEPTH_IN_INTERFACES * max(interfaces_m, default=0.0)
    start_m, end_m = drawing.span_m
    return drawing.replace(
        span_m=(min(start_m, first_m), max(end_m, last_m)),
        depth_m=max(drawing.depth_m, deep_m),
        background=file.replace(path=_relative(file.path, folder)),
        regions=(),
    )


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
