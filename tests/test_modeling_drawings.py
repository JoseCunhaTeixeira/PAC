"""A drawing's folder (pac.io.drawings): begun blank (one half-space, no profile placed) or from a
profile's, a grid's or a section's file (the drawings a profile begins from: blank, framed,
from_layers, over_ground, from_drawing), saved as its drawing with its profile's file and its shot's
mesh (none while its profile waits for its receivers or a shot), opened again (its wavelet's file
named from the folder; a profile placing receivers or shots below the surface refused); its shot's
mesh following what is drawn; its profile modeled on the drawn ground."""

import shutil
from pathlib import Path

import numpy as np
import pytest
from sigpipe.algorithms.forward.waveform.fullwave import runs
from sigpipe.algorithms.forward.waveform.fullwave.mesh import gll_points
from sigpipe.algorithms.grounds.drawing.ground import drawn_ground
from sigpipe.algorithms.grounds.drawing.interfaces import axes
from sigpipe.algorithms.grounds.drawing.picture import (
    background_cells,
    background_ground,
    empty_cells,
    painted,
)
from sigpipe.algorithms.grounds.drawing.regions import region_indices
from sigpipe.algorithms.grounds.sections.velocity import ground_grid
from sigpipe.applications.profile.modeling import (
    DESCRIPTION_FILE,
    ChangingGround,
    ColumnGround,
    Receivers,
    Recording,
    Shots,
    ShotSource,
    described_ground,
    model_profile,
    read_description,
    receiver_positions_m,
    shot_positions_m,
)
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.forward.mesh import Mesh
from sigpipe.objects.forward.wavelet import BandWavelet, FileWavelet
from sigpipe.objects.grounds.drawing import (
    DRAWING_CELL_M,
    DrawingFile,
    DrawnGround,
    Interface,
    Outline,
)
from sigpipe.objects.grounds.ground import GridFile, LateralChange, ProfileGround, SectionFile
from sigpipe.objects.grounds.velocity_model import (
    Elastic,
    VelocityGrid,
    VelocitySection,
    cells_outside,
)
from sigpipe.objects.model import save_yaml

from pac.io.drawings import (
    BLANK_GROUND,
    DRAWING_FILE,
    SECTION_GRID_FILE,
    SHOT_MESH_FOLDER,
    begin,
    blank,
    framed,
    from_drawing,
    from_layers,
    over_ground,
    over_section,
    save,
)
from pac.presets import new_profile

from .modeling import WAVELET_TEXT, layered, layers_of

LAYERS = layered(
    thicknesses_m=(2.0, 3.5, 1_000.0),
    shear_velocities_m_per_s=(150.0, 250.0, 450.0),
    compressional_velocities_m_per_s=(300.0, 500.0, 900.0),
    densities_kg_per_m3=(1_800.0, 1_900.0, 2_000.0),
)
# Twelve receivers 1 m apart and three shots, on the drawing.
PROFILE = new_profile().replace(
    receivers=Receivers(count=12, spacing_m=1.0),
    shots=Shots(every=6),
    record=Recording(duration_s=0.5, sampling_frequency_hz=1_000.0, quantity="displacement"),
    source=ShotSource(wavelet=BandWavelet(min_frequency_hz=10.0, max_frequency_hz=40.0)),
    seed=3,
)
# The profile before anything is placed: no receiver, no shot.
WAITING = PROFILE.replace(receivers=None, shots=Shots(positions_m=()))
LENS = Outline(
    name="lens",
    points_m=((3.0, 1.0), (8.0, 1.0), (8.0, 2.5), (3.0, 2.5)),
    material=Elastic(
        shear_velocity_m_per_s=100.0,
        compressional_velocity_m_per_s=200.0,
        density_kg_per_m3=1_700.0,
    ),
)
# What lies in no cell's edge: a triangle, in the second layer of from_layers' three.
TRIANGLE = LENS.replace(name="triangle", points_m=((3.2, 3.0), (7.9, 3.4), (5.3, 4.7)))


def _files(folder: Path) -> list[str]:
    return sorted(str(path.relative_to(folder)) for path in folder.rglob("*") if path.is_file())


def test_a_new_drawing_is_one_half_space_and_no_profile_placed(tmp_path: Path) -> None:
    drawn, profile = begin(tmp_path / "new", None)

    assert drawn == blank() and framed(profile) == drawn  # nothing placed to frame
    # On sigpipe's cells, which the page does not show: the mesh follows the interfaces.
    assert (drawn.span_m, drawn.depth_m, drawn.cell_m) == ((0.0, 100.0), 25.0, DRAWING_CELL_M)
    assert drawn.interfaces == () and drawn.shapes == () and drawn.background is None
    assert [(layer.name, layer.material) for layer in drawn.layers] == [
        ("half-space", BLANK_GROUND)
    ]
    assert profile.receivers is None and shot_positions_m(profile) == ()


def test_a_profile_begun_from_a_column_draws_its_bases_as_interfaces(tmp_path: Path) -> None:
    save_yaml(PROFILE.replace(ground=ColumnGround(column=LAYERS)), tmp_path / "layers.yaml")

    drawn, profile = begin(tmp_path / "a", tmp_path / "layers.yaml")

    assert profile == PROFILE and drawn == from_layers(LAYERS, PROFILE)
    start_m, end_m = drawn.span_m
    assert [interface.points_m for interface in drawn.interfaces] == [
        ((start_m, 2.0), (end_m, 2.0)),
        ((start_m, 5.5), (end_m, 5.5)),
    ]
    assert [layer.name for layer in drawn.layers] == ["layer 1", "layer 2", "half-space"]
    assert [layer.material for layer in drawn.layers] == [
        Elastic(
            shear_velocity_m_per_s=shear_m_per_s,
            compressional_velocity_m_per_s=compressional_m_per_s,
            density_kg_per_m3=density_kg_per_m3,
        )
        for shear_m_per_s, compressional_m_per_s, density_kg_per_m3 in (
            (150.0, 300.0, 1_800.0),
            (250.0, 500.0, 1_900.0),
            (450.0, 900.0, 2_000.0),
        )
    ]
    # Around the profile (its receivers and shots and a tenth of its 11 m past them, on sigpipe's
    # cells), as deep as 1.5 times its deepest base (more than half its length).
    shots_m = shot_positions_m(PROFILE)
    assert (start_m, end_m) == pytest.approx((min(shots_m) - 1.1, max(shots_m) + 1.1))
    assert drawn.cell_m == DRAWING_CELL_M and drawn.depth_m == pytest.approx(1.5 * 5.5)


def test_a_drawing_without_receivers_saves_without_a_mesh(tmp_path: Path) -> None:
    folder = tmp_path / "drawing"
    save(folder, from_layers(LAYERS, PROFILE), PROFILE, 0)
    assert (folder / SHOT_MESH_FOLDER).is_dir()

    save(folder, blank(), WAITING, 0)

    assert _files(folder) == sorted([DRAWING_FILE, DESCRIPTION_FILE])  # the old mesh gone
    assert begin(folder, None) == (blank(), WAITING)
    save(folder, blank(), WAITING.replace(receivers=PROFILE.receivers), 0)  # no shot yet
    assert _files(folder) == sorted([DRAWING_FILE, DESCRIPTION_FILE])


def test_a_saved_folder_opens_as_it_was(tmp_path: Path) -> None:
    folder = tmp_path / "drawing"
    drawn = from_layers(LAYERS, PROFILE).replace(shapes=(LENS,))
    save(folder, drawn, PROFILE, 1)
    assert begin(folder, None) == (drawn, PROFILE)
    # The drawing and its profile on it: the drawing is the profile's ground, no grid beside them.
    kept = {name for name in _files(folder) if not name.startswith(f"{SHOT_MESH_FOLDER}/")}
    assert kept == {DRAWING_FILE, DESCRIPTION_FILE}
    assert read_description(folder / DESCRIPTION_FILE).ground == DrawingFile(
        path=folder / DRAWING_FILE
    )
    # The second of three shots' mesh, as SPECFEM2D reads it (a section's: plane strain).
    assert {
        f"{SHOT_MESH_FOLDER}/shot2/DATA/{name}" for name in ("mesh_file", "proc000000_vs.bin")
    } <= set(_files(folder))
    save(folder, drawn, PROFILE, 0)  # its own files replaced: one shot's mesh
    assert {name.split("/")[1] for name in _files(folder) if name.startswith(SHOT_MESH_FOLDER)} == {
        "shot1"
    }


def test_a_save_failing_midway_leaves_the_drawing_as_it_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The profile file failing to be written, after the drawing's and before the mesh's: the
    # drawing, its profile and its shot's mesh stay those saved before, none of them half written.
    folder = tmp_path / "drawing"
    layers = from_layers(LAYERS, PROFILE)
    save(folder, layers, PROFILE, 1)
    before = {name: (folder / name).read_bytes() for name in _files(folder)}

    def failing(*_: object) -> None:
        raise OSError("No space left on device")

    monkeypatch.setattr("pac.io.drawings.save_yaml", failing)
    with pytest.raises(OSError, match="No space left"):
        save(folder, layers.replace(shapes=(LENS,)), PROFILE, 0)
    assert {name: (folder / name).read_bytes() for name in _files(folder)} == before


def test_a_drawings_shots_by_hand_and_wavelets_file_are_saved_and_opened_again(
    tmp_path: Path,
) -> None:
    # Three shots placed by hand, the second at a receiver (meshed and recorded: only the one at
    # the shot's point is left out); the wavelet a file beside the drawing, which its profile names
    # by its name.
    folder = tmp_path / "drawing"
    folder.mkdir()
    (folder / "wavelet.txt").write_text(WAVELET_TEXT, encoding="utf-8")
    profile = PROFILE.replace(
        shots=Shots(positions_m=(-1.0, 6.0, 12.5)),
        source=ShotSource(wavelet=FileWavelet(path=Path("wavelet.txt"))),
    )
    drawn = from_layers(LAYERS, profile)

    save(folder, drawn, profile, 1)

    opened_drawing, opened = begin(folder, None)
    assert opened_drawing == drawn
    assert opened.shots.positions_m == (-1.0, 6.0, 12.5)
    wavelet = opened.source.wavelet
    assert isinstance(wavelet, FileWavelet) and wavelet.path == Path("wavelet.txt")
    assert opened.replace(source=PROFILE.source) == profile.replace(source=PROFILE.source)


def test_a_profile_giving_receivers_or_shots_depths_is_refused_at_its_opening(
    tmp_path: Path,
) -> None:
    # PAC places receivers and shots on the surface (sigpipe at any depth): a profile written by
    # code giving them depths, even of 0, opens refused, and no drawing begins from its file.
    for placed in (
        {"receivers": Receivers(count=12, spacing_m=1.0, depths_m=(0.0,) * 11 + (1.5,))},
        {"shots": Shots(positions_m=(-1.0, 6.0), depths_m=(0.0, 0.0))},
    ):
        folder = tmp_path / "drawing"
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir()
        profile = PROFILE.replace(**placed)
        save(folder, from_layers(LAYERS, profile), profile, 0)
        with pytest.raises(ValueError, match="on the surface"):
            begin(folder, None)
        with pytest.raises(ValueError, match="on the surface"):
            begin(tmp_path / "new", folder / DESCRIPTION_FILE)
        assert not (tmp_path / "new").exists()


def test_a_drawing_begun_from_a_profile_names_its_wavelets_file_from_its_folder(
    tmp_path: Path,
) -> None:
    (tmp_path / "pulse.txt").write_text(WAVELET_TEXT, encoding="utf-8")
    given = PROFILE.replace(
        ground=ColumnGround(column=LAYERS),
        source=ShotSource(wavelet=FileWavelet(path=Path("pulse.txt"))),
    )
    save_yaml(given, tmp_path / "layers.yaml")

    drawn, profile = begin(tmp_path / "in" / "b", tmp_path / "layers.yaml")

    wavelet = profile.source.wavelet
    assert isinstance(wavelet, FileWavelet) and wavelet.path == Path("../../pulse.txt")
    save(tmp_path / "in" / "b", drawn, profile, 0)  # its mesh made for the file's band
    saved = read_description(tmp_path / "in" / "b" / DESCRIPTION_FILE).source.wavelet
    assert isinstance(saved, FileWavelet) and saved.path.resolve() == tmp_path / "pulse.txt"


def test_a_saved_drawings_shot_mesh_follows_what_is_drawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Its first interface slopes, a triangle lies in the layer below: no cell's edge follows
    # either, and an element of the mesh lies across neither.
    layers = from_layers(LAYERS, PROFILE)
    sloping = Interface(points_m=((0.0, 1.1), (11.0, 2.7)))
    drawn = layers.replace(interfaces=(sloping, *layers.interfaces[1:]), shapes=(TRIANGLE,))
    meshes: list[Mesh] = []

    def kept(mesh: Mesh) -> dict[str, bytes]:
        meshes.append(mesh)
        return runs.mesh_files(mesh)

    monkeypatch.setattr("pac.io.drawings.mesh_files", kept)
    save(tmp_path, drawn, PROFILE, 1)

    (mesh,) = meshes
    # The GLL points inside each element (the outer ones lie on its edges, on a drawn boundary
    # where one passes), the mesh's x measured from its shot.
    points_m = gll_points(mesh)[:, 1:-1, 1:-1].reshape(len(mesh.element_nodes), -1, 2)
    points_m += np.array([shot_positions_m(PROFILE)[1], 0.0])
    regions = region_indices(drawn_ground(drawn, tmp_path), points_m.reshape(-1, 2))
    regions = regions.reshape(points_m.shape[:2])
    across = np.flatnonzero((regions != regions[:, :1]).any(axis=1))
    assert across.size == 0, f"elements {across.tolist()} lie across a drawn boundary"
    assert set(range(4)) <= set(np.unique(regions).tolist())  # each layer and shape holds some


def test_a_saved_profile_is_modeled_on_the_drawn_ground(
    tmp_path: Path, specfem_runs: list[runs.Run]
) -> None:
    drawn = from_layers(LAYERS, PROFILE)
    save(tmp_path, drawn, PROFILE, 0)
    description = read_description(tmp_path / DESCRIPTION_FILE)

    profile = model_profile(description, workers=1)

    assert len(profile.records) == 3 and specfem_runs
    ground = described_ground(description)
    assert isinstance(ground, DrawnGround) and ground.drawing == drawn
    for x in receiver_positions_m(description.receivers):
        thicknesses_m, *values = layers_of(ground.column(x))
        expected_thicknesses_m, *expected_values = layers_of(LAYERS.column(x))
        # Each layer as the column's; the half-space as deep as the drawing draws it.
        assert values == expected_values
        assert thicknesses_m[:-1] == expected_thicknesses_m[:-1]


def test_nothing_is_written_where_a_cell_is_empty(tmp_path: Path) -> None:
    # A grid whose ground lies 1 m under the drawing's top: the cells over it hold nothing.
    low = LAYERS.replace(position=Coordinate(x_m=0.0, y_m=0.0, z_m=-1.0))
    ground_grid(low, np.arange(-30.0, 31.0), 0.25, 20.0).save(tmp_path / "low.hdf5")
    drawn = over_ground(GridFile(path=tmp_path / "low.hdf5"), tmp_path / "drawing", PROFILE)
    with pytest.raises(ValueError, match="grid cells have no ground"):
        save(tmp_path / "drawing", drawn, PROFILE, 0)
    assert not (tmp_path / "drawing").exists()


def test_a_start_is_read_from_a_profile_a_grid_or_a_section(tmp_path: Path) -> None:
    save_yaml(PROFILE.replace(ground=ColumnGround(column=LAYERS)), tmp_path / "layers.yaml")
    drawn, profile = begin(tmp_path / "a", tmp_path / "layers.yaml")
    assert (drawn, profile) == (from_layers(LAYERS, PROFILE), PROFILE)

    ground_grid(LAYERS, np.arange(-30.0, 31.0), 0.5, 20.0).save(tmp_path / "ground.hdf5")
    drawn, profile = begin(tmp_path / "b", tmp_path / "ground.hdf5")
    assert drawn.background == GridFile(path=Path("../ground.hdf5")) and profile == new_profile()
    assert drawn.interfaces == () and drawn.layers == ()
    # Nothing placed: the grid's own span and depth.
    assert drawn.span_m == (-30.0, 30.0) and drawn.depth_m == pytest.approx(20.0)
    ground = background_ground(drawn, tmp_path / "b")
    assert not np.isnan(painted(drawn, background_cells(drawn, ground))).any()

    save_yaml(PROFILE.replace(ground=GridFile(path=Path("ground.hdf5"))), tmp_path / "grid.yaml")
    drawn, profile = begin(tmp_path / "c", tmp_path / "grid.yaml")
    assert drawn.background == GridFile(path=Path("../ground.hdf5")) and profile == PROFILE

    columns = VelocitySection(models=(LAYERS.column(-5.0), LAYERS.column(40.0)))
    columns.save(tmp_path / "section.json")
    drawn, _ = begin(tmp_path / "d", tmp_path / "section.json")
    assert drawn.background == SectionFile(path=Path("../section.json"))
    assert drawn.span_m == (-5.0, 40.0) and drawn.depth_m == pytest.approx(1.5 * 5.5)


def test_a_drawing_over_a_ground_file_holds_its_span_and_the_profiles(tmp_path: Path) -> None:
    grid = ground_grid(LAYERS, np.arange(5.0, 41.0), 0.25, 8.0)
    grid.save(tmp_path / "ground.hdf5")

    over = over_ground(GridFile(path=tmp_path / "ground.hdf5"), tmp_path, PROFILE)

    assert over.background == GridFile(path=Path("ground.hdf5"))
    assert over.interfaces == () and over.layers == ()
    # The grid's span and the profile's frame, as deep as the grid at least.
    profile_start_m, _ = framed(PROFILE).span_m
    assert over.span_m == (profile_start_m, 40.0) and over.depth_m >= 8.0
    assert over.cell_m == framed(PROFILE).cell_m
    cells = painted(over, background_cells(over, background_ground(over, tmp_path)))
    assert not np.isnan(cells).any()


def test_a_drawing_begun_from_a_drawings_file_names_its_background_from_its_own_folder(
    tmp_path: Path,
) -> None:
    # The drawing in a/ lies over a grid beside a/, the copy drawn in in/b/: its background named
    # from in/b/, the rest as drawn; a drawing without a background as it is.
    ground_grid(LAYERS, np.arange(-10.0, 41.0), 0.25, 8.0).save(tmp_path / "ground.hdf5")
    (tmp_path / "a").mkdir()
    drawing = over_ground(GridFile(path=tmp_path / "ground.hdf5"), tmp_path / "a", PROFILE)
    drawing.save(tmp_path / "a" / "drawing.json")
    folder = tmp_path / "in" / "b"
    folder.mkdir(parents=True)

    copied = from_drawing(DrawingFile(path=tmp_path / "a" / "drawing.json"), folder)

    assert drawing.background == GridFile(path=Path("../ground.hdf5"))
    assert copied.background == GridFile(path=Path("../../ground.hdf5"))
    assert copied.model_dump(exclude={"background"}) == drawing.model_dump(exclude={"background"})
    cells = painted(copied, background_cells(copied, background_ground(copied, folder)))
    assert not np.isnan(cells).any()
    blank().save(tmp_path / "a" / "blank.json")
    assert from_drawing(DrawingFile(path=tmp_path / "a" / "blank.json"), folder) == blank()


def test_a_profile_on_a_drawing_begins_a_copy_of_the_drawing(tmp_path: Path) -> None:
    # A drawing over a grid, saved, its profile's file a start in another folder: the drawing as it
    # is, its background still the grid it lay over.
    ground_grid(LAYERS, np.arange(-30.0, 31.0), 0.5, 20.0).save(tmp_path / "ground.hdf5")
    over_grid, _ = begin(tmp_path / "a", tmp_path / "ground.hdf5")
    drawn = over_grid.replace(shapes=(LENS,))
    save(tmp_path / "a", drawn, PROFILE, 0)

    copied, profile = begin(tmp_path / "in" / "b", tmp_path / "a" / DESCRIPTION_FILE)

    assert copied.model_dump(exclude={"background"}) == drawn.model_dump(exclude={"background"})
    assert copied.background == GridFile(path=Path("../../ground.hdf5"))
    assert profile == PROFILE
    ground = background_ground(copied, tmp_path / "in" / "b")
    assert not np.isnan(painted(copied, background_cells(copied, ground))).any()


# The drawings a profile begins from: around 24 receivers a metre apart from 0.
RECEIVERS = Receivers(count=24, spacing_m=1.0)


def test_a_drawing_framed_around_a_profile_fills_every_cell(tmp_path: Path) -> None:
    profile = PROFILE.replace(receivers=RECEIVERS, shots=Shots(positions_m=(-6.0, 5.0, 12.0, 29.0)))
    drawn = framed(profile)
    grid = drawn_ground(drawn, tmp_path).grid
    assert not np.isnan(grid.shear_velocities_m_per_s).any() and len(drawn.layers) == 1
    assert drawn.span_m == pytest.approx((-6.0 - 2.3, 29.0 + 2.3))
    assert drawn.cell_m == DRAWING_CELL_M and drawn.depth_m == pytest.approx(11.5)


def test_layers_drawn_give_their_columns(tmp_path: Path) -> None:
    profile = PROFILE.replace(receivers=RECEIVERS, shots=Shots(positions_m=(-5.0, 28.0)))
    drawn = from_layers(LAYERS, profile)
    positions_m, _ = axes(drawn)
    grid = drawn_ground(drawn, tmp_path).grid
    truth = ground_grid(LAYERS, positions_m, drawn.cell_m[1], drawn.depth_m)
    for name in (
        "elevations_m",
        "shear_velocities_m_per_s",
        "compressional_velocities_m_per_s",
        "densities_kg_per_m3",
    ):
        np.testing.assert_array_equal(getattr(grid, name), getattr(truth, name))


def test_a_half_space_alone_is_drawn_down_to_the_bottom() -> None:
    half_space = layered((1_000.0,), (300.0,), (600.0,), (1_900.0,))
    profile = PROFILE.replace(receivers=RECEIVERS, shots=Shots(positions_m=(-5.0, 28.0)))
    drawn = from_layers(half_space, profile)
    assert [layer.name for layer in drawn.layers] == ["half-space"] and drawn.interfaces == ()
    assert drawn.depth_m == framed(profile).depth_m


def test_layers_without_densities_are_not_drawn() -> None:
    with pytest.raises(ValueError, match="no densities"):
        from_layers(LAYERS.replace(densities_kg_per_m3=None), PROFILE)


def test_a_changing_ground_and_an_occupied_folder_are_refused(tmp_path: Path) -> None:
    changing = ChangingGround(
        ground=ProfileGround(
            change=LateralChange.FAULT,
            left=LAYERS,
            right=LAYERS,
            change_start_m=6.0,
            change_end_m=6.0,
        )
    )
    save_yaml(PROFILE.replace(ground=changing), tmp_path / "changing.yaml")
    with pytest.raises(
        ValueError, match=r"holds a ground that changes .*Begin from a grid or section file"
    ):
        begin(tmp_path / "a", tmp_path / "changing.yaml")
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "notes.txt").write_text("mine")
    with pytest.raises(ValueError, match="already has files"):
        begin(tmp_path / "b", None)
    save(tmp_path / "c", blank(), PROFILE, 0)
    with pytest.raises(ValueError, match="already holds a drawing"):
        begin(tmp_path / "c", tmp_path / "changing.yaml")
    with pytest.raises(ValueError, match=r"\.yaml.*\.hdf5.*\.json"):
        begin(tmp_path / "d", tmp_path / "notes.txt")


def test_a_drawing_over_a_section_not_level_has_its_surface_along_the_ground(
    tmp_path: Path,
) -> None:
    # An inverted section's columns at 0, 10 and 20 m, on a ground at 210, 208 and 207 m, down to
    # 180 m: Vs 200 m/s, then 250 m/s under 195 m; Vp 1.77 times Vs; 1 900 kg/m³.
    elevations_m = 210.0 - 0.5 * np.arange(61)
    grounds_m = np.array([210.0, 208.0, 207.0])
    under = elevations_m[None, :] <= grounds_m[:, None]
    shear_velocities_m_per_s = np.where(
        under, np.where(elevations_m > 195.0, 200.0, 250.0)[None, :], np.nan
    ).astype(np.float32)
    grid = VelocityGrid(
        positions_m=np.array([0.0, 10.0, 20.0]),
        elevations_m=elevations_m,
        shear_velocities_m_per_s=shear_velocities_m_per_s,
        ground_elevations_m=grounds_m,
        floor_elevations_m=np.full(3, 180.0),
        compressional_velocities_m_per_s=(1.77 * shear_velocities_m_per_s).astype(np.float32),
        densities_kg_per_m3=np.where(under, 1_900.0, np.nan).astype(np.float32),
    )
    profile = new_profile().replace(
        receivers=Receivers(positions_m=tuple(float(x) for x in range(0, 21, 2))),
        shots=Shots(positions_m=(-1.0, 21.0)),
    )

    drawn = over_section(grid, tmp_path / "drawing", profile)

    # Its top the highest ground, its surface 0, 2 and 3 m under it, straight between the
    # columns as the grid's ground is.
    assert drawn.background == GridFile(path=Path(SECTION_GRID_FILE))
    assert drawn.surface == Interface(points_m=((0.0, 0.0), (10.0, 2.0), (20.0, 3.0)))
    saved = VelocityGrid.load(tmp_path / "drawing" / SECTION_GRID_FILE)
    np.testing.assert_allclose(saved.ground_elevations_m, [0.0, -2.0, -3.0])
    np.testing.assert_allclose(saved.elevations_m, elevations_m - 210.0)
    np.testing.assert_array_equal(saved.shear_velocities_m_per_s, shear_velocities_m_per_s)
    # Read as a ground, no cell empty: each column on the ground, the grid's under it.
    ground = drawn_ground(drawn, tmp_path / "drawing")
    for x_m, ground_m in ((0.0, 0.0), (5.0, -1.0), (10.0, -2.0), (20.0, -3.0)):
        column = ground.column(x_m)
        assert column.position.z_m == pytest.approx(ground_m)
        assert column.shear_velocities_m_per_s.tolist()[:2] == [200.0, 250.0]


def _section_on(grounds_m: np.ndarray) -> VelocityGrid:
    """An inverted section's columns 5 m apart from 0 m on the ground `grounds_m` (m), down to
    180 m, its cells as sigpipe's (cells_outside): Vs 200 m/s, Vp 1.77 times it, 1 900 kg/m³."""
    elevations_m = 210.0 - 0.5 * np.arange(61)
    under = ~cells_outside(elevations_m, grounds_m, np.full(grounds_m.size, 180.0))
    shear_velocities_m_per_s = np.where(under, 200.0, np.nan).astype(np.float32)
    return VelocityGrid(
        positions_m=5.0 * np.arange(grounds_m.size),
        elevations_m=elevations_m,
        shear_velocities_m_per_s=shear_velocities_m_per_s,
        ground_elevations_m=grounds_m,
        floor_elevations_m=np.full(grounds_m.size, 180.0),
        compressional_velocities_m_per_s=(1.77 * shear_velocities_m_per_s).astype(np.float32),
        densities_kg_per_m3=np.where(under, 1_900.0, np.nan).astype(np.float32),
    )


def test_a_drawing_over_a_section_has_a_surface_point_where_its_ground_bends_alone(
    tmp_path: Path,
) -> None:
    # One slope to 15 m, a steeper one after (a smoothed section's columns between two windows on
    # the straight line between them): a point a corner, each a point the shots' meshes keep.
    grid = _section_on(np.array([210.0, 209.0, 208.0, 207.0, 205.0]))
    drawn = over_section(grid, tmp_path / "d", new_profile())
    assert drawn.surface is not None
    np.testing.assert_allclose(drawn.surface.points_m, [(0.0, 0.0), (15.0, 3.0), (20.0, 5.0)])


def test_a_drawing_over_a_section_level_within_the_margin_is_level(tmp_path: Path) -> None:
    # Grounds a fraction of a micrometre apart: level, its ground saved at the top, no cell empty.
    folder = tmp_path / "d"
    drawn = over_section(_section_on(np.array([210.0, 210.0 - 5e-8, 210.0])), folder, new_profile())
    assert drawn.surface is None
    saved = VelocityGrid.load(folder / SECTION_GRID_FILE)
    np.testing.assert_array_equal(saved.ground_elevations_m, [0.0, 0.0, 0.0])
    cells = painted(drawn, background_cells(drawn, background_ground(drawn, folder)))
    assert empty_cells(drawn, cells) is None
