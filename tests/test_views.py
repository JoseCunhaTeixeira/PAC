"""What PAC's pages draw that sigpipe does not give (pac.views): a source's wavelet in time and in
frequency (wavelet_plot), a drawn section's grid as the picture of the property its page
shows (drawn_pictures) and a ground's as a picture of each of its properties (ground_pictures), a
drawing's interfaces as drawn and what one sees of them (section_interfaces), a ground not drawn's
frame (ground_frame, a drawing framed by itself), its grid there (shown_grid) and its boundaries as
interfaces (ground_interfaces), a run's waves as a display plays its shots' in that frame
(run_waves_view), where each of a profile's shots' runs meshes the ground (shot_domains), from its
run's layout, without Gmsh: the outline and the absorbing layers' inner edges of the mesh the run
makes (under Stacey's condition the outline), an axisymmetric shot's and one of a ground the same
all along covering both sides, and the half-space's top the deepest boundary at each x
(half_space_top); and a shot's mesh as lines (mesh_lines), each edge once, the C-PML's apart.
Processing's: a gather as a person sees it (gather_view), and a shear velocity column thinned to
the points a view draws (thinned_column)."""

from pathlib import Path

import numpy as np
import pytest
from sigpipe.algorithms.forward.waveform.fullwave.shots import meshed_runs, run_mesh, shot_runs
from sigpipe.algorithms.grounds.drawing.ground import drawn_ground
from sigpipe.algorithms.grounds.drawing.interfaces import axes
from sigpipe.algorithms.grounds.drawing.picture import painted
from sigpipe.algorithms.grounds.regions import boundaries
from sigpipe.algorithms.grounds.sections.velocity import ground_grid
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.forward.mesh import Mesh, center_values
from sigpipe.objects.forward.modeling import Specfem2D
from sigpipe.objects.forward.wavefield import Wavefield
from sigpipe.objects.forward.wavelet import BandWavelet, FileWavelet, Ricker, Wavelet
from sigpipe.objects.grounds.boundaries import VERTEX_TOLERANCE_M, Boundaries, Boundary
from sigpipe.objects.grounds.drawing import (
    Circle,
    Drawing,
    Interface,
    Layer,
    Rectangle,
    WaterTable,
)
from sigpipe.objects.grounds.ground import LateralChange, ProfileGround
from sigpipe.objects.grounds.petro_model import Soil, SoilType
from sigpipe.objects.grounds.velocity_model import Elastic, VelocityModel, VelocitySection
from sigpipe.objects.inversion.inversion import ShearVelocitySpread
from sigpipe.objects.records.stream import Stream

from pac.models.modeling import ShearVelocityPicture
from pac.views import (
    COLUMN_POINT_COUNT,
    FADED_LEVEL,
    GATHER_SAMPLES,
    PICTURE_MARGIN_FRACTION,
    PLOT_POINT_COUNT,
    VIEW_CLIP_PERCENTILE,
    VIEW_ELEVATION_COUNT,
    VIEW_POSITION_COUNT,
    drawn_pictures,
    gather_view,
    ground_frame,
    ground_interfaces,
    ground_pictures,
    half_space_top,
    mesh_lines,
    run_mesh_view,
    run_waves_view,
    section_interfaces,
    shot_domains,
    shown_grid,
    thinned_column,
    wavelet_plot,
)

from .modeling import layered


@pytest.mark.parametrize(
    ("wavelet", "lead_time_s", "min_frequency_hz"),
    [
        (BandWavelet(min_frequency_hz=4.0, max_frequency_hz=60.0), 0.0, 4.0),
        (Ricker(peak_frequency_hz=25.0), 1.227 / 25.0, 0.4816 * 25.0),
    ],
    ids=["band", "ricker"],
)
def test_a_wavelet_is_sampled_for_its_plot(
    wavelet: Wavelet, lead_time_s: float, min_frequency_hz: float
) -> None:
    # From its onset (-lead_time_s) on, its peak 1; its amplitude spectrum's peak 1, its band's
    # edges.
    plot = wavelet_plot(wavelet)

    assert plot.times_s.size == plot.samples.size == PLOT_POINT_COUNT <= 1_000
    assert plot.frequencies_hz.size == plot.amplitudes.size == PLOT_POINT_COUNT
    assert plot.times_s[0] == pytest.approx(-lead_time_s, abs=1e-3)
    assert plot.lead_time_s == pytest.approx(lead_time_s, abs=1e-3)
    assert np.abs(plot.samples).max() == pytest.approx(1.0, abs=0.02)
    assert plot.amplitudes.max() == pytest.approx(1.0, abs=0.02)
    assert plot.frequencies_hz[-1] >= plot.highest_frequency_hz
    assert plot.min_frequency_hz == pytest.approx(min_frequency_hz, rel=0.01)
    assert plot.lowest_frequency_hz < plot.min_frequency_hz < plot.max_frequency_hz
    assert plot.max_frequency_hz < plot.highest_frequency_hz


def test_a_long_files_wavelet_is_plotted_from_all_its_samples(tmp_path: Path) -> None:
    # A Ricker of 1 Hz sampled at 200 Hz from 12.5 s before its peak: its spectrum read from all
    # its 25 s, longer than a plot's resolution would read.
    times_s = np.arange(-2_500, 2_501) / 200.0
    squared = (np.pi * times_s) ** 2
    path = tmp_path / "long.txt"
    path.write_text(
        "".join(
            f"{time_s!r} {amplitude!r}\n"
            for time_s, amplitude in zip(
                times_s.tolist(), ((1 - 2 * squared) * np.exp(-squared)).tolist(), strict=True
            )
        ),
        encoding="utf-8",
    )

    plot = wavelet_plot(FileWavelet(path=path))

    assert plot.lead_time_s == pytest.approx(12.5)
    assert plot.frequencies_hz[np.argmax(plot.amplitudes)] == pytest.approx(1.0, rel=0.02)
    assert plot.min_frequency_hz == pytest.approx(0.4816, rel=0.01)


def test_a_wavelet_is_plotted_until_it_has_faded() -> None:
    plot = wavelet_plot(Ricker(peak_frequency_hz=25.0))

    assert np.abs(plot.samples[-1]) < 3 * FADED_LEVEL  # at its end, nearly nothing left
    assert np.abs(plot.samples[plot.times_s < plot.times_s[-1] * 0.5]).max() > 0.9  # its peak held


# A grid of a drawing: a cavity of 100 m/s at x = 5 m, 1.5 m down, across the interface 2 m down
# between a layer of 150 m/s and a half-space of 450 m/s.
CAVITY = Circle(
    name="cavity",
    center_m=(5.0, 1.5),
    radius_m=1.0,
    material=Elastic(
        shear_velocity_m_per_s=100.0,
        compressional_velocity_m_per_s=200.0,
        density_kg_per_m3=1_500.0,
    ),
)
LAYERS = (
    Layer(
        name="layer 1",
        material=Elastic(
            shear_velocity_m_per_s=150.0,
            compressional_velocity_m_per_s=300.0,
            density_kg_per_m3=1_800.0,
        ),
    ),
    Layer(
        name="half-space",
        material=Elastic(
            shear_velocity_m_per_s=450.0,
            compressional_velocity_m_per_s=900.0,
            density_kg_per_m3=2_000.0,
        ),
    ),
)
SECTION = Drawing(
    span_m=(0.0, 10.0),
    depth_m=5.0,
    cell_m=(0.5, 0.25),
    interfaces=(Interface(points_m=((0.0, 2.0),)),),
    layers=LAYERS,
    shapes=(CAVITY,),
)


def _shear_picture(drawing: Drawing, cells: np.ndarray) -> ShearVelocityPicture:
    """`drawing`'s grid (`cells`) as the picture of its shear velocities (drawn_pictures')."""
    shear, compressional, density = drawn_pictures(drawing, cells, "shear_velocity")
    assert shear is not None and compressional is None and density is None
    return shear


def test_a_drawings_grid_is_a_picture_of_its_shear_velocities() -> None:
    positions_m, elevations_m = axes(SECTION)
    across_m, down_m = SECTION.cell_m

    picture = _shear_picture(SECTION, painted(SECTION, None))

    assert (picture.start_m, picture.end_m) == (
        positions_m[0] - across_m / 2,
        positions_m[-1] + across_m / 2,
    )
    assert picture.depth_m == elevations_m.size * down_m
    assert (picture.min_shear_velocity_m_per_s, picture.max_shear_velocity_m_per_s) == (100, 450)
    # Its values, a row a depth from the surface down, a column a position: what a page paints
    # and reads under the pointer.
    values = picture.shear_velocities_m_per_s
    assert values.shape == (elevations_m.size, positions_m.size) and np.isfinite(values).all()
    cavity_column = int(np.argmin(np.abs(positions_m - 5.0)))
    assert values[0, 0] == pytest.approx(150.0)
    assert values[round(1.5 / down_m), cavity_column] == pytest.approx(100.0)
    assert values[-1, 0] == pytest.approx(450.0)


def test_the_air_above_the_surface_and_the_cells_holding_nothing_hold_no_value() -> None:
    down_m = SECTION.cell_m[1]
    hill = SECTION.replace(surface=Interface(points_m=((0.0, 1.0), (10.0, 0.5))))
    values = _shear_picture(hill, painted(hill, None)).shear_velocities_m_per_s
    assert np.isnan(values[0, 0]) and np.isfinite(values[round(1.0 / down_m), 0])  # air above

    # The cavity's cells alone hold ground (as a background holding none would leave the rest).
    cells = painted(SECTION, None)
    cells[:, cells[0] != 100.0] = np.nan
    picture = _shear_picture(SECTION, cells)
    positions_m, _ = axes(SECTION)
    cavity_column = int(np.argmin(np.abs(positions_m - 5.0)))
    values = picture.shear_velocities_m_per_s
    assert np.isnan(values[0, 0])
    assert values[round(1.5 / down_m), cavity_column] == pytest.approx(100)
    assert (picture.min_shear_velocity_m_per_s, picture.max_shear_velocity_m_per_s) == (100, 100)


def test_a_grid_that_holds_nothing_has_no_range() -> None:
    picture = _shear_picture(SECTION, np.full_like(painted(SECTION, None), np.nan))

    assert (picture.min_shear_velocity_m_per_s, picture.max_shear_velocity_m_per_s) == (None, None)
    assert np.isnan(picture.shear_velocities_m_per_s).all()


def test_a_grid_whose_velocities_differ_by_a_floats_noise_holds_one() -> None:
    cells = painted(SECTION, None)
    cells[0] = 300.0
    # One cell a float's rounding off the others (as 0.1 + 0.2 is off 0.3): one velocity, its
    # least its greatest.
    cells[0, 0, 0] = 300.0 * (0.1 + 0.2) / 0.3
    picture = _shear_picture(SECTION, cells)
    assert picture.min_shear_velocity_m_per_s == picture.max_shear_velocity_m_per_s == 300.0

    # A margin and more off them: its greatest.
    cells[0, 0, 0] = 300.0 * (1 + 2 * PICTURE_MARGIN_FRACTION)
    picture = _shear_picture(SECTION, cells)
    assert picture.max_shear_velocity_m_per_s == cells[0, 0, 0]


def test_a_drawn_grounds_grid_is_a_picture_of_each_of_its_properties() -> None:
    ground = drawn_ground(SECTION, Path())

    shear, compressional, density = ground_pictures(ground.grid, SECTION.cell_m)

    # Its shear velocities as the drawing's grid is pictured; the others alike, each its range.
    assert shear == _shear_picture(SECTION, painted(SECTION, None))
    assert density is not None
    for picture in (compressional, density):
        assert (picture.start_m, picture.end_m, picture.depth_m) == (
            shear.start_m,
            shear.end_m,
            shear.depth_m,
        )
    assert (
        compressional.min_compressional_velocity_m_per_s,
        compressional.max_compressional_velocity_m_per_s,
    ) == (200, 900)
    assert (density.min_density_kg_per_m3, density.max_density_kg_per_m3) == (1_500, 2_000)
    assert compressional.compressional_velocities_m_per_s[0, 0] == pytest.approx(300.0)
    assert np.isfinite(compressional.compressional_velocities_m_per_s).all()
    assert density.densities_kg_per_m3[0, 0] == pytest.approx(1_800.0)
    assert density.densities_kg_per_m3[-1, 0] == pytest.approx(2_000.0)

    # A grid that holds no densities: none pictured.
    unknown = ground.grid.replace(densities_kg_per_m3=None)
    assert ground_pictures(unknown, SECTION.cell_m)[2] is None


def test_a_drawings_interfaces_are_drawn_whole_and_as_one_sees_them() -> None:
    interfaces = section_interfaces(SECTION)

    # The interface and the cavity as drawn, whole: what tells where a point lies.
    (interface_m,) = interfaces.drawn_interfaces_m
    assert interface_m[0].tolist() == [0.0, 2.0] and interface_m[-1].tolist() == [10.0, 2.0]
    (ring_m,) = interfaces.drawn_shapes_m
    np.testing.assert_allclose(np.hypot(*(ring_m - (5.0, 1.5)).T), 1.0)
    # As one sees them: the interface on each side of the cavity, which hides it, ending on its
    # outline; the cavity whole, a closed piece ending where it begins.
    (left_m, right_m), (ring,) = interfaces.interface_pieces_m[0], interfaces.shape_pieces_m[0]
    crossing_m = np.sqrt(1.0 - 0.5**2)
    assert left_m[0].tolist() == [0.0, 2.0] and right_m[-1].tolist() == [10.0, 2.0]
    np.testing.assert_allclose(
        (left_m[-1], right_m[0]), [[5.0 - crossing_m, 2.0], [5.0 + crossing_m, 2.0]], atol=0.01
    )
    assert (left_m[:, 1] == 2.0).all() and (right_m[:, 1] == 2.0).all()
    assert ring[0].tolist() == ring[-1].tolist()
    np.testing.assert_allclose(np.hypot(*(ring - (5.0, 1.5)).T), 1.0, atol=0.01)
    assert interfaces.drawn_surface_m is None and interfaces.drawn_water_table_m is None

    # A surface drawn: the interface's pieces still under it, the surface from the span's start.
    hill = SECTION.replace(surface=Interface(points_m=((0.0, 1.0), (10.0, 0.5))))
    surface_m = section_interfaces(hill).drawn_surface_m
    assert surface_m is not None and surface_m[0].tolist() == [0.0, 1.0]


def test_a_water_table_is_cut_where_it_passes_under_the_soils() -> None:
    sand = Layer(
        name="sand",
        material=Soil(soil=SoilType.SAND, coordination_number=9.0, non_slipping_fraction=1.0),
    )
    rock = Layer(name="rock", material=LAYERS[1].material)
    soils = SECTION.replace(
        layers=(sand, rock), shapes=(), water_table=WaterTable(points_m=((0.0, 3.0),))
    )
    # The rock rising from 4 m to 2 m: the table, level at 3 m, in the sand until the rock's top
    # passes it at 5 m, under the sand past there (in the rock, which stays dry).
    rising = soils.replace(interfaces=(Interface(points_m=((0.0, 4.0), (10.0, 2.0))),))
    wet, dry = section_interfaces(rising).water_table_pieces
    assert wet.in_soils and not dry.in_soils
    assert wet.points_m[0].tolist() == [0.0, 3.0] and dry.points_m[-1].tolist() == [10.0, 3.0]
    np.testing.assert_allclose(
        (wet.points_m[-1], dry.points_m[0]), [[5.0, 3.0]] * 2, atol=VERTEX_TOLERANCE_M
    )
    # A boulder in the sand, resting on the rock under it: the table at 2.75 m crosses it, dry
    # from its left side to its right.
    boulder = Rectangle(
        name="boulder", center_m=(5.0, 3.0), size_m=(2.0, 1.0), material=LAYERS[1].material
    )
    resting = soils.replace(
        interfaces=(Interface(points_m=((0.0, 3.0),)),),
        shapes=(boulder,),
        water_table=WaterTable(points_m=((0.0, 2.75),)),
    )
    pieces = section_interfaces(resting).water_table_pieces
    assert [piece.in_soils for piece in pieces] == [True, False, True]
    cuts_m = [
        (pieces[0].points_m[-1], pieces[1].points_m[0]),
        (pieces[1].points_m[-1], pieces[2].points_m[0]),
    ]
    np.testing.assert_allclose(
        cuts_m, [[[4.0, 2.75]] * 2, [[6.0, 2.75]] * 2], atol=VERTEX_TOLERANCE_M
    )
    assert all((piece.points_m[:, 1] == 2.75).all() for piece in pieces)
    # No water table, no piece of one.
    assert section_interfaces(SECTION).water_table_pieces == ()


def test_a_runs_view_is_thinned_and_scaled_to_the_percentile_of_what_it_shows() -> None:
    # A run's 7 frames of 30 rows by 50 columns, its one shot at 0 m (its waves along the profile
    # from it as along the profile), the air above row 2 NaN, its loudest -4 in the last frame's
    # horizontal motion (a source's near field): at most 200 points (every third row and column:
    # 10 by 17) and 3 frames (every third), divided by VIEW_CLIP_PERCENTILE's percentile of their
    # motion's size, the loudest then beyond 1.
    generator = np.random.default_rng(5)
    vertical, horizontal = generator.uniform(-1.0, 1.0, (2, 7, 30, 50)).astype(np.float32)
    vertical[:, :2] = np.nan
    horizontal[:, :2] = np.nan
    horizontal[6, 9, 3] = -4.0
    wavefield = Wavefield(
        positions_m=np.arange(50.0),
        elevations_m=-np.arange(30.0) / 2,
        times_s=np.arange(7) / 10,
        vertical_amplitudes=vertical,
        horizontal_amplitudes=horizontal,
        quantity="displacement",
    )

    # Its frame past its every point: all of it shown.
    frame_m = ((-10.0, 60.0), 20.0)
    view = run_waves_view(wavefield, (0.0,), *frame_m, max_point_count=200, max_frame_count=3)

    np.testing.assert_array_equal(view.positions_m, np.arange(0.0, 50.0, 3.0))
    np.testing.assert_array_equal(view.elevations_m, -np.arange(0.0, 30.0, 3.0) / 2)
    np.testing.assert_array_equal(view.times_s, [0.0, 0.3, 0.6])
    assert view.vertical_amplitudes.shape == (3, 10, 17)
    shown = (vertical[::3, ::3, ::3], horizontal[::3, ::3, ::3])
    level = float(np.nanpercentile(np.abs(shown), VIEW_CLIP_PERCENTILE))
    assert 0.9 < level < 1.0  # the uniform motion's, not the loudest point's
    np.testing.assert_allclose(view.vertical_amplitudes, shown[0] / level, rtol=1e-6)
    np.testing.assert_allclose(view.horizontal_amplitudes, shown[1] / level, rtol=1e-6)
    assert np.nanmin(view.horizontal_amplitudes) == pytest.approx(-4.0 / level)
    assert np.isnan(view.vertical_amplitudes[:, 0]).all()  # the air kept
    whole = run_waves_view(wavefield, (0.0,), *frame_m)  # within the counts: scaled alone
    level = float(np.nanpercentile(np.abs((vertical, horizontal)), VIEW_CLIP_PERCENTILE))
    assert whole.times_s.size == 7 and whole.positions_m.size == 50
    np.testing.assert_allclose(whole.vertical_amplitudes, vertical / level, rtol=1e-6)
    with pytest.raises(ValueError, match="must be at least 1"):
        run_waves_view(wavefield, (0.0,), *frame_m, max_frame_count=0)
    with pytest.raises(ValueError, match="at least one shot"):
        run_waves_view(wavefield, (), *frame_m)


def test_a_runs_view_shows_what_its_shots_show_of_the_frame_and_the_points_just_past() -> None:
    # A run's waves from its shot over its section, far wider and deeper than the frame they are
    # shown in (20.5 to 40.5 m, 10.2 m down), its shots at 25 and 35 m: what either shows of the
    # frame, its columns from 20.5 - 35 to 40.5 - 25 m from the shot (-15 to 16 m), its rows down
    # to 11 m, each edge's nearest point past it kept (its cell straddles the edge), scaled to
    # what they show.
    amplitudes = np.arange(5 * 51 * 101, dtype=np.float32).reshape(5, 51, 101)
    wavefield = Wavefield(
        positions_m=np.arange(-50.0, 51.0),
        elevations_m=-np.arange(51.0),
        times_s=np.arange(5) / 10,
        vertical_amplitudes=amplitudes,
        horizontal_amplitudes=-amplitudes,
        quantity="displacement",
    )

    view = run_waves_view(wavefield, (25.0, 35.0), (20.5, 40.5), 10.2)

    np.testing.assert_array_equal(view.positions_m, np.arange(-15.0, 17.0))
    np.testing.assert_array_equal(view.elevations_m, -np.arange(12.0))
    shown = amplitudes[:, :12, 35:67]
    level = float(np.nanpercentile(np.abs((shown, -shown)), VIEW_CLIP_PERCENTILE))
    np.testing.assert_allclose(view.vertical_amplitudes, shown / level, rtol=1e-6)
    # Thinned as one shot's waves over the frame would be (22 by 12 points to at most 60: every
    # third), what both show with them: 11 by 4.
    thinned = run_waves_view(wavefield, (25.0, 35.0), (20.5, 40.5), 10.2, max_point_count=60)
    np.testing.assert_array_equal(thinned.positions_m, np.arange(-15.0, 17.0, 3.0))
    np.testing.assert_array_equal(thinned.elevations_m, -np.arange(0.0, 12.0, 3.0))


# Two columns of three layers, a soft and a stiff one, and a fault between them at x = 10 m.
SOFT = layered((2.0, 4.0, 10.0), (150.0, 250.0, 600.0), (400.0, 600.0, 1_400.0), (1_700.0, 1_800.0, 2_000.0))  # fmt: skip
STIFF = layered((3.0, 5.0, 10.0), (300.0, 450.0, 900.0), (700.0, 1_000.0, 1_900.0), (1_800.0, 1_900.0, 2_100.0))  # fmt: skip
FAULT = ProfileGround(
    change=LateralChange.FAULT, left=SOFT, right=STIFF, change_start_m=10.0, change_end_m=10.0
)
WAVELET = BandWavelet(min_frequency_hz=8.0, max_frequency_hz=40.0)
# Twelve receivers a metre apart from 0, on the surface, as a profile's helpers give them.
RECEIVERS_M = tuple(float(x) for x in range(12))
ON_THE_SURFACE_M = (0.0,) * 12
AXISYMMETRIC = Specfem2D(geometry="axisymmetric", source_type="vertical")
PLANE_STRAIN = Specfem2D(geometry="plane_strain", source_type="vertical")
STACEY = PLANE_STRAIN.replace(absorbing_boundary="stacey")
SETTINGS = pytest.mark.parametrize(
    "settings", [AXISYMMETRIC, PLANE_STRAIN, STACEY], ids=["axisymmetric", "plane_strain", "stacey"]
)


def _layers(mesh: Mesh) -> tuple[float, float, float]:
    """Where `mesh`'s C-PML begins: the innermost x of its layers along x on the left and on the
    right of the shot (-inf on the left of a side's), and the top of its layers along z."""
    codes = np.zeros(len(mesh.element_nodes), dtype=np.int64)
    codes[mesh.pml_regions[:, 0]] = mesh.pml_regions[:, 1]
    along_x = mesh.node_positions_m[mesh.element_nodes[np.isin(codes, (1, 3))]][..., 0]
    along_z = mesh.node_positions_m[mesh.element_nodes[np.isin(codes, (2, 3))]][..., 1]
    left = along_x[along_x.max(axis=1) < 0]
    return (
        float(left.max()) if left.size else -np.inf,
        float(along_x[along_x.min(axis=1) > 0].min()),
        float(along_z.max()),
    )


@SETTINGS
def test_a_level_layers_domain_is_its_runs_mesh_a_folded_ones_both_sides(
    settings: Specfem2D,
) -> None:
    # SOFT under a shot at 3 m among 12 receivers from 0 m. Under C-PML, or spun about the shot, one
    # run of a side of it (a ground the same all along): its domain that side's mesh joined to its
    # mirror about the shot. Under Stacey's condition, which would send the shot's waves back where
    # a folded run's other side stands, the shot is a run of its own: its domain that run's mesh.
    (domain,) = shot_domains(SOFT, [3.0], [0.0], RECEIVERS_M, ON_THE_SURFACE_M, WAVELET, settings)

    plans, _ = shot_runs(SOFT, [3.0], [0.0], np.array(RECEIVERS_M), np.zeros(12), settings)
    mesh = run_mesh(plans[0], WAVELET, settings)
    nodes_x_m = mesh.node_positions_m[:, 0]
    assert domain.bottom_m == pytest.approx(float(mesh.node_positions_m[:, 1].min()))
    if settings.absorbing_boundary == "c-pml":
        reach_m = float(nodes_x_m.max())
        assert (domain.left_m, domain.right_m) == pytest.approx((3.0 - reach_m, 3.0 + reach_m))
        _, right_layer_m, bottom_layer_m = _layers(mesh)
        assert (domain.absorbing_left_m, domain.absorbing_right_m, domain.absorbing_bottom_m) == (
            pytest.approx((3.0 - right_layer_m, 3.0 + right_layer_m, bottom_layer_m))
        )
        np.testing.assert_allclose(
            domain.half_space_top_m, [[domain.left_m, -6.0], [3.0, -6.0], [domain.right_m, -6.0]]
        )
    else:  # Stacey's condition: no layer, its edges the domain's
        assert (domain.left_m, domain.right_m) == pytest.approx(
            (3.0 + float(nodes_x_m.min()), 3.0 + float(nodes_x_m.max()))
        )
        assert (domain.absorbing_left_m, domain.absorbing_right_m, domain.absorbing_bottom_m) == (
            pytest.approx((domain.left_m, domain.right_m, domain.bottom_m))
        )
        np.testing.assert_allclose(
            domain.half_space_top_m, [[domain.left_m, -6.0], [domain.right_m, -6.0]]
        )


def test_a_shots_mesh_is_drawn_each_edge_once_the_cpmls_own_apart() -> None:
    # SOFT under a shot at 3 m before 12 receivers: its run's mesh, one side of the shot.
    plans, _ = shot_runs(SOFT, [3.0], [0.0], np.array(RECEIVERS_M), np.zeros(12), PLANE_STRAIN)
    mesh = run_mesh(plans[0], WAVELET, PLANE_STRAIN)
    sides = [
        {frozenset(pair) for pair in zip(nodes, nodes[1:] + nodes[:1], strict=True)}
        for nodes in mesh.element_nodes.tolist()
    ]
    layers = set(mesh.pml_regions[:, 0].tolist())
    every = set().union(*sides)
    held = set().union(*(edges for element, edges in enumerate(sides) if element not in layers))

    lines = mesh_lines(mesh, 3.0, PLANE_STRAIN.absorbing_boundary)

    # Its nodes along the profile from the shot, in depth; each edge once, those the C-PML's
    # elements alone hold apart (an edge between the layers and the rest plain).
    expected_m = np.column_stack((3.0 + mesh.node_positions_m[:, 0], -mesh.node_positions_m[:, 1]))
    np.testing.assert_allclose(lines.positions_m, expected_m, atol=5e-4)
    plain = [frozenset(edge) for edge in lines.plain_edges.tolist()]
    absorbing = [frozenset(edge) for edge in lines.absorbing_edges.tolist()]
    assert len(plain) + len(absorbing) == len(every) and set(plain) | set(absorbing) == every
    assert set(plain) == held and absorbing and set(absorbing) == every - held
    # Under Stacey's condition the layers are plain elements: every edge plain.
    stacey = mesh_lines(mesh, 3.0, STACEY.absorbing_boundary)
    assert len(stacey.plain_edges) == len(every) and not len(stacey.absorbing_edges)


def test_a_spun_runs_mesh_is_drawn_both_sides_of_its_shot_the_profiles_receivers_on_it() -> None:
    # SOFT spun about a shot at 14 m past 12 receivers (0 to 11 m), all on its near side: its run,
    # one side of the shot (r from 0), drawn as the Drawing page draws it, with that side's mirror
    # across the shot, the receivers on it.
    plans, run_rows = shot_runs(
        SOFT, [14.0], [0.0], np.array(RECEIVERS_M), np.zeros(12), AXISYMMETRIC
    )
    (run,) = meshed_runs(plans, run_rows, WAVELET, AXISYMMETRIC)
    mesh = run.mesh
    node_count, element_count = len(mesh.node_positions_m), len(mesh.element_nodes)

    drawn = run_mesh_view(run, [14.0], RECEIVERS_M, ON_THE_SURFACE_M, ((0.0, 20.0), 10.0))

    # The side, then its mirror across the shot: nodes, elements (each counterclockwise, as a
    # Mesh's: the mirror's corners turned back) and their Vs, the C-PML's.
    r_m, z_m = mesh.node_positions_m.T
    side_m = np.column_stack((14.0 + r_m, -z_m))
    mirror_m = np.column_stack((14.0 - r_m, -z_m))
    np.testing.assert_allclose(drawn.lines.positions_m, np.vstack((side_m, mirror_m)), atol=5e-4)
    np.testing.assert_array_equal(
        drawn.element_nodes,
        np.vstack((mesh.element_nodes, mesh.element_nodes[:, [1, 0, 3, 2]] + node_count)),
    )
    corners_m = np.asarray(drawn.lines.positions_m)[np.asarray(drawn.element_nodes)]
    x_m, up_m = corners_m[..., 0], -corners_m[..., 1]
    turns_m2 = (x_m * np.roll(up_m, -1, axis=1) - np.roll(x_m, -1, axis=1) * up_m).sum(axis=1)
    assert (turns_m2 > 0).all()
    np.testing.assert_allclose(
        drawn.shear_velocities_m_per_s, np.tile(center_values(mesh.shear_velocities_m_per_s), 2)
    )
    layers = np.sort(mesh.pml_regions[:, 0])
    np.testing.assert_array_equal(
        drawn.absorbing_elements, np.concatenate((layers, layers + element_count))
    )
    # Its span and its top either side of the shot, the receivers where they stand, on it.
    reach_m = float(r_m.max())
    assert drawn.span_m == pytest.approx((14.0 - reach_m, 14.0 + reach_m), abs=1e-3)
    top_m = np.asarray(drawn.surface_m)
    assert (top_m[0, 0], top_m[-1, 0]) == pytest.approx((14.0 - reach_m, 14.0 + reach_m), abs=1e-3)
    np.testing.assert_allclose(
        drawn.receiver_positions_m, np.column_stack((RECEIVERS_M, ON_THE_SURFACE_M)), atol=1e-3
    )
    assert np.asarray(drawn.shot_positions_m)[0] == pytest.approx((14.0, 0.0), abs=1e-3)


def test_a_changing_grounds_shots_domains_are_their_sections_its_half_spaces_top_the_deepest_boundary() -> (
    None
):
    # A fault at 10 m, SOFT on its left (its half-space from 6 m down), STIFF on its right (8 m):
    # a section's run around each shot, its domain that section's, the half-space's top stepping
    # down at the fault.
    shots_m = [-2.0, 13.0]

    domains = shot_domains(
        FAULT, shots_m, [0.0, 0.0], RECEIVERS_M, ON_THE_SURFACE_M, WAVELET, PLANE_STRAIN
    )

    plans, _ = shot_runs(
        FAULT, shots_m, [0.0, 0.0], np.array(RECEIVERS_M), np.zeros(12), PLANE_STRAIN
    )
    for domain, plan, shot_m in zip(domains, plans, shots_m, strict=True):
        mesh = run_mesh(plan, WAVELET, PLANE_STRAIN)
        x_m, z_m = mesh.node_positions_m.T
        assert (domain.left_m, domain.right_m, domain.bottom_m) == pytest.approx(
            (shot_m + x_m.min(), shot_m + x_m.max(), z_m.min())
        )
        left_layer_m, right_layer_m, bottom_layer_m = _layers(mesh)
        assert (domain.absorbing_left_m, domain.absorbing_right_m, domain.absorbing_bottom_m) == (
            pytest.approx((shot_m + left_layer_m, shot_m + right_layer_m, bottom_layer_m))
        )
        np.testing.assert_allclose(
            domain.half_space_top_m,
            [[domain.left_m, -6.0], [10.0, -6.0], [10.0, -8.0], [domain.right_m, -8.0]],
        )
    with pytest.raises(ValueError, match="needs plane strain"):
        shot_domains(
            FAULT, shots_m, [0.0, 0.0], RECEIVERS_M, ON_THE_SURFACE_M, WAVELET, AXISYMMETRIC
        )


def test_a_drawn_ground_is_framed_by_its_drawing() -> None:
    # Its span and depth, wherever its profile's receivers and shots stand.
    ground = drawn_ground(SECTION, Path())
    assert ground_frame(ground, (-5.0, *RECEIVERS_M, 40.0)) == (SECTION.span_m, SECTION.depth_m)


def test_a_ground_not_drawn_is_framed_by_its_profile_and_its_deepest_change() -> None:
    # Over the receivers and a shot 2 m before them (13 m), the fault at x 10 m within, and a
    # twentieth of that past each end (the end shots whole): down to half as deep again past its
    # deepest change (the stiff side's second interface, 8 m down).
    span_m, depth_m = ground_frame(FAULT, (*RECEIVERS_M, -2.0))
    assert (span_m, depth_m) == (pytest.approx((-2.65, 11.65)), 12.0)
    # Where it changes past the profile, framed too: a channel of the stiff ground from 15 to 20 m.
    channel = FAULT.replace(change=LateralChange.CHANNEL, change_start_m=15.0, change_end_m=20.0)
    assert ground_frame(channel, RECEIVERS_M) == (pytest.approx((-1.0, 21.0)), 12.0)
    assert ground_frame(channel.replace(right=SOFT), RECEIVERS_M)[1] == 9.0
    # A ground that changes nowhere under its surface: down half the frame's length.
    half_space = layered((1_000.0,), (300.0,), (600.0,), (1_800.0,))
    assert ground_frame(half_space, RECEIVERS_M) == (
        pytest.approx((-0.55, 11.55)),
        pytest.approx(6.05),
    )
    # A ground risen above elevation 0, where every section PAC draws begins: refused.
    risen = SOFT.replace(position=Coordinate(x_m=0.0, y_m=0.0, z_m=2.0))
    with pytest.raises(ValueError, match="above elevation 0"):
        ground_frame(risen, RECEIVERS_M)


def test_a_ground_not_drawn_is_gridded_over_its_frame_as_sigpipe_grids_a_ground() -> None:
    grid, cell_m = shown_grid(FAULT, (0.0, 11.0), 12.0)

    # VIEW_POSITION_COUNT columns from the frame's start to its end, VIEW_ELEVATION_COUNT rows from
    # elevation 0 down to its depth: sigpipe's ground_grid there.
    down_m = 12.0 / VIEW_ELEVATION_COUNT
    assert cell_m == pytest.approx((11.0 / (VIEW_POSITION_COUNT - 1), down_m))
    sampled = ground_grid(FAULT, np.linspace(0.0, 11.0, VIEW_POSITION_COUNT), down_m, 12.0)
    assert grid.elevations_m.size == VIEW_ELEVATION_COUNT
    for name in (
        "positions_m",
        "elevations_m",
        "shear_velocities_m_per_s",
        "compressional_velocities_m_per_s",
        "densities_kg_per_m3",
    ):
        np.testing.assert_array_equal(getattr(grid, name), getattr(sampled, name))
    # The soft side's top layer left of the fault, the stiff side's right of it.
    assert grid.shear_velocities_m_per_s[[0, -1], 0].tolist() == [150.0, 300.0]


def test_a_ground_not_drawn_is_pictured_over_its_frame() -> None:
    grid, cell_m = shown_grid(FAULT, (0.0, 11.0), 12.0)

    shear, compressional, density = ground_pictures(grid, cell_m)

    # A pixel a cell, each column centred on its position, its rows from elevation 0 down.
    across_m = cell_m[0]
    for picture in (shear, compressional, density):
        assert picture is not None
        assert (picture.start_m, picture.end_m, picture.depth_m) == pytest.approx(
            (-across_m / 2, 11.0 + across_m / 2, 12.0)
        )
    assert (shear.min_shear_velocity_m_per_s, shear.max_shear_velocity_m_per_s) == (150, 900)
    assert (
        compressional.min_compressional_velocity_m_per_s,
        compressional.max_compressional_velocity_m_per_s,
    ) == (400, 1_900)
    assert density is not None
    assert (density.min_density_kg_per_m3, density.max_density_kg_per_m3) == (1_700, 2_100)
    values = shear.shear_velocities_m_per_s
    assert values.shape == (VIEW_ELEVATION_COUNT, VIEW_POSITION_COUNT) and np.isfinite(values).all()


def test_a_ground_not_drawn_is_drawn_as_its_boundaries() -> None:
    interfaces = ground_interfaces(FAULT, (0.0, 11.0), 12.0)

    # Each of its boundaries an interface of one piece, in depth (the soft side's 2 and 6 m down
    # to the fault, the stiff side's 3 and 8 m after it), then the fault's line from the surface
    # down to the frame's bottom.
    bounds = boundaries(FAULT, 0.0, 11.0)
    assert len(bounds.interfaces) == 4
    assert [len(pieces) for pieces in interfaces.interface_pieces_m] == [1] * 5
    for (piece,), interface in zip(interfaces.interface_pieces_m, bounds.interfaces, strict=False):
        np.testing.assert_allclose(piece, interface.points_m * (1.0, -1.0))
    np.testing.assert_allclose(interfaces.interface_pieces_m[-1][0], [[10.0, 0.0], [10.0, 12.0]])
    assert interfaces.drawn_surface_m is not None
    np.testing.assert_allclose(interfaces.drawn_surface_m, [[0.0, 0.0], [11.0, 0.0]])
    # No drawing: no interface as drawn, no shape, no water table.
    assert (
        interfaces.drawn_interfaces_m
        == interfaces.drawn_shapes_m
        == interfaces.shape_pieces_m
        == ()
    )
    assert interfaces.drawn_water_table_m is None


# Columns and a fault, whose boundaries a mesh follows (sigpipe's regions.boundaries).
THIN = layered(
    thicknesses_m=(2.0, 1_000.0),
    shear_velocities_m_per_s=(150.0, 450.0),
    compressional_velocities_m_per_s=(300.0, 900.0),
    densities_kg_per_m3=(1_800.0, 2_000.0),
)
THICKER = layered(
    thicknesses_m=(5.0, 1_000.0),
    shear_velocities_m_per_s=(170.0, 450.0),
    compressional_velocities_m_per_s=(340.0, 900.0),
    densities_kg_per_m3=(1_800.0, 2_000.0),
)
THREE = layered(
    thicknesses_m=(2.0, 3.0, 1_000.0),
    shear_velocities_m_per_s=(300.0, 120.0, 500.0),
    compressional_velocities_m_per_s=(600.0, 300.0, 1_000.0),
    densities_kg_per_m3=(1_900.0, 1_700.0, 2_000.0),
)


def _fault(change: LateralChange = LateralChange.FAULT, end_m: float = 12.3) -> ProfileGround:
    return ProfileGround(
        change=change,
        left=THIN.column(0.0),
        right=THICKER.column(0.0),
        change_start_m=12.3,
        change_end_m=end_m,
    )


def test_the_half_spaces_top_is_the_deepest_boundary_at_each_x() -> None:
    # A column's deepest interface; each side of a fault its own, a step at the fault; a section's
    # deepest under each column, a step between them; a grid's deepest change (no boundary inside
    # it).
    column = THREE.replace(position=Coordinate(x_m=0.0, y_m=0.0, z_m=1.5))
    np.testing.assert_array_equal(
        half_space_top(boundaries(column, -10.0, 30.0)), [[-10.0, -3.5], [30.0, -3.5]]
    )
    np.testing.assert_array_equal(
        half_space_top(boundaries(_fault(), 0.0, 40.0)),
        [[0.0, -2.0], [12.3, -2.0], [12.3, -5.0], [40.0, -5.0]],
    )
    section = VelocitySection(
        models=tuple(
            model.replace(position=Coordinate(x_m=x_m, y_m=0.0, z_m=z_m))
            for model, x_m, z_m in ((THREE, 0.0, 0.0), (THIN, 20.0, 3.0))
        )
    )
    np.testing.assert_array_equal(
        half_space_top(boundaries(section, -5.0, 30.0)),
        [[-5.0, -5.0], [10.0, -5.0], [10.0, 1.0], [30.0, 1.0]],
    )
    # A grid's cells, which its mesh reads by the point, change down to 2 m: its half-space's top
    # is there, below which nothing changes.
    grid = ground_grid(THIN, np.arange(0.0, 21.0), 0.25, 8.0)
    np.testing.assert_array_equal(
        half_space_top(boundaries(grid, 0.0, 20.0)), [[0.0, -2.0], [20.0, -2.0]]
    )


def test_a_closed_body_is_no_top_of_the_half_space_and_a_bent_boundary_is_followed() -> None:
    # A body under a boundary bending down from -2 m to -4 m between x = 5 and 15 m, then a short
    # one deeper from 15 to 20 m: the deepest open one at each x, the surface past them.
    bounds = Boundaries(
        surface=Boundary(points_m=np.array([[0.0, 0.0], [25.0, 0.0]])),
        interfaces=(
            Boundary(points_m=np.array([[0.0, -2.0], [5.0, -2.0], [15.0, -4.0], [20.0, -4.0]])),
            Boundary(points_m=np.array([[15.0, -6.0], [20.0, -6.0]])),
            Boundary(points_m=np.array([[8.0, -9.0], [9.0, -10.0], [8.0, -11.0]]), closed=True),
        ),
        verticals_m=np.zeros((0, 2)),
        deepest_elevation_m=-11.0,
    )
    np.testing.assert_array_equal(
        half_space_top(bounds),
        [[0.0, -2.0], [5.0, -2.0], [15.0, -4.0], [15.0, -6.0], [20.0, -6.0], [20.0, 0.0],
         [25.0, 0.0]],
    )  # fmt: skip


def test_a_boundary_ending_a_float_noise_past_another_makes_no_step_of_its_own() -> None:
    # A boundary at -2 m ending where another at -6 m begins, as positions computed give it: past
    # it by much less than sigpipe's VERTEX_TOLERANCE_M, which is one vertex.
    noise_m = VERTEX_TOLERANCE_M / 100
    bounds = Boundaries(
        surface=Boundary(points_m=np.array([[0.0, 0.0], [25.0, 0.0]])),
        interfaces=(
            Boundary(points_m=np.array([[0.0, -2.0], [15.0 + noise_m, -2.0]])),
            Boundary(points_m=np.array([[15.0, -6.0], [25.0, -6.0]])),
        ),
        verticals_m=np.zeros((0, 2)),
        deepest_elevation_m=-6.0,
    )
    np.testing.assert_allclose(
        half_space_top(bounds),
        [[0.0, -2.0], [15.0, -2.0], [15.0, -6.0], [25.0, -6.0]],
        atol=VERTEX_TOLERANCE_M,
    )


def _stream(sample_count: int = 200) -> Stream:
    """Five traces of a 20 Hz sine on a profile of five receivers, the n-th n times the first."""
    times_s = np.arange(sample_count) / 500.0
    amplitudes = np.sin(2 * np.pi * 20.0 * times_s)[None, :] * np.arange(1.0, 6.0)[:, None]
    receivers = tuple(Coordinate(x_m=float(x_m), y_m=0.0, z_m=0.0) for x_m in range(5))
    acquisition = LinearAcquisition(
        source=Coordinate(x_m=-1.0, y_m=0.0, z_m=0.0), receivers=receivers
    )
    return Stream(
        amplitudes=amplitudes, times_s=times_s, sampling_frequency_hz=500.0, acquisition=acquisition
    )


def test_a_gather_view_keeps_one_sample_in_n_scaled_by_trace() -> None:
    stream = _stream(1_000)
    view = gather_view(stream, max_sample_count=800, per_trace=True)
    assert GATHER_SAMPLES == 1_200
    assert view.sample_count == 500
    assert np.allclose(np.abs(view.amplitudes).max(axis=1), 1.0)
    # The times of the samples kept, and the sampling they make.
    np.testing.assert_array_equal(view.times_s, stream.times_s[::2])
    assert view.sampling_frequency_hz == pytest.approx(stream.sampling_frequency_hz / 2)


def test_a_gather_view_scaled_whole_keeps_its_traces_ratios() -> None:
    view = gather_view(_stream(), max_sample_count=800, per_trace=False)
    peaks = np.abs(view.amplitudes).max(axis=1)
    assert view.sample_count == 200  # under the most kept: all of them
    assert peaks.max() == pytest.approx(1.0)
    assert np.allclose(peaks / peaks[0], np.arange(1.0, 6.0))


def test_a_gather_view_filters_what_the_fewer_samples_would_alias() -> None:
    # One sample in two of a gather at 500 Hz keeps up to 125 Hz: a 200 Hz tone, which taking
    # every second sample would fold onto 50 Hz at full strength, is filtered away; a 20 Hz one
    # stays (the middle of the traces, the filter's ends apart).
    times_s = np.arange(1_000) / 500.0
    tones_hz = (20.0, 200.0, 20.0, 200.0, 20.0)
    amplitudes = np.array([np.sin(2 * np.pi * tone_hz * times_s) for tone_hz in tones_hz])
    stream = _stream(1_000).replace(amplitudes=amplitudes)

    view = gather_view(stream, max_sample_count=800, per_trace=False)

    middle = np.abs(view.amplitudes[:, 100:-100]).max(axis=1)
    assert view.sample_count == 500
    assert middle[[0, 2, 4]].min() > 0.95  # the 20 Hz tone kept
    assert middle[[1, 3]].max() < 0.02  # the 200 Hz tone filtered away...
    assert np.abs(stream.amplitudes[1, ::2][100:-100]).max() > 0.95  # ...where taking keeps it


def test_a_dead_trace_stays_flat_in_a_gather_view() -> None:
    stream = _stream()
    amplitudes = stream.amplitudes.copy()
    amplitudes[2] = 0.0
    view = gather_view(stream.replace(amplitudes=amplitudes), max_sample_count=800, per_trace=True)
    assert np.isfinite(view.amplitudes).all()
    assert not view.amplitudes[2].any()


def test_a_trace_with_gaps_is_taken_as_without_signal_there_whatever_the_scaling() -> None:
    stream = _stream()
    gaps = stream.amplitudes.copy()
    gaps[2, 10:20] = np.nan
    zeros = stream.amplitudes.copy()
    zeros[2, 10:20] = 0.0

    for per_trace in (True, False):
        view = gather_view(
            stream.replace(amplitudes=gaps), max_sample_count=800, per_trace=per_trace
        )
        as_zeros = gather_view(
            stream.replace(amplitudes=zeros), max_sample_count=800, per_trace=per_trace
        )
        assert np.isfinite(view.amplitudes).all()
        assert np.abs(view.amplitudes).max() == pytest.approx(1.0)  # the gather is not blanked
        np.testing.assert_array_equal(view.amplitudes, as_zeros.amplitudes)


def test_a_gather_without_samples_has_an_empty_view() -> None:
    view = gather_view(_stream(0), max_sample_count=800, per_trace=True)
    assert (view.trace_count, view.sample_count) == (5, 0)


def test_a_gather_view_keeping_no_sample_is_refused() -> None:
    with pytest.raises(ValueError, match=r"max_sample_count must be at least 1\. Got 0\."):
        gather_view(_stream(), max_sample_count=0, per_trace=True)


def _column(layer_count: int) -> VelocityModel:
    """Layers 1 m thick, their Vs rising a layer, over a half-space drawn to 0 m."""
    return VelocityModel(
        thicknesses_m=np.append(np.ones(layer_count - 1), 0.0),
        shear_velocities_m_per_s=100.0 + np.arange(layer_count),
        compressional_velocities_m_per_s=400.0 + np.arange(layer_count),
        position=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
    )


def _spread(depth_count: int) -> ShearVelocitySpread:
    """A spread 90 to 110 m/s about 100 m/s, its low rising with depth, at depths 0.5 m apart."""
    return ShearVelocitySpread(
        depths_m=0.5 * (1.0 + np.arange(depth_count)),
        low_shear_velocities_m_per_s=90.0 + np.arange(depth_count),
        median_shear_velocities_m_per_s=np.full(depth_count, 100.0),
        high_shear_velocities_m_per_s=np.full(depth_count, 110.0),
    )


def test_a_column_within_the_points_a_view_draws_is_kept_whole() -> None:
    column, spread = _column(30), _spread(60)

    thinned = thinned_column(column, spread)

    assert COLUMN_POINT_COUNT == 400
    np.testing.assert_array_equal(thinned.top_depths_m, column.top_depths_m)
    np.testing.assert_array_equal(thinned.shear_velocities_m_per_s, column.shear_velocities_m_per_s)
    np.testing.assert_array_equal(thinned.spread_depths_m, spread.depths_m)
    np.testing.assert_array_equal(
        thinned.spread_low_shear_velocities_m_per_s, spread.low_shear_velocities_m_per_s
    )
    np.testing.assert_array_equal(
        thinned.spread_high_shear_velocities_m_per_s, spread.high_shear_velocities_m_per_s
    )
    np.testing.assert_array_equal(thinned.relative_uncertainties, spread.uncertainties())


def test_a_longer_column_keeps_one_point_in_n_and_its_last() -> None:
    column, spread = _column(1_000), _spread(1_000)

    thinned = thinned_column(column, spread, max_point_count=100)

    # One in ten (the least that keeps at most 100), and the half-space's top as the 1_000th.
    kept = [*range(0, 1_000, 10), 999]
    assert len(kept) == 101
    np.testing.assert_array_equal(thinned.top_depths_m, column.top_depths_m[kept])
    np.testing.assert_array_equal(thinned.shear_velocities_m_per_s, 100.0 + np.array(kept))
    np.testing.assert_array_equal(thinned.spread_depths_m, spread.depths_m[kept])
    np.testing.assert_array_equal(
        thinned.spread_low_shear_velocities_m_per_s, 90.0 + np.array(kept)
    )
    np.testing.assert_array_equal(thinned.relative_uncertainties, spread.uncertainties()[kept])


def test_a_column_whose_last_point_is_one_in_n_has_it_once() -> None:
    thinned = thinned_column(_column(991), _spread(991), max_point_count=100)

    # 991 points, one in 10: the last, at 990 m, is one of them.
    assert thinned.top_depths_m.size == thinned.spread_depths_m.size == 100
    assert thinned.top_depths_m[-1] == pytest.approx(990.0)


def test_a_column_keeping_no_point_is_refused() -> None:
    with pytest.raises(ValueError, match=r"max_point_count must be at least 1\. Got 0\."):
        thinned_column(_column(3), _spread(3), max_point_count=0)


def test_a_ground_not_drawn_is_shown_on_pacs_view_sizes() -> None:
    # The columns and elevations a ground not drawn is shown on: what a page's view holds, PAC's
    # choice.
    assert (VIEW_POSITION_COUNT, VIEW_ELEVATION_COUNT) == (600, 200)
