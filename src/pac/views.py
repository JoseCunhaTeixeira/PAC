"""What PAC's pages draw that sigpipe does not give, computed for them: PAC's one module that
computes, sigpipe computing the rest. The Modeling app's:

- A source's wavelet as a display plots it (wavelet_plot): in time and its amplitude spectrum.
- A run's waves as a display plays its shots' (run_waves_view): over what its shots show of the
  frame they are shown in, thinned, scaled to a percentile.
- A drawn section's grid as the picture of the property its page shows (drawn_pictures), and a
  ground's grid as a picture of each of its properties (ground_pictures): a drawn ground's own, or
  one not drawn sampled over the frame it is shown in.
- The interfaces of a drawing as a page draws them (section_interfaces): those between its layers
  and its shapes' outlines as drawn and what one sees of them, its surface, its water table; its
  soils as a page names and colours them (drawn_soils).
- The frame a profile's ground is shown in (ground_frame: a drawing's own; a ground not drawn's over
  its profile, down past its deepest change); a ground not drawn (a profile modeled by code: a
  column, a changing ground, a grid's or a section's file) on a grid there (shown_grid: sigpipe's
  ground_grid, VIEW_POSITION_COUNT columns and VIEW_ELEVATION_COUNT rows) and its boundaries as
  interfaces (ground_interfaces: sigpipe's boundaries).
- Where each of a profile's shots' runs meshes the ground (shot_domains), from its run's layout
  (sigpipe's shots.run_layout, mesh.mesh_layout: no Gmsh, no run), placed along the profile at the
  shot: cheap enough to ask as the ground is drawn.
- A shot's mesh as lines along the profile (mesh_lines): its elements' edges, each once, those only
  its C-PML's elements hold apart; a modeled profile's run's mesh as Visualization draws it
  (run_mesh_view): its lines, each element's Vs, its absorbing layers or edges, its source and
  stations. Both draw an axisymmetric run's side with its mirror across the shot (_drawn_mesh),
  as the run spins it.

A shot's domain:

- The outline is the mesh's: from its left side to its right, down to its bottom under the
  ground's surface. A run of one side of the shot (folded: axisymmetric, or a ground the same all
  along) covers its other side by its mirror: the domain is the side's outline joined to its
  mirror about the shot, as the shot's waves are (sigpipe's wavefields).
- Under C-PML, the absorbing layers lie from the outline in to where they begin on the left, on
  the right and at the bottom (mesh_layout's left_pml_m, right_pml_m and pml_top_m); under
  Stacey's condition or free edges there is no layer: the absorbing edges are the outline.
- The half-space's top is the deepest boundary the mesh follows at each x along the outline
  (half_space_top over the layout's boundaries).

Processing's:

- A gather as a person sees it (gather_view): resampled to at most GATHER_SAMPLES samples a
  trace, scaled to its largest value.
- A shear velocity column thinned to the points a view draws (thinned_column)."""

import itertools
import math
from collections.abc import Sequence

import numpy as np
from scipy.signal import resample_poly
from sigpipe.algorithms.forward.waveform.fullwave.runs import run_places
from sigpipe.algorithms.forward.waveform.fullwave.shots import run_layout, shot_runs
from sigpipe.algorithms.grounds.drawing.columns import (
    BACKGROUND,
    column_positions_m,
    owner_materials,
)
from sigpipe.algorithms.grounds.drawing.interfaces import drawn_depths_m, drawn_points_m
from sigpipe.algorithms.grounds.drawing.picture import cell_owners, owners
from sigpipe.algorithms.grounds.drawing.pieces import visible_pieces
from sigpipe.algorithms.grounds.regions import boundaries
from sigpipe.algorithms.grounds.sections.velocity import ground_grid
from sigpipe.applications.profile.modeling import Recording
from sigpipe.figures.style import soil_colors
from sigpipe.objects.forward.mesh import Mesh, MeshedRun, MeshLayout, RunPlan, center_values
from sigpipe.objects.forward.modeling import AbsorbingBoundary, Specfem2D
from sigpipe.objects.forward.wavefield import Wavefield
from sigpipe.objects.forward.wavelet import Wavelet, wavelet_at
from sigpipe.objects.grounds.boundaries import VERTEX_TOLERANCE_M, Boundaries, Boundary
from sigpipe.objects.grounds.drawing import Drawing, DrawnGround, ModeledGround
from sigpipe.objects.grounds.petro_model import Soil, soil_name
from sigpipe.objects.grounds.velocity_model import VelocityGrid, VelocityModel
from sigpipe.objects.inversion.inversion import ShearVelocitySpread
from sigpipe.objects.records.stream import Stream, span_sample_count

from pac.models.modeling import (
    CompressionalVelocityPicture,
    DensityPicture,
    GridPicture,
    MeshLines,
    RunMesh,
    SectionInterfaces,
    ShearVelocityPicture,
    ShotDomain,
    Shown,
    WaterTablePiece,
    WaveletPlot,
)
from pac.models.visualization import ThinnedColumn

# A plot's points in time and in frequency.
PLOT_POINT_COUNT = 600
# A wavelet is plotted in time from its onset to where it last holds this fraction of its peak.
FADED_LEVEL = 0.01
# Its spectrum is plotted up to this many times its highest frequency, read FREQUENCY_RESOLUTION_HZ
# apart (finer where its samples last longer).
SPECTRUM_PAST_TOP_RATIO = 1.25
FREQUENCY_RESOLUTION_HZ = 0.1
# A shot's waves are shown with at most this many grid points over the frame, and frames.
VIEW_POINT_COUNT = 20_000
VIEW_FRAME_COUNT = 60
# ...scaled to this percentile of its motion's size, its louder points beyond 1 (a point source's
# near field), as Madagascar's grey clips by default (pclip=99).
VIEW_CLIP_PERCENTILE = 99.0
# The samples a trace keeps in a gather's view: what it shows, far faster.
GATHER_SAMPLES = 1_200
# The most points of a profile a view draws.
COLUMN_POINT_COUNT = 400
# The columns and elevations a ground not drawn is shown on (a drawing's is its own grid).
VIEW_POSITION_COUNT = 600
VIEW_ELEVATION_COUNT = 200
# ...past its profile's ends by this fraction of their distance (the end shots whole), and down to
# this many times its deepest change's depth: as deep again past it as half that depth.
FRAME_MARGIN_FRACTION = 0.05
DEEPEST_CHANGE_DEPTH_RATIO = 1.5
# A grid's values this close, a fraction of the greater, are one value, one grey: far over a
# float's rounding (1e-16), far under a grey's step (1/255).
PICTURE_MARGIN_FRACTION = 1e-9


def wavelet_plot(wavelet: Wavelet) -> WaveletPlot:
    """`wavelet` as a display plots it: PLOT_POINT_COUNT samples from its onset to where it last
    holds FADED_LEVEL of its peak, and its amplitude spectrum (its peak 1) up to
    SPECTRUM_PAST_TOP_RATIO times its highest frequency."""
    table = wavelet.sampled()
    held = np.flatnonzero(np.abs(table.amplitudes) >= FADED_LEVEL)
    end_s = (int(held[-1]) + 1) / table.sampling_frequency_hz - table.lead_time_s
    times_s = np.linspace(-table.lead_time_s, end_s, PLOT_POINT_COUNT)
    sample_count = 2 ** math.ceil(
        math.log2(max(table.sampling_frequency_hz / FREQUENCY_RESOLUTION_HZ, table.amplitudes.size))
    )
    table_frequencies_hz = np.fft.rfftfreq(sample_count, 1 / table.sampling_frequency_hz)
    spectrum = np.abs(np.fft.rfft(table.amplitudes, sample_count))
    frequencies_hz = np.linspace(
        0.0, SPECTRUM_PAST_TOP_RATIO * wavelet.highest_frequency_hz, PLOT_POINT_COUNT
    )
    return WaveletPlot(
        times_s=times_s,
        samples=wavelet_at(wavelet, times_s),
        frequencies_hz=frequencies_hz,
        amplitudes=np.interp(frequencies_hz, table_frequencies_hz, spectrum) / spectrum.max(),
        min_frequency_hz=wavelet.min_frequency_hz,
        max_frequency_hz=wavelet.max_frequency_hz,
        lowest_frequency_hz=wavelet.lowest_frequency_hz,
        highest_frequency_hz=wavelet.highest_frequency_hz,
        lead_time_s=wavelet.lead_time_s,
    )


def run_waves_view(
    run_waves: Wavefield,
    shot_positions_m: Sequence[float],
    span_m: tuple[float, float],
    depth_m: float,
    max_point_count: int = VIEW_POINT_COUNT,
    max_frame_count: int = VIEW_FRAME_COUNT,
) -> Wavefield:
    """A run's waves (`run_waves`: along the profile from its shot, at their times from its start:
    sigpipe's run_wavefield) as a display plays those of its shots (at `shot_positions_m`, m along
    the profile; sigpipe's shot_waves places each) in the frame they are shown in (`span_m` along
    the profile, `depth_m` down from elevation 0: ground_frame's): its grid points over what any of
    its shots shows of the frame (from the frame's start less the farthest shot's position to its
    end less the nearest's), each edge's nearest one past it kept (its cell straddles the edge:
    _covering), thinned as one shot's over the frame would be to at most `max_point_count` (every
    k-th row and column, the same k along and down: its spacing kept equal), and `max_frame_count`
    frames (every j-th, from the first), its amplitudes divided by the VIEW_CLIP_PERCENTILE-th
    percentile of either motion's size over what it shows (1 then, its louder points beyond it; none
    where it is still), NaN above the surface kept. ValueError for a count under 1, or no shot."""
    if max_point_count < 1 or max_frame_count < 1:
        raise ValueError(
            "max_point_count and max_frame_count must be at least 1. Got "
            f"{max_point_count} and {max_frame_count}."
        )
    if not shot_positions_m:
        raise ValueError("shot_positions_m must hold at least one shot. A run models one.")
    rows = _covering(0.0 - run_waves.elevations_m, 0.0, depth_m)
    columns = _covering(
        run_waves.positions_m,
        span_m[0] - max(shot_positions_m),
        span_m[1] - min(shot_positions_m),
    )
    one_shot = _covering(
        run_waves.positions_m, span_m[0] - shot_positions_m[0], span_m[1] - shot_positions_m[0]
    )
    row_count, column_count = rows.stop - rows.start, one_shot.stop - one_shot.start
    stride = 1
    while math.ceil(row_count / stride) * math.ceil(column_count / stride) > max_point_count:
        stride += 1
    frame_stride = math.ceil(run_waves.times_s.size / max_frame_count)
    vertical, horizontal = (
        amplitudes[::frame_stride, rows, columns][:, ::stride, ::stride]
        for amplitudes in (run_waves.vertical_amplitudes, run_waves.horizontal_amplitudes)
    )
    level = float(np.nanpercentile(np.abs((vertical, horizontal)), VIEW_CLIP_PERCENTILE))
    scale = 1 / level if level > 0 else 1.0
    return Wavefield(
        positions_m=run_waves.positions_m[columns][::stride],
        elevations_m=run_waves.elevations_m[rows][::stride],
        times_s=run_waves.times_s[::frame_stride],
        vertical_amplitudes=vertical * scale,
        horizontal_amplitudes=horizontal * scale,
        quantity=run_waves.quantity,
    )


# A frame half a sample past a record's last sample is still on it.
RECORD_END_MARGIN_SAMPLES = 0.5


def within_record(waves: Wavefield, record: Recording) -> Wavefield:
    """A shot's waves (`waves`, at their times in its record) as its record holds them: the
    frames up to its last sample (at `record`'s duration, RECORD_END_MARGIN_SAMPLES' margin),
    none past it (a run lasts its source's lead, its record and a taper from its source's
    onset)."""
    sampling_hz = record.sampling_frequency_hz
    last_sample_s = (span_sample_count(record.duration_s, sampling_hz) - 1) / sampling_hz
    kept = waves.times_s <= last_sample_s + RECORD_END_MARGIN_SAMPLES / sampling_hz
    return Wavefield(
        positions_m=waves.positions_m,
        elevations_m=waves.elevations_m,
        times_s=waves.times_s[kept],
        vertical_amplitudes=waves.vertical_amplitudes[kept],
        horizontal_amplitudes=waves.horizontal_amplitudes[kept],
        quantity=waves.quantity,
    )


def drawn_pictures(
    drawing: Drawing, cells: np.ndarray, shown: Shown
) -> tuple[ShearVelocityPicture | None, CompressionalVelocityPicture | None, DensityPicture | None]:
    """The grid of `drawing` (`cells`: its painted cells, (3, positions, elevations): shear and
    compressional velocities and density) as the picture of the property `shown`, the others None:
    every cell's value, a soil's once its water table is drawn; the soils' view its shear
    velocities, none in its soils' cells (a page shows a soil by its type)."""
    start_m, cell_m = drawing.span_m[0], drawing.cell_m
    if shown == "compressional_velocity":
        return None, _compressional_picture(cells[1], start_m, cell_m), None
    if shown == "density":
        return None, None, _density_picture(cells[2], start_m, cell_m)
    shears = cells[0]
    if shown == "soils":
        soils = [
            i for i, material in enumerate(owner_materials(drawing)) if isinstance(material, Soil)
        ]
        if soils:
            shears = np.where(np.isin(cell_owners(drawing), soils), np.nan, shears)
    return _shear_picture(shears, start_m, cell_m), None, None


def ground_pictures(
    grid: VelocityGrid, cell_m: tuple[float, float]
) -> tuple[ShearVelocityPicture, CompressionalVelocityPicture, DensityPicture | None]:
    """A ground's `grid` (a drawn ground's own, or shown_grid's), its cells `cell_m` (m) across
    and down, as a picture of each of its properties (_pictured): its shear and compressional
    velocities and, where it holds them, its densities (None: it holds none)."""
    start_m = float(grid.positions_m[0])
    # A ground's grid holds them: a drawing's cells, and ground_grid samples them.
    assert grid.compressional_velocities_m_per_s is not None
    densities = grid.densities_kg_per_m3
    return (
        _shear_picture(grid.shear_velocities_m_per_s, start_m, cell_m),
        _compressional_picture(grid.compressional_velocities_m_per_s, start_m, cell_m),
        None if densities is None else _density_picture(densities, start_m, cell_m),
    )


def _shear_picture(
    values: np.ndarray, start_m: float, cell_m: tuple[float, float]
) -> ShearVelocityPicture:
    """A grid's shear velocities `values` pictured (_pictured)."""
    picture, by_depth, (least, greatest) = _pictured(values, start_m, cell_m)
    return ShearVelocityPicture(
        **picture.model_dump(),
        shear_velocities_m_per_s=by_depth,
        min_shear_velocity_m_per_s=least,
        max_shear_velocity_m_per_s=greatest,
    )


def _compressional_picture(
    values: np.ndarray, start_m: float, cell_m: tuple[float, float]
) -> CompressionalVelocityPicture:
    """A grid's compressional velocities `values` pictured (_pictured)."""
    picture, by_depth, (least, greatest) = _pictured(values, start_m, cell_m)
    return CompressionalVelocityPicture(
        **picture.model_dump(),
        compressional_velocities_m_per_s=by_depth,
        min_compressional_velocity_m_per_s=least,
        max_compressional_velocity_m_per_s=greatest,
    )


def _density_picture(
    values: np.ndarray, start_m: float, cell_m: tuple[float, float]
) -> DensityPicture:
    """A grid's densities `values` pictured (_pictured)."""
    picture, by_depth, (least, greatest) = _pictured(values, start_m, cell_m)
    return DensityPicture(
        **picture.model_dump(),
        densities_kg_per_m3=by_depth,
        min_density_kg_per_m3=least,
        max_density_kg_per_m3=greatest,
    )


def _pictured(
    values: np.ndarray, start_m: float, cell_m: tuple[float, float]
) -> tuple[GridPicture, np.ndarray, tuple[float | None, float | None]]:
    """`values` (positions, elevations: one property of a grid whose first column stands at
    `start_m` (m along the profile), its cells `cell_m` (m) across and down from elevation 0) as a
    display paints them, a pixel a cell: where they lie (GridPicture), the values a row a depth
    from the surface down (NaN where a cell holds none), and their least and greatest (None: no
    cell holds one; the least twice where they differ within PICTURE_MARGIN_FRACTION, a float's
    noise: one value)."""
    by_depth = values.T  # a row a depth, from the surface down
    held = np.isfinite(by_depth)
    least = greatest = None
    if held.any():
        least, greatest = float(by_depth[held].min()), float(by_depth[held].max())
        if math.isclose(least, greatest, rel_tol=PICTURE_MARGIN_FRACTION):
            greatest = least
    across_m, down_m = cell_m
    position_count, elevation_count = values.shape
    picture = GridPicture(
        start_m=start_m - across_m / 2,
        end_m=start_m + across_m * (position_count - 1) + across_m / 2,
        depth_m=elevation_count * down_m,
    )
    return picture, by_depth, (least, greatest)


def drawn_soils(drawing: Drawing | None) -> tuple[dict[str, str], dict[str, str]]:
    """The soil of each layer and shape of `drawing` that is one, by its name, as sigpipe names it
    (soil_name), and their legend: sigpipe's soil_colors of those names, each soil's colour, in
    the legend's order (none: a ground not drawn)."""
    parts = () if drawing is None else (*drawing.layers, *drawing.shapes)
    names = {
        part.name: soil_name(part.material.soil)
        for part in parts
        if isinstance(part.material, Soil)
    }
    return names, soil_colors(names.values())


def section_interfaces(drawing: Drawing) -> SectionInterfaces:
    """The interfaces of `drawing` as a page draws them (SectionInterfaces): those between its
    layers and its shapes' outlines as drawn (sigpipe's drawn_points_m); what one sees of them
    over its span (sigpipe's visible_pieces), each piece in depth, a closed one ending at its first
    point; its surface and its water table as drawn (None: none); its water table's pieces
    (_water_table_pieces)."""
    pieces = visible_pieces(drawing, *drawing.span_m)
    return SectionInterfaces(
        drawn_interfaces_m=tuple(
            drawn_points_m(interface, drawing) for interface in drawing.interfaces
        ),
        drawn_shapes_m=tuple(drawn_points_m(shape, drawing) for shape in drawing.shapes),
        interface_pieces_m=tuple(
            tuple(map(_in_depth, interface)) for interface in pieces.interfaces
        ),
        shape_pieces_m=tuple(tuple(map(_in_depth, shape)) for shape in pieces.shapes),
        drawn_surface_m=(
            None if drawing.surface is None else drawn_points_m(drawing.surface, drawing)
        ),
        drawn_water_table_m=(
            None if drawing.water_table is None else drawn_points_m(drawing.water_table, drawing)
        ),
        water_table_pieces=_water_table_pieces(drawing),
    )


def _water_table_pieces(drawing: Drawing) -> tuple[WaterTablePiece, ...]:
    """The water table of `drawing` as drawn (sigpipe's drawn_points_m) in pieces, cut where it
    passes from the soils to under them: whether a soil holds it (sigpipe's owners; elastic, or the
    background, does not) told at its points and at the drawing's columns (sigpipe's
    column_positions_m), each cut found between two of them to VERTEX_TOLERANCE_M; none where it has
    none."""
    table = drawing.water_table
    if table is None:
        return ()
    materials = owner_materials(drawing)

    def in_soils(positions_m: np.ndarray) -> np.ndarray:
        held = owners(drawing, positions_m, drawn_depths_m(table, positions_m)).tolist()
        return np.array(
            [owner != BACKGROUND and isinstance(materials[owner], Soil) for owner in held], bool
        )

    drawn_m = drawn_points_m(table, drawing)
    positions_m = np.union1d(drawn_m[:, 0], column_positions_m(drawing))
    told = in_soils(positions_m)
    changes = np.flatnonzero(told[1:] != told[:-1])
    lows_m, highs_m = positions_m[changes], positions_m[changes + 1]
    while np.any(highs_m - lows_m > VERTEX_TOLERANCE_M):
        middles_m = (lows_m + highs_m) / 2
        past = in_soils(middles_m) == told[changes]  # told as its low end: the cut past it
        lows_m, highs_m = np.where(past, middles_m, lows_m), np.where(past, highs_m, middles_m)
    cuts_m = np.concatenate(([drawing.span_m[0]], (lows_m + highs_m) / 2, [drawing.span_m[1]]))
    ends_m = np.column_stack((cuts_m, drawn_depths_m(table, cuts_m)))
    pieces: list[WaterTablePiece] = []
    for number, (start_m, end_m) in enumerate(itertools.pairwise(cuts_m.tolist())):
        inside = (drawn_m[:, 0] > start_m + VERTEX_TOLERANCE_M) & (
            drawn_m[:, 0] < end_m - VERTEX_TOLERANCE_M
        )
        points_m = np.vstack((ends_m[number], drawn_m[inside], ends_m[number + 1]))
        in_soils_here = bool(told[0]) != (number % 2 == 1)  # each cut passes in or out
        pieces.append(WaterTablePiece(points_m=points_m, in_soils=in_soils_here))
    return tuple(pieces)


def ground_frame(
    ground: ModeledGround, positions_m: Sequence[float]
) -> tuple[tuple[float, float], float]:
    """The frame a profile's ground is shown in, its span along the profile and its depth (m) down
    from elevation 0: a drawing's own; a ground not drawn's from the first to the last of
    `positions_m` (m: its profile's receivers and shots) and of the span the ground changes within,
    FRAME_MARGIN_FRACTION of their distance past each, down to DEEPEST_CHANGE_DEPTH_RATIO times the
    depth of its deepest change (sigpipe's boundaries'), or to half the frame's length where it
    changes nowhere under elevation 0. ValueError for a ground whose surface rises above elevation
    0, where every section PAC draws begins."""
    if isinstance(ground, DrawnGround):
        return ground.drawing.span_m, ground.drawing.depth_m
    ends_m = [*positions_m, *(ground.span_m or ())]
    margin_m = FRAME_MARGIN_FRACTION * (max(ends_m) - min(ends_m))
    span_m = (min(ends_m) - margin_m, max(ends_m) + margin_m)
    bounds = boundaries(ground, *span_m)
    if bounds.surface.points_m[:, 1].max() > VERTEX_TOLERANCE_M:
        raise ValueError(
            "The profile's ground rises above elevation 0. PAC draws every section from elevation 0 "
            "down."
        )
    deepest_m = 0.0 - bounds.deepest_elevation_m
    if deepest_m > VERTEX_TOLERANCE_M:
        return span_m, DEEPEST_CHANGE_DEPTH_RATIO * deepest_m
    return span_m, (span_m[1] - span_m[0]) / 2


def shown_grid(
    ground: ModeledGround, span_m: tuple[float, float], depth_m: float
) -> tuple[VelocityGrid, tuple[float, float]]:
    """A ground not drawn on the grid it is shown on in its frame (`span_m` along the profile,
    `depth_m` down from elevation 0: ground_frame's), as sigpipe grids a ground (ground_grid):
    VIEW_POSITION_COUNT columns from the span's start to its end, VIEW_ELEVATION_COUNT rows; and
    its cells' size (m: across and down)."""
    start_m, end_m = span_m
    cell_m = ((end_m - start_m) / (VIEW_POSITION_COUNT - 1), depth_m / VIEW_ELEVATION_COUNT)
    positions_m = np.linspace(start_m, end_m, VIEW_POSITION_COUNT)
    return ground_grid(ground, positions_m, cell_m[1], depth_m), cell_m


def ground_interfaces(
    ground: ModeledGround, span_m: tuple[float, float], depth_m: float
) -> SectionInterfaces:
    """A ground not drawn's boundaries over its frame (`span_m` along the profile, `depth_m` down
    from elevation 0: ground_frame's), as a page draws them (SectionInterfaces, sigpipe's
    boundaries): each of its interfaces one piece, in depth (_in_depth), then each of
    its vertical lines (a fault's, a channel's sides) one down to the frame's bottom; its surface;
    no interface as drawn nor shape (only a drawing holds them), no water table (only a drawing's
    soils have one)."""
    bounds = boundaries(ground, *span_m)
    verticals_m = tuple(
        (np.array([[x_m, 0.0 - top_m], [x_m, depth_m]]),) for x_m, top_m in bounds.verticals_m
    )
    return SectionInterfaces(
        drawn_interfaces_m=(),
        drawn_shapes_m=(),
        interface_pieces_m=(
            *((_in_depth(interface),) for interface in bounds.interfaces),
            *verticals_m,
        ),
        shape_pieces_m=(),
        drawn_surface_m=_in_depth(bounds.surface),
        drawn_water_table_m=None,
        water_table_pieces=(),
    )


def _covering(values: np.ndarray, low: float, high: float) -> slice:
    """The indices of `values` (increasing) that cover `low` to `high`: those between them and the
    nearest past each end (its cell straddles it), as far as `values` reach."""
    start = int(np.searchsorted(values, low, side="right")) - 1
    end = int(np.searchsorted(values, high, side="left")) + 1
    return slice(max(start, 0), min(end, values.size))


def _in_depth(piece: Boundary) -> np.ndarray:
    """`piece`'s points (x, elevation) as x and depth, a closed one ending at its first point."""
    points_m = np.column_stack((piece.points_m[:, 0], 0.0 - piece.points_m[:, 1]))
    return np.vstack((points_m, points_m[:1])) if piece.closed else points_m


def _drawn_mesh(mesh: Mesh) -> Mesh:
    """`mesh` as drawn along its profile: an axisymmetric run's side (r from 0) with its mirror
    across the axis, as the run spins it about its shot (a section: x either way, no axis); a
    section's as it is. The mirror's nodes, elements (corners turned back counterclockwise, xi
    reversed: their values along it), layers and absorbing edges (a right edge its left) after the
    side's; its top from the mirror's end to the side's."""
    if not mesh.axisymmetric:
        return mesh
    node_count, element_count = len(mesh.node_positions_m), len(mesh.element_nodes)
    across = np.array([-1.0, 1.0])
    mirrored_edges = mesh.absorbing_edges + np.array([element_count, node_count, node_count, 0])
    mirrored_edges[:, 3] = np.where(mesh.absorbing_edges[:, 3] == 2, 4, mesh.absorbing_edges[:, 3])

    def both(values: np.ndarray) -> np.ndarray:  # [element][eta][xi]: the mirror's xi reversed
        return np.concatenate((values, values[:, :, ::-1]))

    return mesh.replace(
        node_positions_m=np.vstack((mesh.node_positions_m, mesh.node_positions_m * across)),
        element_nodes=np.vstack(
            (mesh.element_nodes, mesh.element_nodes[:, [1, 0, 3, 2]] + node_count)
        ),
        densities_kg_per_m3=both(mesh.densities_kg_per_m3),
        compressional_velocities_m_per_s=both(mesh.compressional_velocities_m_per_s),
        shear_velocities_m_per_s=both(mesh.shear_velocities_m_per_s),
        axial_edges=mesh.axial_edges[:0],
        pml_regions=np.vstack((mesh.pml_regions, mesh.pml_regions + np.array([element_count, 0]))),
        absorbing_edges=np.vstack((mesh.absorbing_edges, mirrored_edges)),
        surface_points_m=np.vstack((mesh.surface_points_m[:0:-1] * across, mesh.surface_points_m)),
        axisymmetric=False,
    )


def mesh_lines(
    mesh: Mesh,
    shot_position_m: float,
    absorbing_boundary: AbsorbingBoundary,
) -> MeshLines:
    """`mesh` (a shot's run's, its r or x from the shot, its edges absorbing as
    `absorbing_boundary`) as lines along the profile (_drawn_mesh: an axisymmetric run's either side
    of its shot), its shot at `shot_position_m` (m along it): its nodes (x, depth, to the
    millimetre: _placed) and its elements' edges, each once, an edge absorbing where every element
    holding it lies in the C-PML (the mesh's pml_regions, under C-PML), plain where any other
    holds it."""
    mesh = _drawn_mesh(mesh)
    corners = mesh.element_nodes.astype(np.int64)
    edges = np.sort(np.stack((corners, np.roll(corners, -1, axis=1)), axis=-1), axis=-1)
    in_layers = np.zeros(len(corners), dtype=bool)
    if absorbing_boundary == "c-pml":
        in_layers[mesh.pml_regions[:, 0].astype(np.int64)] = True
    found, held = np.unique(edges.reshape(-1, 2), axis=0, return_inverse=True)
    plain = np.zeros(len(found), dtype=bool)
    np.logical_or.at(plain, held.ravel(), np.repeat(~in_layers, corners.shape[1]))
    return MeshLines(
        positions_m=_placed(mesh.node_positions_m, shot_position_m),
        plain_edges=found[plain],
        absorbing_edges=found[~plain],
    )


def run_mesh_view(
    run: MeshedRun,
    shot_positions_m: Sequence[float],
    receiver_positions_m: Sequence[float],
    receiver_depths_m: Sequence[float],
    frame: tuple[tuple[float, float], float],
) -> RunMesh:
    """`run`'s mesh as Visualization draws it (RunMesh) on its profile, whose shots stand at
    `shot_positions_m` and receivers at `receiver_positions_m` (m along it) and
    `receiver_depths_m` (m below its surface there), its ground shown in `frame` (ground_frame's):
    laid at its shot, a folded run (in its own frame, the same at each shot it models) at the first
    it models, an axisymmetric run's either side of it (_drawn_mesh). Its lines (mesh_lines), each
    element's Vs at its center GLL point, its absorbing layers' elements (C-PML) or its absorbing
    edges (Stacey's: the mesh's absorbing_edges' nodes), its top, the shots it models at its
    source's elevation, the profile's receivers where it places its stations (sigpipe's run_places),
    each placed as its nodes (_placed), and the frame they span."""
    mesh = _drawn_mesh(run.mesh)
    shots_m = np.asarray(shot_positions_m, dtype=float)[list(run.shot_indices)]
    laid_m = float(shots_m[0]) if run.folded else run.shot_position_m
    lines = mesh_lines(mesh, laid_m, run.absorbing_boundary)
    positions_m = lines.positions_m
    sources_m = np.column_stack((shots_m - laid_m, np.full(len(shots_m), run.source_position_m[1])))
    _, stations_m = run_places(  # the source's place aside: the profile's receivers on its mesh
        mesh,
        0.0,
        np.asarray(receiver_positions_m, dtype=float) - laid_m,
        np.asarray(receiver_depths_m, dtype=float),
    )
    return RunMesh(
        lines=lines,
        element_nodes=mesh.element_nodes,
        shear_velocities_m_per_s=center_values(mesh.shear_velocities_m_per_s),
        absorbing_elements=np.sort(mesh.pml_regions[:, 0])
        if run.absorbing_boundary == "c-pml"
        else np.zeros(0, dtype=np.int64),
        absorbing_boundary_edges=mesh.absorbing_edges[:, 1:3]
        if run.absorbing_boundary == "stacey"
        else np.zeros((0, 2), dtype=np.int64),
        absorbing_boundary=run.absorbing_boundary,
        surface_m=_placed(mesh.surface_points_m, laid_m),
        shot_positions_m=_placed(sources_m, laid_m),
        receiver_positions_m=_placed(stations_m, laid_m),
        folded=run.folded,
        span_m=(float(positions_m[:, 0].min()), float(positions_m[:, 0].max())),
        depth_m=float(positions_m[:, 1].max()),
        ground_span_m=frame[0],
        ground_depth_m=frame[1],
    )


def _placed(points_m: np.ndarray, shot_position_m: float) -> np.ndarray:
    """`points_m` (n, 2: r or x from a shot, and z, m) along the profile, the shot at
    `shot_position_m` (m along it), and down: x, depth (its z negated), to the millimetre."""
    placed_m = np.column_stack((shot_position_m + points_m[:, 0], 0.0 - points_m[:, 1]))
    return np.round(placed_m, 3)


def shot_domains(
    ground: ModeledGround,
    source_positions_m: Sequence[float],
    source_depths_m: Sequence[float],
    receiver_positions_m: Sequence[float],
    receiver_depths_m: Sequence[float],
    wavelet: Wavelet,
    settings: Specfem2D,
) -> list[ShotDomain]:
    """The domain of each shot synthesize_shots models from the same arguments, in their order:
    where its run's mesh lies (the module says how), each run laid out once. ValueError for an
    axisymmetric geometry on a ground that changes along the profile, and the layout's."""
    plans, run_rows = shot_runs(
        ground,
        source_positions_m,
        source_depths_m,
        np.asarray(receiver_positions_m),
        np.asarray(receiver_depths_m),
        settings,
    )
    layouts = [run_layout(plan, wavelet, settings) for plan in plans]
    return [
        _domain(plans[run_index], layouts[run_index], float(position_m), settings)
        for position_m, (run_index, _) in zip(source_positions_m, run_rows, strict=True)
    ]


def _domain(
    plan: RunPlan, layout: MeshLayout, shot_position_m: float, settings: Specfem2D
) -> ShotDomain:
    """The domain of the shot at `shot_position_m` (m along the profile) that the run `plan`, laid
    out as `layout`, models."""
    left_m, left_pml_m = (
        (-layout.right_m, -layout.right_pml_m)
        if plan.folded
        else (layout.left_m, layout.left_pml_m)
    )
    # The half-space's top from the shot, then a folded run's side and its mirror.
    top_m = half_space_top(layout.boundaries) - np.array([plan.shot_position_m, 0.0])
    if plan.folded:
        side_m = top_m[top_m[:, 0] > 0]
        side_m = np.vstack(([0.0, np.interp(0.0, top_m[:, 0], top_m[:, 1])], side_m))
        top_m = np.vstack((side_m[:0:-1] * np.array([-1.0, 1.0]), side_m))
    absorbing = settings.absorbing_boundary == "c-pml"
    return ShotDomain(
        left_m=shot_position_m + left_m,
        right_m=shot_position_m + layout.right_m,
        bottom_m=layout.bottom_m,
        absorbing_left_m=shot_position_m + (left_pml_m if absorbing else left_m),
        absorbing_right_m=shot_position_m + (layout.right_pml_m if absorbing else layout.right_m),
        absorbing_bottom_m=layout.pml_top_m if absorbing else layout.bottom_m,
        half_space_top_m=top_m + np.array([shot_position_m, 0.0]),
    )


def half_space_top(bounds: Boundaries) -> np.ndarray:
    """The top of the ground's half-space over the span of `bounds` (n, 2: x along the profile,
    increasing, and elevation; m): at each x the deepest of its open boundaries there (a closed one
    encloses a body), the surface where none lies there; a step's two ends at one x (a fault's, a
    section's columns'). Where the ground changes below every boundary its mesh follows (a grid's
    cells, read by the point), the elevation below which it no longer changes across the span
    (deepest_elevation_m)."""
    surface_m = bounds.surface.points_m
    followed_m = min(
        float(boundary.points_m[:, 1].min()) for boundary in (bounds.surface, *bounds.interfaces)
    )
    if bounds.deepest_elevation_m < followed_m - VERTEX_TOLERANCE_M:
        return np.array(
            [
                [surface_m[0, 0], bounds.deepest_elevation_m],
                [surface_m[-1, 0], bounds.deepest_elevation_m],
            ]
        )
    lines_m = [
        surface_m,
        *(interface.points_m for interface in bounds.interfaces if not interface.closed),
    ]
    breaks_m = np.unique(np.concatenate([line_m[:, 0] for line_m in lines_m]))
    starts_m, ends_m = breaks_m[:-1], breaks_m[1:]
    afters_m = np.full((len(lines_m), starts_m.size), np.inf)  # each line's just after a start
    befores_m = np.full((len(lines_m), ends_m.size), np.inf)  # and just before an end
    for row, line_m in enumerate(lines_m):
        across = (line_m[0, 0] <= starts_m + VERTEX_TOLERANCE_M) & (
            line_m[-1, 0] >= ends_m - VERTEX_TOLERANCE_M
        )
        afters_m[row, across] = _limits(line_m, starts_m[across], right=True)
        befores_m[row, across] = _limits(line_m, ends_m[across], right=False)
    held = np.isfinite(afters_m).any(axis=0)  # not past the surface's ends
    points_m = np.stack(
        (
            np.column_stack((starts_m, afters_m.min(axis=0))),
            np.column_stack((ends_m, befores_m.min(axis=0))),
        ),
        axis=1,
    )[held].reshape(-1, 2)
    # A point within VERTEX_TOLERANCE_M of the one before it is that point.
    kept = np.ones(len(points_m), dtype=bool)
    kept[1:] = (np.abs(np.diff(points_m, axis=0)) > VERTEX_TOLERANCE_M).any(axis=1)
    return points_m[kept]


def _limits(line_m: np.ndarray, positions_m: np.ndarray, *, right: bool) -> np.ndarray:
    """The elevations (m) of the line through `line_m` (n, 2, x never decreasing) just after each of
    `positions_m` (m along the profile), or just before: where the profile steps there, the step's
    last end, or its first."""
    x_m, z_m = line_m[:, 0], line_m[:, 1]
    at = (
        np.searchsorted(x_m, positions_m + VERTEX_TOLERANCE_M, side="right") - 1
        if right
        else np.searchsorted(x_m, positions_m - VERTEX_TOLERANCE_M, side="left")
    ).clip(0, len(x_m) - 1)
    on = np.abs(x_m[at] - positions_m) <= VERTEX_TOLERANCE_M
    return np.where(on, z_m[at], np.interp(positions_m, x_m, z_m))


def gather_view(stream: Stream, max_sample_count: int, per_trace: bool) -> Stream:
    """What a person sees of `stream`'s gather, its traces in its receivers' order, each at its
    receiver's position (its acquisition's): resampled to one sample in n (scipy's resample_poly,
    which filters what the fewer samples would alias), n the least that keeps at most
    `max_sample_count` a trace, then scaled to ±1, each trace by its own largest value
    (`per_trace`) or the gather by its largest; a trace without signal stays flat, and a NaN
    sample (a dead or gapped trace's) is no signal: 0."""
    if max_sample_count < 1:
        raise ValueError(f"max_sample_count must be at least 1. Got {max_sample_count}.")
    stride = max(1, -(-stream.sample_count // max_sample_count))
    amplitudes = np.nan_to_num(stream.amplitudes)
    kept = amplitudes if stride == 1 else resample_poly(amplitudes, 1, stride, axis=1)
    magnitudes = np.abs(kept)
    peaks = (
        magnitudes.max(axis=1, keepdims=True, initial=0.0)
        if per_trace
        else magnitudes.max(initial=0.0)
    )
    return stream.replace(
        amplitudes=np.divide(kept, peaks, out=np.zeros(kept.shape), where=peaks > 0),
        times_s=stream.times_s[::stride],
        sampling_frequency_hz=stream.sampling_frequency_hz / stride,
    )


def thinned_column(
    model: VelocityModel,
    spread: ShearVelocitySpread,
    max_point_count: int = COLUMN_POINT_COUNT,
) -> ThinnedColumn:
    """Column `model` and the kept models' `spread` of it as a view draws them: of each, one point
    in n, n the least that keeps at most `max_point_count` of them, and the last point too (the
    half-space's top, the deepest depth)."""
    if max_point_count < 1:
        raise ValueError(f"max_point_count must be at least 1. Got {max_point_count}.")
    layers = _thinned(model.layer_count, max_point_count)
    depths = _thinned(spread.depths_m.size, max_point_count)
    return ThinnedColumn(
        top_depths_m=model.top_depths_m[layers],
        shear_velocities_m_per_s=model.shear_velocities_m_per_s[layers],
        spread_depths_m=spread.depths_m[depths],
        spread_low_shear_velocities_m_per_s=spread.low_shear_velocities_m_per_s[depths],
        spread_high_shear_velocities_m_per_s=spread.high_shear_velocities_m_per_s[depths],
        relative_uncertainties=spread.uncertainties()[depths],
    )


def _thinned(point_count: int, max_point_count: int) -> np.ndarray:
    """The indices of one point in n of `point_count`, n the least that keeps at most
    `max_point_count` of them, and of the last point."""
    stride = max(1, -(-point_count // max_point_count))
    return np.unique(np.append(np.arange(0, point_count, stride), point_count - 1))
