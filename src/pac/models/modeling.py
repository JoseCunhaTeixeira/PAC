"""The Modeling app's bodies (PAC's Request: a field they do not know refused) and answers. The
Drawing page's: a drawing, as the page holds it and as it is modeled into its profile; the drawings
listed; a drawing as the page draws it, and its chosen shot's mesh; and what the machine offers the
modeling. The Visualization page's: a modeled profile's model, a shot's waves without their frames
and a frame, the waves a modeled profile keeps, and a shot's run modeled again for its waves."""

import re
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    AfterValidator,
    Field,
    StringConstraints,
    ValidationInfo,
    field_validator,
    model_validator,
)
from sigpipe.algorithms.grounds.drawing.interfaces import axis_counts
from sigpipe.applications.profile.modeling import (
    ProfileDescription,
    receiver_positions_m,
    shot_count,
)
from sigpipe.objects.coordinate import POSITION_MARGIN_M
from sigpipe.objects.forward.modeling import (
    PML_ELEMENT_COUNT,
    POINTS_PER_WAVELENGTH,
    AbsorbingBoundary,
    Programs,
)
from sigpipe.objects.forward.wavelet import AnyWavelet
from sigpipe.objects.grounds.drawing import Drawing
from sigpipe.objects.grounds.petro_model import SoilProperties, SoilType
from sigpipe.objects.model import (
    Array,
    Float32Array,
    Float64Array,
    Model,
    Positive,
    array_schema,
)

from pac.models.request import Request, RunFolder, WorkerCount

# A drawing's name, or a file's: a name of its folder's own (no separator; not hidden, nor `..`).
NAME_PATTERN = r"^[^/\\.][^/\\]*$"
# A drawing's name, or a file's, in a body: a name of its folder's own.
type FolderName = Annotated[str, StringConstraints(pattern=NAME_PATTERN)]
# The longest name a new drawing takes: its folder's, well under the file systems' limit.
NAME_MAX_LENGTH = 100


def _new_name(name: str) -> str:
    """A new drawing's `name`, refused in the page's words where no folder of its own can take it
    (NAME_PATTERN) or it is longer than NAME_MAX_LENGTH."""
    if not name:
        raise ValueError("Give the drawing a name.")
    if not re.fullmatch(NAME_PATTERN, name):
        raise ValueError("A name has no slash and does not begin with a dot.")
    if len(name) > NAME_MAX_LENGTH:
        raise ValueError(
            f"A name has {NAME_MAX_LENGTH} characters at most; this one has {len(name)}."
        )
    return name


# A new drawing's name: a name of its folder's own, NAME_MAX_LENGTH characters at most.
type NewName = Annotated[str, AfterValidator(_new_name)]
# Points of a section, a row each: x along the profile and depth below its top (m).
Points = Annotated[Array, array_schema(2)]
# A frame's grid (rows, columns) as the page reads it: null where it holds no value (NaN, above
# the surface).
FrameGrid = Annotated[Float32Array, array_schema(2, nullable=True)]


def as_pac_takes(profile: ProfileDescription) -> ProfileDescription:
    """`profile` as PAC takes it: its receivers and shots on the surface, the only place PAC puts
    them (sigpipe puts them at any depth), its runs in plane strain, the only geometry PAC runs
    (sigpipe spins a run about its shot too, by code). ValueError where it gives them depths, even
    of 0, or is axisymmetric."""
    receivers = profile.receivers
    if profile.shots.depths_m is not None or (
        receivers is not None and receivers.depths_m is not None
    ):
        raise ValueError("Receivers and shots stand on the surface in PAC. Remove their depths.")
    if profile.specfem2d.geometry != "plane_strain":
        raise ValueError(
            "PAC runs plane strain only, not axisymmetric. Set geometry to plane_strain under "
            "specfem2d in the profile file."
        )
    return profile


class SectionStart(Request):
    """The inverted section a drawing begins over: run `folder`'s, smoothed along the profile or as
    its windows' columns (`lateral_smoothing`), of density `density_kg_per_m3` (kg/m³) wherever it
    holds a Vs, which its inversion does not tell."""

    folder: RunFolder
    lateral_smoothing: bool
    density_kg_per_m3: Positive


class New(Request):
    """A new drawing: its `name`, and what it begins from: the file of MODELING_DIR `start`
    (relative to it), or a run's inverted section (`section`); neither: blank."""

    name: NewName
    start: Path | None = None
    section: SectionStart | None = None

    @model_validator(mode="after")
    def _one_start(self) -> Self:
        if self.start is not None and self.section is not None:
            raise ValueError("Begin from a file or from a run's section, not both.")
        return self


# The most cells a drawing's grid may have: painting it takes 64 bytes a cell, more with its
# interfaces and shapes (a few hundred MB here), ten times a usual model (1 km by 100 m at 0.5 m
# cells is 400 000). A depth mistyped 1000 km would take tens of GB.
MAX_DRAWING_CELL_COUNT = 4_000_000


def paintable(drawing: Drawing) -> Drawing:
    """`drawing`, its grid at most MAX_DRAWING_CELL_COUNT cells, counted without building it:
    refused before anything paints it (ValueError, saying so) where it holds more."""
    position_count, elevation_count = axis_counts(drawing)
    count = position_count * elevation_count
    if count > MAX_DRAWING_CELL_COUNT:
        raise ValueError(
            f"Too big to draw: {count / 1e6:.4g} million cells, at most "
            f"{MAX_DRAWING_CELL_COUNT / 1e6:g} million. Make the model smaller."
        )
    return drawing


def receivers_within(drawing: Drawing, profile: ProfileDescription) -> ProfileDescription:
    """`profile`, its receivers within `drawing`'s span: past a side, a receiver records ground
    nobody drew, its run meshing out to it (sigpipe carries the end column there). ValueError,
    saying so, where one stands past it."""
    start_m, end_m = drawing.span_m
    past = [
        x_m
        for x_m in receiver_positions_m(profile.receivers)
        if not start_m - POSITION_MARGIN_M <= x_m <= end_m + POSITION_MARGIN_M
    ]
    if past:
        stands = "receiver stands" if len(past) == 1 else "receivers stand"
        raise ValueError(
            f"{len(past)} {stands} past the model's side. Keep the receivers within "
            f"x = {start_m:g} to {end_m:g} m, or widen the model."
        )
    return profile


class DrawingAndProfile(Request):
    """A drawing and its profile as PAC answers them: the `drawing` (sigpipe's Drawing) and its
    `profile` (sigpipe's ProfileDescription), and the `shot` (from 0; 0 while the profile has none)
    whose domain and mesh the section draws and whose mesh the checks and the save make. A drawing
    saved with receivers past its sides (before PAC kept them within) opens so, its row to fix
    (EditedDrawing)."""

    drawing: Annotated[Drawing, AfterValidator(paintable)]
    profile: Annotated[ProfileDescription, AfterValidator(as_pac_takes)]
    shot: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _a_shot(self) -> Self:
        if count := shot_count(self.profile):
            if not self.shot < count:
                raise ValueError(
                    f"shot must be one of the profile's {count} shots, numbered from 0. "
                    f"Got {self.shot}."
                )
        elif self.shot:
            raise ValueError(f"shot must be 0 while the profile has no shot. Got {self.shot}.")
        return self


class EditedDrawing(DrawingAndProfile):
    """A drawing and its profile as the page sends them (DrawingAndProfile), its receivers within
    the drawing's span (receivers_within)."""

    @field_validator("profile")
    @classmethod
    def _receivers_within(
        cls, profile: ProfileDescription, info: ValidationInfo
    ) -> ProfileDescription:
        drawing = info.data.get("drawing")
        if not isinstance(drawing, Drawing):
            return profile  # the drawing refused, said at its own field
        return receivers_within(drawing, profile)


class ModelingRequest(EditedDrawing):
    """The profile of drawing `name` (its folder's) modeled, or its modeling timed (a Check): the
    drawing and its profile as the page holds them, its SPECFEM2D runs on `workers` cores."""

    name: FolderName
    workers: WorkerCount = 1


class WavefieldRequest(Request):
    """A modeled profile's shot's run modeled again for its waves (a profile modeled before PAC kept
    them): the profile's drawing, and the shot by its record's file name."""

    drawing: FolderName
    record: FolderName


class WaveletToPlot(Request):
    """The `wavelet` to plot, a file's named relative to the drawing's folder."""

    wavelet: AnyWavelet


class WaveletPlot(Model):
    """A wavelet as a display plots it: its `samples` at `times_s` (s from its time zero), from
    its onset to where it last holds a hundredth of its peak, and its amplitude spectrum
    (`amplitudes`, its peak 1) at `frequencies_hz` up to past its top; its band
    (`min_frequency_hz` to `max_frequency_hz`), its lowest and highest frequencies (Hz), and its
    `lead_time_s` (s) from its onset to its time zero."""

    times_s: Array
    samples: Array
    frequencies_hz: Array
    amplitudes: Array
    min_frequency_hz: float
    max_frequency_hz: float
    lowest_frequency_hz: float
    highest_frequency_hz: float
    lead_time_s: float


# A grid's property as a display paints it, a cell a pixel: a row a depth from the surface down, a
# column a position along the profile; null where a cell holds none (NaN: above the surface).
PictureGrid = Annotated[Float64Array, array_schema(2, nullable=True)]


class GridPicture(Model):
    """One of a ground's grid's properties as a display paints it and reads it under the pointer:
    its values (its kinds', PictureGrid), over `start_m` to `end_m` (m along the profile) and down
    to `depth_m` (m). Its kinds say which property, its values and their least and greatest (None:
    no cell holds one; one where they differ by a float's noise alone)."""

    start_m: float
    end_m: float
    depth_m: float


class ShearVelocityPicture(GridPicture):
    """The grid's shear velocities (m/s) pictured."""

    shear_velocities_m_per_s: PictureGrid
    min_shear_velocity_m_per_s: float | None
    max_shear_velocity_m_per_s: float | None


class CompressionalVelocityPicture(GridPicture):
    """The grid's compressional velocities (m/s) pictured."""

    compressional_velocities_m_per_s: PictureGrid
    min_compressional_velocity_m_per_s: float | None
    max_compressional_velocity_m_per_s: float | None


class DensityPicture(GridPicture):
    """The grid's densities (kg/m³) pictured."""

    densities_kg_per_m3: PictureGrid
    min_density_kg_per_m3: float | None
    max_density_kg_per_m3: float | None


class ShotDomain(Model):
    """Where the mesh of a shot's run lies along the profile (x in m along it, elevations in m), as
    its layout places it before Gmsh makes it: its outline, from `left_m` to `right_m`, the ground's
    surface its top and `bottom_m` its bottom's elevation; where its C-PML's layers begin
    (`absorbing_left_m`, `absorbing_right_m`, and `absorbing_bottom_m`, the bottom layer's top;
    under Stacey's condition or free edges, which add no layer, the outline); and the top of its
    half-space along it (`half_space_top_m`, n, 2: x increasing and elevation; the deepest
    boundary its mesh follows, the surface where it follows none). An axisymmetric shot's, or one
    of a ground the same all along (its run one side of it), covers both its sides, one the
    other's mirror."""

    left_m: float
    right_m: float
    bottom_m: float
    absorbing_left_m: float
    absorbing_right_m: float
    absorbing_bottom_m: float
    half_space_top_m: Points


class MeshLines(Model):
    """A shot's mesh as the page draws it, along the profile: its nodes' `positions_m` (n, 2: x
    along the profile and depth, m, to the millimetre) and its elements' edges, each once, as the
    nodes they join (e, 2: indices into positions_m): `absorbing_edges`, those only C-PML elements
    hold, and `plain_edges`, the others."""

    positions_m: Points
    plain_edges: Annotated[Array, array_schema(2)]
    absorbing_edges: Annotated[Array, array_schema(2)]


class RunMesh(Model):
    """A modeled profile's SPECFEM2D run's mesh as Visualization draws it, along the profile: laid
    at its shot, a `folded` run's (in its own frame, the same at each shot it models) at the first
    it models. Its `lines` (MeshLines: its nodes and its edges), each element's corners
    (`element_nodes`, 4: indices into lines.positions_m) and Vs at its center GLL point
    (`shear_velocities_m_per_s`), the elements of its absorbing layers (`absorbing_elements`:
    C-PML's, none else) or the edges Stacey's condition absorbs on (`absorbing_boundary_edges`, e,
    2: nodes; none else), its `absorbing_boundary`, its top (`surface_m`: its surface points), where
    the shots it models stand (`shot_positions_m`, its source the first) and the profile's receivers
    (`receiver_positions_m`), each x and depth (m), the frame its nodes span (`span_m` along,
    `depth_m` down from 0) and the frame the Model tab draws the profile's ground in
    (`ground_span_m`, `ground_depth_m`)."""

    lines: MeshLines
    element_nodes: Annotated[Array, array_schema(2)]
    shear_velocities_m_per_s: Annotated[Float64Array, array_schema(1)]
    absorbing_elements: Annotated[Array, array_schema(1)]
    absorbing_boundary_edges: Annotated[Array, array_schema(2)]
    absorbing_boundary: AbsorbingBoundary
    surface_m: Points
    shot_positions_m: Points
    receiver_positions_m: Points
    folded: bool
    span_m: tuple[float, float]
    depth_m: float
    ground_span_m: tuple[float, float]
    ground_depth_m: float


class DrawingsAndStarts(Model):
    """The `drawings` of MODELING_DIR (its folders that hold one) and its files a drawing begins
    from (`starts`: a profile's, a grid's or a section's), by name."""

    drawings: tuple[str, ...]
    starts: tuple[str, ...]


class WaterTablePiece(Model):
    """A stretch of a drawn water table as a page draws it, its points (x and depth, m): in the
    soils, or under them (`in_soils` False), in elastic, which stays dry."""

    points_m: Points
    in_soils: bool


class SectionInterfaces(Model):
    """A drawn section's interfaces as a page draws them (views' section_interfaces), each its
    points, x and depth (m): those between its layers and its shapes' outlines as drawn
    (`drawn_interfaces_m`, `drawn_shapes_m`: sigpipe's drawn_points_m's, in the drawing's order; a
    shape's outline closed, its first point not repeated), which tell what a point lies in; what one
    sees of them, each one's pieces (`interface_pieces_m`, `shape_pieces_m`: sigpipe's
    visible_pieces', a closed piece ending where it begins), which the page draws; its surface and
    its water table as drawn (`drawn_surface_m`, `drawn_water_table_m`; None: none); and the water
    table's pieces, cut where it passes from the soils to under them, which the page draws (none
    where it has none)."""

    drawn_interfaces_m: tuple[Points, ...]
    drawn_shapes_m: tuple[Points, ...]
    interface_pieces_m: tuple[tuple[Points, ...], ...]
    shape_pieces_m: tuple[tuple[Points, ...], ...]
    drawn_surface_m: Points | None
    drawn_water_table_m: Points | None
    water_table_pieces: tuple[WaterTablePiece, ...]


class DrawnSection(SectionInterfaces):
    """What a page draws of a drawn section: its interfaces; the soil of each layer and shape that
    is one, by its name, as sigpipe names it (`soil_names`: soil_name's), and their legend
    (`soil_colors`: sigpipe's soil_colors of those names, each soil's colour, in the legend's
    order; views' drawn_soils); and its receivers' and shots' positions (m along the profile)."""

    soil_names: dict[str, str]
    soil_colors: dict[str, str]
    receiver_positions_m: tuple[float, ...]
    shot_positions_m: tuple[float, ...]


# What a drawn section's view shows: a property of its grid, or a soil drawing's soils.
Shown = Literal["shear_velocity", "compressional_velocity", "density", "soils"]


class Preview(DrawnSection):
    """A drawing as the Drawing page draws it: the view `shown` and its grid's one picture for it
    (views' drawn_pictures, as ProfileModel's; the others None), and what it leaves `empty`
    (drawing.empty_cells')."""

    shown: Shown
    shear_velocity_picture: ShearVelocityPicture | None
    compressional_velocity_picture: CompressionalVelocityPicture | None
    density_picture: DensityPicture | None
    empty: str | None


class ProfileModel(DrawnSection):
    """A modeled profile's model as the Visualization page draws it, from the profile's own files
    (its records' folder, as sigpipe's read_profile_files and described_ground read it): its frame
    (`span_m` along the profile, `depth_m` down from elevation 0: a drawing's own, a ground not
    drawn's views' ground_frame); its interfaces (a drawing's section_interfaces, a ground not
    drawn's ground_interfaces); its `drawing` (its interfaces, layers and shapes, each layer and
    shape its material, a soil drawing's soils among them as the Drawing page names them, its
    surface and its water table; None: a ground not drawn, a profile modeled by code; its soils
    DrawnSection's); its ground's grid (a drawing's own, a ground not drawn's views' shown_grid), a
    picture a property (views' ground_pictures: `shear_velocity_picture`,
    `compressional_velocity_picture` and `density_picture`, None where it holds no densities); its
    receivers' and shots' depths (m below the surface where each stands), in the order of their
    positions; and the record each shot modeled (`shot_records`, its file's name, in the shots'
    order) and the receivers it left out (sigpipe's DrawnShot's left_out_receiver_indices: one at
    the shot's point, its trace zeros), in the shots' order."""

    span_m: tuple[float, float]
    depth_m: float
    drawing: Drawing | None
    shear_velocity_picture: ShearVelocityPicture
    compressional_velocity_picture: CompressionalVelocityPicture
    density_picture: DensityPicture | None
    receiver_depths_m: tuple[float, ...]
    shot_depths_m: tuple[float, ...]
    shot_records: tuple[str, ...]
    shot_left_out_receiver_indices: tuple[tuple[int, ...], ...]


class WavefieldAxes(Model):
    """A shot's waves, its run's as the page plays them (views' run_waves_view) placed at the shot
    (sigpipe's shot_waves), without their frames: its grid's `positions_m` (its columns, m along
    the profile, increasing) and `elevations_m` (its rows, m, from the top down), and its frames'
    `times_s` (s in the shot's record) and `frame_count`."""

    positions_m: Float64Array
    elevations_m: Float64Array
    times_s: Float64Array
    frame_count: int


class WavefieldFrame(Model):
    """A frame of a shot's waves: its `time_s` (s in the shot's record) and the ground's motion on
    the view's grid, `vertical_amplitudes` (downward positive) and `horizontal_amplitudes` (toward
    the profile's increasing positions), each (rows, columns), scaled as the view is (its clip level
    1, its louder points beyond), null above the surface."""

    time_s: float
    vertical_amplitudes: FrameGrid
    horizontal_amplitudes: FrameGrid


class KeptWaves(Model):
    """The waves a modeled profile keeps (its drawing's WAVEFIELDS_FOLDER): by each shot's record
    (its file's name), the run whose waves are its (sigpipe's run_name: the name of its view's file,
    as of its mesh's). A shot it does not name has none kept."""

    runs: dict[str, str]


class Machine(Model):
    """What this machine offers a profile's modeling: the cores PAC may use (`core_count`:
    server_cores, its cgroup's quota where lower) and those a modeling takes unless asked
    (`default_workers`: PACo's rule, default_workers); SPECFEM2D's programs as sigpipe finds them
    (`specfem2d`, sigpipe's Programs: where, their release and commit, whether built for NVIDIA's
    GPUs; None: not found); sigpipe's word on them (`specfem2d_check`: where they are, their
    release, for the CPU or the GPU; where they are not found, how to install them); and the
    settings sigpipe's checks hold at (`validated_points_per_wavelength`,
    `validated_pml_element_count`: its POINTS_PER_WAVELENGTH, PML_ELEMENT_COUNT), the page
    cautioning below them."""

    core_count: int
    default_workers: int
    specfem2d: Programs | None
    specfem2d_check: str
    validated_points_per_wavelength: float = POINTS_PER_WAVELENGTH
    validated_pml_element_count: int = PML_ELEMENT_COUNT


class SoilChoice(Model):
    """A soil type the Ground panel offers: the type, its name (sigpipe's soil_name: what every
    page, section and legend writes) and its grains' and pores' properties (sigpipe's SOILS'),
    which a soil of its own starts from."""

    type: SoilType
    name: str
    properties: SoilProperties
