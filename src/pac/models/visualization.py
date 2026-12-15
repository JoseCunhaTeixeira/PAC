"""The Visualization page's data, as pac.io.quality fills it: the runs it lists (RunEntry,
ProfileRuns); a run's card and line (RunCard, StageCount, LineWindow, LineGeometry) and the window
lengths PACo's workflow tried for it (TriedLengthView, TrialImage); what every stage shows alike
(Overview, Cell, Track, Card, Sentence, Setting, Part, PartLegend); and each stage's own: the
records' (RecordCard, RecordMuting, RecordGather), a window's shots (WindowSources, Shot), the
dispersion's (WindowReports, a window's history: Event), the seismic inversion's (InversionCard,
ShearVelocityProfile, FitCurve, Convergence) and the petrophysical inversion's (PetroCard,
SoilColumn); and a run measured again (MeasuringRequest)."""

from datetime import datetime
from typing import Literal

from pydantic import Field
from sigpipe.applications.line.manifest import RunEnd
from sigpipe.applications.line.processing import ProcessingMode
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion.dispersion import VelocityType, WaveType
from sigpipe.objects.inversion.inversion import AnyPrior, ModelName, Sampling
from sigpipe.objects.inversion.silex import RangeGap
from sigpipe.objects.measures.report import (
    INTERFACE_DEPTH_STEP_M,
    BoundFraction,
    CurveReport,
    ImageReport,
    Measure,
    ModelFit,
    SignalReport,
)
from sigpipe.objects.model import Float64Array, Model

from pac.models.processing import RecordKind
from pac.models.request import Request

# A unit's state, read from its measures against their limits (sigpipe's): within them (pass),
# beyond one (note), failed or left out (fail), without a result (none).
type Status = Literal["pass", "note", "fail", "none"]
# A part of a unit said apart (a window's image, its curve): its state, or picked by hand.
type PartState = Literal["pass", "note", "fail", "none", "hand"]
# A sentence's badge: within the limits, a warning, a failure, or what was done, unjudged.
type Mark = Literal["pass", "warn", "fail", "info"]
# Who set a setting: the user, PACo's workflow (in a run it made), or the preset.
type SetBy = Literal["you", "workflow", "default"]
type StageKey = Literal["records", "dispersion", "inversion", "petro"]
# How a window uses a shot: stacks it (with all its receivers, or with some left out), or not,
# and why.
type Use = Literal["used", "part", "excluded", "failed", "inside", "near", "far", "traces"]
type FigureName = Literal["marginals", "density_curves", "dispersion_image", "chains"]


class Setting(Model):
    """A value a stage ran with, and why."""

    key: str
    label: str
    value: str  # what to read first: "6 m"
    details: tuple[str, ...] = ()  # its other parameters, a line each: "every 3 receivers"
    why: str
    origin: SetBy | None  # None: no one to name (nothing made yet, or what a run left out)


class Event(Model):
    """A moment of a window's history: when (None: not known), who, and what was done."""

    at: datetime | None
    who: SetBy
    text: str  # "rayleigh_0 picked by hand (box): 53 points, 6-41.5 Hz"


class Part(Model):
    """One of a unit's parts said apart (a window's image, its curve), and its state."""

    label: str  # "image", "curve"
    state: PartState


class PartLegend(Model):
    """What one of the cells' parts says: what it is, and each of its states present."""

    title: str
    legend: dict[PartState, str]


class Cell(Model):
    """One unit on the strip: a window at its middle, or a record at its shot."""

    key: str  # the window's folder (xmid_<x>) or the record's file name
    x_m: float | None  # along the line; None: a record without a source (passive)
    status: Status
    hover: tuple[str, ...]  # a few key numbers, in words
    value: float | None = None  # the stage's telling measure
    total: float | None = None  # what the measure is read against (the model's depth)
    # Its parts' states, top down, in the order of the overview's parts; none: `status`.
    parts: tuple[PartState, ...] = ()
    # The modes picked in it (a window, the dispersion stage), by number, in order: 0, 1...;
    # none in a stage that picks none.
    modes: tuple[int, ...]


class Track(Model):
    """The strip's one measure along the line, drawn under the cells."""

    label: str
    short: str  # the label beside the strip: a word or two
    kind: Literal["value", "depth"]  # dots against a limit, or bars down from the surface
    limit: float | None = None
    bound: Literal["min", "max"] | None = None


class Sentence(Model):
    """One line of a card."""

    mark: Mark
    text: str
    detail: str = ""  # the whole of it, on hover, when the text is its short form


class Overview(Model):
    """A stage's units along the line."""

    summary: str
    legend: dict[PartState, str]  # what each colour says here
    cells: tuple[Cell, ...]
    parts: tuple[PartLegend, ...] = ()  # the cells' parts, when they say them apart
    track: Track | None = None


class StackMeasures(Model):
    """A window's stack of correlations as sigpipe measured it (passive and passive-active: a
    stack each geometry, its report beside it): the `virtual_source` they are taken on (None: a
    report from before it was said) and its measures against their limits."""

    virtual_source: Coordinate | None
    measures: tuple[Measure, ...]


class Card(Model):
    """The selected unit's card: its state, a title, a few sentences, and folded under them its
    measures and the settings it ran with."""

    key: str
    status: Status
    title: str
    sentences: tuple[Sentence, ...]
    # Its measures against their limits (sigpipe's), each saying what it describes (`of`).
    measures: tuple[Measure, ...] = ()
    stacks: tuple[StackMeasures, ...] = ()  # a window's stacks of correlations', each apart
    # Saved without its report: what its files hold shown, what only its report holds not (the
    # run's Measure saves it).
    no_report: bool = False
    parts: tuple[Part, ...] = ()  # its parts said apart, as its cell's: for its badges
    settings: tuple[Setting, ...] = ()
    history: tuple[Event, ...] = ()  # a window's, oldest first (its dispersion card's)


class RunEntry(Model):
    """A run in the selector."""

    folder: str
    run_id: str | None  # None: a folder of an earlier PAC's layout
    # None: a run to convert, or one being computed whose run.json is not yet written
    started_at: datetime | None
    mode: ProcessingMode | None
    window_count: int  # a run being computed's: its windows finished so far
    window_receiver_count: int | None = None  # receivers per window; None: a run to convert
    # A run from an earlier PAC (its manifest does not read, or its folder has none): what reads
    # it says so until it is converted.
    to_convert: bool = False
    # A run sigpipe's line runner computes (being_computed): read as it grows, its windows as they
    # finish; a pick, a measure or an inversion on it waits for its end.
    being_computed: bool = False
    # How it ended, as its manifest says (completed, stopped, failed); None: being computed, a run
    # to convert, or one that ended without a word (its process killed before it said: its
    # windows that finished kept).
    ended: RunEnd | None = None


class ProfileRuns(Model):
    """A profile, and its runs, newest first."""

    profile: str
    record_kind: RecordKind | None  # its profile's records' (record_kinds); None: gone
    runs: tuple[RunEntry, ...]


class StageCount(Model):
    """How far a run went at one stage: the records it used, the windows picked, inverted."""

    key: StageKey
    done: int
    total: int


class LineWindow(Model):
    """A window along the line: its middle, and its first and last receivers."""

    key: str  # its folder, xmid_<x>
    xmid_m: float
    first_x_m: float
    last_x_m: float


class TrialImage(Model):
    """A trial window the workflow imaged at a length it tried, by its middle, and whether its
    mode 0 passed the workflow's checks there."""

    xmid_m: float
    passed: bool


class TriedLengthView(Model):
    """A window length the workflow tried (its record's TriedLength): its receivers, how many of
    the trial windows passed the workflow's checks, whether the run kept it, and a few of its
    images, spread along the line (at most runs.TRIAL_IMAGE_COUNT, of those it saved)."""

    window_receiver_count: int
    passed_count: int
    compared_count: int
    kept: bool
    images: tuple[TrialImage, ...]


class RunCard(Model):
    """What the page says of a run above its stages, and draws the profile from."""

    folder: str
    profile: str
    run_id: str | None
    mode: ProcessingMode | None
    started_at: datetime | None
    finished_at: datetime | None  # None: being computed, or ended without a word
    # Computed by sigpipe's line runner (being_computed): its windows that finished so far, its end
    # not said.
    being_computed: bool
    # How it ended (completed, stopped, failed: its windows that finished kept; None: being
    # computed, or ended without a word, its process killed before it said), and a failed run's
    # error ("<type>: <message>"; None otherwise), as its manifest says.
    ended: RunEnd | None
    error: str | None
    record_kind: RecordKind | None  # the profile's records', shown; None: gone
    settings: tuple[Setting, ...]
    stages: tuple[StageCount, ...]
    # Its units saved without their report (a run from before its units' reports), and the
    # line's products not saved since its windows changed (PRODUCT_NAMES): the Measure job saves
    # them.
    unmeasured_count: int
    unsaved: tuple[str, ...]
    receiver_positions_m: tuple[float, ...]  # every receiver's x
    # Each record's shot x, by file name; none on a passive line.
    source_positions_m: dict[str, float]
    windows: tuple[LineWindow, ...]
    # The shots every window stacks: from, to this far from its middle (to None: any distance);
    # None on a passive line, or where they differ by window.
    reach_m: tuple[float, float | None] | None
    # The window lengths PACo's workflow tried, shortest first; none in a run PAC's pages made.
    tried_lengths: tuple[TriedLengthView, ...]


class LineGeometry(Model):
    """The profile's geometry along the line."""

    receiver_positions_m: tuple[float, ...]  # every receiver's x, in order
    # Each record's source x, by file name; none for a passive line.
    source_positions_m: dict[str, float]


class Shot(Model):
    """A shot of the line, as the selected window uses it."""

    name: str  # its record's file name
    x_m: float
    use: Use
    why: str
    receiver_count: int | None = None  # of the window's receivers, those it gives: stacked


class WindowSources(Model):
    """What the window's image stacks."""

    key: str
    xmid_m: float
    first_x_m: float  # its first and last receivers
    last_x_m: float
    receiver_count: int
    passive: bool  # every record serves every window: no shot to choose
    record_count: int  # the records it stacks
    shots: tuple[Shot, ...]  # every shot of the line, by position
    sentences: tuple[Sentence, ...]


class RecordMuting(Model):
    """A record's mute as it ran (its steps' Mute), for its gather's overlay: what it keeps of each
    trace, from the latest of `min_time_s` and its arrival at `max_velocity_m_per_s` to the earliest
    of `max_time_s` and its arrival at `min_velocity_m_per_s` and `pulse_duration_s` after (None:
    no bound), tapered inside over `taper_duration_s`."""

    min_time_s: float | None
    max_time_s: float | None
    min_velocity_m_per_s: float | None
    max_velocity_m_per_s: float | None
    pulse_duration_s: float  # one sample where the mute leaves it to None
    taper_duration_s: float  # its taper's samples, in seconds of the record


class RecordCard(Card):
    """A record's card: its measures, what the windows took of it, its mute."""

    x_m: float | None  # its shot along the line; None: no source (passive)
    windows: tuple[str, ...]  # the windows that stack it
    excluded_traces: tuple[int, ...]
    muting: RecordMuting | None  # None: not muted


class RecordGather(Model):
    """A record as the windows used it (preprocessed), for the wiggle plot along the line."""

    name: str
    positions_m: tuple[float, ...]  # along the line, each trace's receiver
    source_position_m: float | None  # the shot's; None: none (passive)
    # Each trace's distance from the shot, along the ground as sigpipe's mute measures it; None:
    # no shot (passive).
    offsets_m: tuple[float, ...] | None
    time_step_s: float  # between the samples kept
    traces: tuple[tuple[float, ...], ...]  # each normalized to its largest value, or the record's
    excluded: tuple[int, ...]  # the traces left out of the windows


class WindowReports(Model):
    """A window as sigpipe measured it, each unit's report beside it: its image's, with its
    stacks of correlations' on a passive or passive-active line (a stack each geometry, their fk
    selection's among them), and its mode 0's."""

    image: ImageReport | None  # None: no image, or saved without its report
    stacks: tuple[SignalReport, ...]  # in their order (window_stacks'); none in an active window
    mode_0: CurveReport | None  # None: no mode 0, or saved without its report
    no_report: bool  # one of its units saved without its report

    @property
    def image_measures(self) -> tuple[Measure, ...]:
        """Its image's measures, its stacks' with them."""
        found = (self.image, *self.stacks)
        return tuple(measure for one in found if one is not None for measure in one.measures)


class ThinnedProfile(Model):
    """A shear velocity profile as a view draws it (pac.views.thinned_profile): the column's
    layers, their top depths and Vs, and the kept models' spread of Vs, at its depths: the 10th and
    90th percentiles and the relative uncertainty U, (P90 - P10) / (2 P50)."""

    top_depths_m: Float64Array
    shear_velocities_m_per_s: Float64Array
    spread_depths_m: Float64Array
    spread_low_shear_velocities_m_per_s: Float64Array
    spread_high_shear_velocities_m_per_s: Float64Array
    relative_uncertainties: Float64Array


class ShearVelocityProfile(ThinnedProfile):
    """A window's model against depth, for the profile plot: sigpipe's thinned profile (the model's
    shear velocities by layer, the kept models' spread of them: their 10th and 90th percentiles,
    as the curve's, and their relative uncertainty U = (P90 - P10) / (2 P50)) with the model's
    name, where the kept models place layer boundaries, how deep the models go and how deep the
    data inform them."""

    model: ModelName
    # Per `interface_depth_step_m` from the surface down: the fraction of the kept models placing a
    # layer boundary there; None: not known (no report).
    interface_fractions: tuple[float, ...] | None
    interface_depth_step_m: float = INTERFACE_DEPTH_STEP_M
    max_depth_m: float  # the bottom of the models sigpipe builds
    informed_depth_m: float | None  # how deep the data inform them; None: to the bottom, or unknown
    max_half_space_depth_m: float  # the deepest the half-space's top could be (the prior's)


class FitCurve(Model):
    """The picked curve, and the one the model gives back: of one wave's mode, by its velocity
    type."""

    wave_type: WaveType
    velocity_type: VelocityType
    mode: int
    observed_frequencies_hz: tuple[float, ...]
    observed_velocities_m_per_s: tuple[float, ...]
    observed_velocity_stds_m_per_s: tuple[float, ...]  # empty without them
    predicted_frequencies_hz: tuple[float, ...]
    predicted_velocities_m_per_s: tuple[float, ...]
    # The kept models' curves at the picked frequencies, their 10th and 90th percentiles (the
    # density figure's band); empty for an older inversion, or a petrophysical one.
    spread_frequencies_hz: tuple[float, ...] = ()
    spread_low_velocities_m_per_s: tuple[float, ...] = ()
    spread_high_velocities_m_per_s: tuple[float, ...] = ()


class Convergence(Model):
    """One parameter of the model: its prior, what the inversion found of it (the posterior's
    median and its 10th and 90th percentiles, over every chain), and how well the chains
    sampled it."""

    parameter: str  # vs1, ..., thick1, ... (layers from the top)
    prior: tuple[float, float] | None
    median: float | None
    low: float | None  # 10 % of the samples below
    high: float | None  # 10 % above
    rhat: float | None
    ess: float | None
    autocorrelation: float | None
    step: float | None  # the sampler's step, as it ran
    fixed: float | None = None  # the value, fixed: not sampled, so no prior, spread or measure
    # The step is a fraction of the value (the layers chosen by the data move the logarithm of Vs
    # and of the noise factor); else it is in the parameter's own unit.
    step_relative: bool


class InversionCard(Card):
    """A window's card: its model, its fit, how well its chains sampled, and what it ran with."""

    inverted: bool
    prior: AnyPrior | None  # as run: the free layering's bounds found from the curves
    sampling: Sampling | None
    acceptance_fractions: tuple[float, ...]  # per chain
    # When the data chose the layers: each move's acceptance and step (relative to the value), the
    # chains' medians, and the fraction of the exchanges between tempered copies accepted; none in
    # older runs.
    move_acceptance_fractions: dict[str, float] = Field(default_factory=dict)
    move_step_fractions: dict[str, float] = Field(default_factory=dict)
    exchange_fraction: float | None = None
    chain_sample_count: int
    convergence: tuple[Convergence, ...]
    # The monitored model's (the ensemble's; the smooth median's in older measures), then the
    # layered median's.
    fits: tuple[ModelFit, ...]
    bound_fractions: tuple[BoundFraction, ...]  # the most piled first
    profile: ShearVelocityProfile | None
    curves: tuple[FitCurve, ...]  # each curve it inverted, in their order; none: not inverted
    # The figures the inversion saved, each its file's name in the window (the run's figures'
    # route serves it).
    figures: dict[FigureName, str]


class SoilColumn(Model):
    """A window's soils, top down, the last a half-space (their names, sigpipe's soil_name's),
    and their legend (`soil_colors`: sigpipe's soil_colors of them, each soil's colour)."""

    soils: tuple[str, ...]
    soil_colors: dict[str, str]
    thicknesses_m: tuple[float, ...]
    coordination_numbers: tuple[float, ...]  # the grains'
    water_table_depth_m: float


class PetroCard(Card):
    """A window's card: its soil column, its fit, whether the model covers its curve."""

    model: str | None  # the Silex model
    column: SoilColumn | None
    curves: tuple[FitCurve, ...]  # its mode 0's, once inverted; none: not inverted
    fit: ModelFit | None
    gaps: tuple[RangeGap, ...]  # how its curve falls outside the model's range


class MeasuringRequest(Request):
    """Run `folder` (<profile>/<run_id>, as the inversions' bodies name a run) measured again."""

    folder: str
