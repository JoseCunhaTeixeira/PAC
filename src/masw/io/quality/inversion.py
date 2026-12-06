"""The quality of a run's seismic inversions: what sigpipe measures of each window's posterior
(sigpipe.algorithms.inversion.measuring: fits by band, R-hat, effective samples, autocorrelation,
acceptance, piling at the prior's bounds, the depth the data inform) against their limits, the
model itself and the curve it gives back, the chains, and the parameters it was inverted with.
Shown along the line at each window's middle: the inversion strip of Visualization, and the
selected window's card. A window's measures are read from the report sigpipe saves beside its
inversion (its ModelReport), its chains from those sigpipe saves with it (load_chains)."""

import logging
import statistics
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from masw.io.paths import FileUnreadable
from masw.io.quality.files import NeedsMeasuring, folder_path
from masw.io.quality.view import (
    NO_REPORT,
    Card,
    Cell,
    Overview,
    Sentence,
    Setting,
    States,
    Track,
    grouped,
    measured_status,
    number,
    plural,
    span,
    state_lines,
    warnings,
)
from sigpipe.algorithms.inversion.measuring import (
    INTERFACE_DEPTH_STEP,
    BoundShare,
    InversionMeasures,
    ModelFit,
    informed_depth,
)
from sigpipe.algorithms.inversion.seismic.parameters import InversionParameters
from sigpipe.algorithms.quality.model import ModelLimits, ModelReport, model_depth
from sigpipe.dataio.inversion.files import (
    PARAMETERS_FILE,
    SAMPLES_FILE,
    DispersionSpread,
    WindowParameters,
    load_dispersion_spread,
    load_parameters,
    load_shear_velocity_spread,
    model_path,
)
from sigpipe.dataio.inversion.line import (
    DEFAULT_MODEL,
    ModelName,
    picked_curve,
    predicted_curve,
    window_model,
)
from sigpipe.dataio.inversion.window import (
    CHAINS_FIGURE,
    IMAGE_FIGURE,
    MARGINALS_FIGURE,
    WINDOW_FIGURE,
    Chains,
    load_chains,
    series_order,
    series_priors,
)
from sigpipe.dataio.run import window_folders, xmid_of
from sigpipe.dataio.run.reports import load_report
from sigpipe.objects.dispersion import DispersionCurve, VelocityType, WaveType

logger = logging.getLogger(__name__)

PROFILE_POINTS = 400  # the most layers a profile keeps of a smooth model
BAND_NAMES = {3: ("short", "middle", "long")}
# A model's name in a sentence.
MODEL_WORDS: dict[str, str] = {
    "ensemble": "The median of the ensemble",
    "median": "The layered median",
    "smooth_median": "The smooth median",
    "best": "The layered best model",
    "smooth_best": "The smooth best model",
}
# The share of proposals the trial runs aimed at (%), for older runs.
TRIAL_BAND = (20.0, 30.0)
type FigureName = Literal["marginals", "density_curves", "dispersion_image", "chains"]
FIGURES: dict[FigureName, str] = {
    "marginals": MARGINALS_FIGURE,
    "density_curves": WINDOW_FIGURE,
    "dispersion_image": IMAGE_FIGURE,
    "chains": CHAINS_FIGURE,
}


class ShearVelocityProfile(BaseModel):
    """A window's model against depth, for the profile plot: its shear velocities by layer, the
    kept models' spread (their 10th and 90th percentiles, as the curve's), how deep the models go
    and how deep the data inform them."""

    model_config = ConfigDict(frozen=True)

    model: ModelName
    top_depths: tuple[float, ...]  # m, each layer's top, the half-space's last
    shear_velocities: tuple[float, ...]  # m/s
    spread_depths: tuple[float, ...] = ()  # m; none without the kept models
    spread_low_shear_velocities: tuple[float, ...] = ()  # m/s, their 10th percentile at each depth
    spread_high_shear_velocities: tuple[float, ...] = ()  # m/s, their 90th
    # %, their relative uncertainty at each depth, U = (P90 - P10) / (2 P50)
    shear_velocity_uncertainties: tuple[float, ...] = ()
    # %, per `interface_depth_step` (m) from the surface down: the share of the kept models
    # placing a layer boundary there
    interface_shares: tuple[float, ...] = ()
    interface_depth_step: float = INTERFACE_DEPTH_STEP
    max_depth: float  # m, the bottom of the models sigpipe builds
    # m, how deep the data inform them; None: to the bottom, or unknown
    informed_depth: float | None
    max_half_space_depth: float  # m, the deepest the half-space's top could be (the prior's)


class FitCurve(BaseModel):
    """The picked curve, and the one the model gives back: of one wave's mode, by its velocity
    type."""

    model_config = ConfigDict(frozen=True)

    wave_type: WaveType
    velocity_type: VelocityType
    mode: int
    observed_frequencies: tuple[float, ...]
    observed_velocities: tuple[float, ...]
    observed_velocity_stds: tuple[float, ...]  # empty without them
    predicted_frequencies: tuple[float, ...]
    predicted_velocities: tuple[float, ...]
    # The kept models' curves at the picked frequencies, their 10th and 90th percentiles (the
    # density figure's band); empty for an older inversion, or a petrophysical one.
    spread_frequencies: tuple[float, ...] = ()
    spread_low_velocities: tuple[float, ...] = ()
    spread_high_velocities: tuple[float, ...] = ()


class Convergence(BaseModel):
    """One parameter of the model: its prior, what the inversion found of it (the posterior's
    median and its 10th and 90th percentiles, over every chain), and how well the chains
    sampled it."""

    model_config = ConfigDict(frozen=True)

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
    # "%": a step relative to the value (the layers chosen by the data move the logarithm of
    # Vs and of the noise factor); empty: in the parameter's own unit, or no step.
    step_unit: str


class InversionCard(Card):
    """A window's card: its model, its fit, how well its chains sampled, and what it ran with."""

    inverted: bool
    parameters: InversionParameters | None  # as run: each step as the trial runs tuned it
    tuning: tuple[tuple[float, float], ...]  # each trial run's step factor and acceptance (%)
    step_factor: float | None  # the factor the run kept; None: steps not tuned
    acceptance: tuple[float, ...]  # %, per chain
    # When the data chose the layers: each move's acceptance (%) and step (relative, %), the
    # chains' medians, and the exchanges between tempered copies accepted (%); none in older runs.
    moves: dict[str, float] = Field(default_factory=dict)
    move_steps: dict[str, float] = Field(default_factory=dict)
    exchanges: float | None = None
    samples_per_chain: int
    convergence: tuple[Convergence, ...]
    # The monitored model's (the ensemble's; the smooth median's in older measures), then the
    # layered median's.
    fits: tuple[ModelFit, ...]
    at_bounds: tuple[BoundShare, ...]  # the most piled first
    profile: ShearVelocityProfile | None
    curve: FitCurve | None
    figures: tuple[FigureName, ...]  # the figures the inversion saved


def window_report(folder: Path) -> tuple[WindowParameters, ModelReport | None] | None:
    """The parameters window `folder` was inverted with and its inversion's report (sigpipe's,
    beside its samples); None when it holds no inversion sigpipe saved its samples for. No
    report when none is as new as its samples: an inversion saved without its report, not
    measured. Measures an older rule read the depth informed with are shown without it
    (informed_depth)."""
    if not (folder / PARAMETERS_FILE).exists() or not (folder / SAMPLES_FILE).exists():
        return None
    return load_parameters(folder / PARAMETERS_FILE), load_report(
        folder / SAMPLES_FILE, ModelReport
    )


def step_factor(tuning: tuple[tuple[float, float], ...]) -> float | None:
    """The factor on every step the trial runs settled on: the last trial's, when its acceptance
    fell within the middle half of the target band, else the one closest to the band's middle."""
    if not tuning:
        return None
    low, high = TRIAL_BAND
    middle, margin = (low + high) / 2, (high - low) / 4
    factor, rate = tuning[-1]
    if low + margin <= rate <= high - margin:
        return factor
    return min(tuning, key=lambda trial: abs(trial[1] - middle))[0]


def inversion_overview(folder: str) -> Overview:
    """Each window at its middle: its measures against their limits, and how deep the data
    inform its model of the depth modelled."""
    run_folder = folder_path(folder)
    cells: list[Cell] = []
    informed: list[float] = []
    states = States(none="not inverted")
    for unit in window_folders(run_folder):
        x = xmid_of(unit)
        measured = window_report(run_folder / unit)
        report = measured[1] if measured is not None else None
        if measured is None or report is None:
            if measured is None:
                states.add("none")
                said = "Not inverted"
            else:
                states.add_no_report()
                said = NO_REPORT.capitalize()
            cells.append(
                Cell(key=unit, x=x, status="none", hover=(f"xmid {number(x, 4)} m", said), modes=())
            )
            continue
        measures, metrics = report.inversion, report.measures
        status = states.add(measured_status(metrics))
        bottom = measures.depth_max_m
        useful = informed_depth(measures)
        hover = [f"xmid {number(x, 4)} m", *state_lines(status, metrics)]
        layers = _layers(len(measures.vs_layers))
        hover.append(f"{layers[:1].upper()}{layers[1:]}, modelled to {number(bottom)} m")
        if useful is not None:
            informed.append(useful)
            hover.append(
                f"Informed to {number(useful)} m"
                + (", its bottom" if measures.useful_depth_m is None else "")
            )
        misfits = [band.misfit for band in measures.fits[0].bands if band.misfit is not None]
        if misfits:
            hover.append(f"Misfit {number(max(misfits), 2)} at worst")
        cells.append(
            Cell(
                key=unit,
                x=x,
                status=status,
                hover=tuple(hover),
                value=useful,
                total=bottom,
                modes=(),
            )
        )
    said = [plural(len(cells), "window"), *states.counts()]
    if informed:
        said.append(f"informed from {number(min(informed))} to {number(max(informed))} m deep")
    return Overview(
        summary=" · ".join(said),
        legend=states.legend(),
        cells=tuple(cells),
        track=Track(
            label="Depth informed, of the depth modelled (m)", short="Depth informed", kind="depth"
        ),
    )


def inversion_settings(parameters: InversionParameters) -> tuple[Setting, ...]:
    """What a window's inversion ran with (`parameters`), as PAC's inversion page set it."""
    free = parameters.free if parameters.layering == "free" else None
    if free is not None:
        layers = ("chosen by the data", f"{free.max_layers} layers at most")
        vs = (free.vs_min or 0.0, free.vs_max or 0.0)
        thinnest = free.depth_min or 0.0
    else:
        layers = (str(parameters.n_layers - 1), "over a half-space")
        vs = (
            min(layer.bounds[0] for layer in parameters.vs_layers),
            max(layer.bounds[1] for layer in parameters.vs_layers),
        )
        thinnest = min(layer.bounds[0] for layer in parameters.thickness_layers)
    return (
        Setting(
            key="layers", label="Layers", value=layers[0], detail=layers[1], why="", origin="you"
        ),
        Setting(key="vs", label="Vs bounds", value=span(*vs, "m/s", 4), why="", origin="you"),
        Setting(
            key="thickness",
            label="Shallowest interface" if free is not None else "Thinnest layer",
            value=f"{number(thinnest)} m",
            why="",
            origin="you",
        ),
        Setting(
            key="depth",
            label="Deepest interface",
            value=f"{number(model_depth(parameters))} m at most",
            why="",
            origin="you",
        ),
        Setting(
            key="drop",
            label="Vs drop",
            value=f"{number(100 * parameters.max_vs_drop)} % at most",
            detail="from a layer to the next",
            why="",
            origin="you",
        ),
        Setting(
            key="ratio",
            label="Vp/Vs",
            value=number(parameters.compressional_to_shear_ratio),
            detail="in every layer",
            why="",
            origin="you",
        ),
        Setting(
            key="effort",
            label="Sampling",
            value=f"{grouped(parameters.n_iterations)} iterations",
            detail=f"{grouped(parameters.n_burnin_iterations)} burn-in · "
            f"{plural(parameters.n_chains, 'chain')}",
            why="",
            origin="you",
        ),
    )


def inversion_card(folder: str, xmid: float, model: ModelName = DEFAULT_MODEL) -> InversionCard:
    run_folder = folder_path(folder)
    unit = f"xmid_{xmid:.2f}"
    window = run_folder / unit
    if not window.is_dir():
        raise ValueError(f"No window for folder={folder}, xmid={xmid}")
    limits = ModelLimits()
    measured = window_report(window)
    title = f"xmid {number(xmid, 4)} m"
    if measured is None:
        return _not_inverted(unit, title)
    ran, report = measured
    parameters = ran.parameters
    # What its files hold, shown; what only its report holds, none without it.
    measures = report.inversion if report is not None else None
    metrics = report.measures if report is not None else ()
    said: list[Sentence] = []
    if measures is not None:
        said += _depth_sentences(parameters, measures, limits)
        said += _fit_sentences(measures, limits, model)
        said.append(_convergence_sentence(measures, limits))
    said += _run_sentences(parameters, ran.tuning)
    said += warnings(metrics)
    return InversionCard(
        key=unit,
        settings=inversion_settings(parameters),
        status=measured_status(metrics) if report is not None else "none",
        # The layers given: their count; chosen by the data, the ensemble has none of its own.
        title=f"{title} · {_layers(len(parameters.vs_layers))}"
        if parameters.layering == "fixed"
        else title,
        sentences=tuple(said),
        measures=metrics,
        no_report=report is None,
        inverted=True,
        parameters=parameters,
        tuning=ran.tuning,
        step_factor=step_factor(ran.tuning),
        acceptance=measures.acceptance if measures is not None else (),
        moves=ran.moves,
        move_steps=_relative_steps(measures.steps)
        if measures is not None and parameters.layering == "free"
        else {},
        exchanges=ran.exchanges,
        samples_per_chain=measures.samples_per_chain if measures is not None else 0,
        convergence=_rows(parameters, measures) if measures is not None else (),
        fits=measures.fits if measures is not None else (),
        at_bounds=measures.at_bounds if measures is not None else (),
        profile=_profile(window, model, parameters, measures),
        curve=_curve(window, model),
        figures=tuple(name for name, file in FIGURES.items() if (window / file).exists()),
    )


def inversion_chains(folder: str, xmid: float) -> Chains:
    """The window's chains as sigpipe saved them with its inversion (load_chains): each series'
    trace and marginal per chain."""
    window = folder_path(folder) / f"xmid_{xmid:.2f}"
    if not (window / SAMPLES_FILE).exists():
        raise ValueError(f"No inversion with its samples for folder={folder}, xmid={xmid}")
    chains = load_chains(window)
    if chains is None:
        raise NeedsMeasuring
    return chains


def figure_path(folder: str, xmid: float, name: FigureName) -> Path:
    path = folder_path(folder) / f"xmid_{xmid:.2f}" / FIGURES[name]
    if not path.exists():
        raise ValueError(f"No {name} figure for folder={folder}, xmid={xmid}")
    return path


def _not_inverted(unit: str, title: str) -> InversionCard:
    """The card of a window without an inversion."""
    return InversionCard(
        key=unit,
        status="none",
        title=title,
        sentences=(Sentence(mark="info", text="Not inverted."),),
        inverted=False,
        parameters=None,
        tuning=(),
        step_factor=None,
        acceptance=(),
        samples_per_chain=0,
        convergence=(),
        fits=(),
        at_bounds=(),
        profile=None,
        curve=None,
        figures=(),
    )


def _depth_sentences(
    parameters: InversionParameters, measures: InversionMeasures, limits: ModelLimits
) -> list[Sentence]:
    """How much of the model the data inform: down to where the kept models' relative
    uncertainty of Vs, U(z) = (P90 - P10) / (2 P50), gets above a limit, but at an interface they
    place at depths a little apart (sigpipe's useful_depth); its definition, on the measure's
    hover."""
    if informed_depth(measures) is None:
        return []
    bottom = measures.depth_max_m
    useful = measures.useful_depth_m
    enough = limits.min_useful_share * model_depth(parameters)
    if useful is None:
        return [
            Sentence(
                mark="pass", text=f"The data inform the whole model, down to {number(bottom)} m."
            )
        ]
    if useful <= 0:
        return [
            Sentence(mark="warn", text=f"The data inform none of the {number(bottom)} m modelled.")
        ]
    return [
        Sentence(
            mark="pass" if useful >= enough else "warn",
            text=f"The data inform it down to {number(useful)} m of the {number(bottom)} m "
            "modelled.",
        )
    ]


def _fit_sentences(
    measures: InversionMeasures, limits: ModelLimits, model: ModelName
) -> list[Sentence]:
    """How `model` fits its curve when measured, else the monitored model, named: its worst
    band against the limit."""
    fit = next((one for one in measures.fits if one.model == model), measures.fits[0])
    names = BAND_NAMES.get(len(fit.bands))
    said: list[Sentence] = []
    known = [(band.misfit, i) for i, band in enumerate(fit.bands) if band.misfit is not None]
    if known:
        worst, at = max(known)
        limit = number(limits.max_misfit)
        who = MODEL_WORDS.get(fit.model, fit.model)
        where = f" at the {names[at]} wavelengths" if names else ""
        said.append(
            Sentence(
                mark="pass",
                text=f"{who} fits its curve: misfit {worst:.2f} at worst, {limit} allowed.",
            )
            if worst <= limits.max_misfit
            else Sentence(
                mark="warn",
                text=f"{who} misfits its curve: {worst:.2f}{where}, {limit} allowed.",
            )
        )
    if fit.n_missing:
        below = (
            f" below {number(fit.lowest_missing_hz)} Hz"
            if fit.lowest_missing_hz is not None
            else ""
        )
        said.append(
            Sentence(
                mark="warn",
                text=f"The model has no fundamental mode at {plural(fit.n_missing, 'picked point')}"
                f"{below}.",
            )
        )
    return said


def _convergence_sentence(measures: InversionMeasures, limits: ModelLimits) -> Sentence:
    """Whether the chains agree on Vs at the depths watched, and hold enough independent
    samples; their numbers in the measures."""
    rhat, ess, _ = _convergence(measures)
    agree = rhat is not None and rhat <= limits.max_rhat
    enough = ess is None or ess >= limits.min_ess
    watched = len(measures.watched)
    at = f" on Vs at the {plural(watched, 'depth')} watched" if watched else ""
    if not agree:
        return Sentence(mark="warn", text=f"The chains disagree{at}.")
    if not enough:
        return Sentence(
            mark="warn", text=f"The chains agree{at}, but hold few independent samples."
        )
    return Sentence(mark="pass", text=f"The chains agree{at}.")


def _run_sentences(
    parameters: InversionParameters, tuning: tuple[tuple[float, float], ...]
) -> list[Sentence]:
    """The inversion's steps' tuning; the values fixed, layer by layer. What it ran with is in
    its settings."""
    said: list[Sentence] = []
    if tuning:
        said.append(
            Sentence(mark="info", text=f"Its steps tuned in {plural(len(tuning), 'trial run')}.")
        )
    if fixed := _fixed(parameters):
        said.append(Sentence(mark="info", text=f"Fixed, not sampled: {fixed}."))
    return said


def _fixed(parameters: InversionParameters) -> str:
    """The values fixed, not sampled, top down: "layer 1's thickness 3 m, layer 2's Vs 450 m/s"."""
    said: list[str] = []
    if parameters.layering != "fixed":
        return ""
    last = len(parameters.vs_layers) - 1
    for i, vs in enumerate(parameters.vs_layers):
        name = "the half-space's" if i == last else f"layer {i + 1}'s"
        thickness = parameters.thickness_layers[i].thickness_fixed if i < last else None
        if thickness is not None:
            said.append(f"{name} thickness {number(thickness)} m")
        if vs.vs_fixed is not None:
            said.append(f"{name} Vs {number(vs.vs_fixed)} m/s")
    return ", ".join(said)


def _profile(
    window: Path,
    model: ModelName,
    parameters: InversionParameters,
    measures: InversionMeasures | None,
) -> ShearVelocityProfile | None:
    """Window `window`'s `model` against depth, the kept models' spread about it; its measures'
    interfaces and the depth informed with them (`measures`, its report's: none without it)."""
    try:
        velocity = window_model(window, model)
    except ValidationError as exc:
        raise FileUnreadable(f"{window.name}/{model_path(window, model).name}") from exc
    if velocity is None:
        return None
    top_depths = np.concatenate(([0.0], np.cumsum(velocity.thicknesses)[:-1]))
    stride = max(1, -(-top_depths.size // PROFILE_POINTS))
    keep = np.unique(np.concatenate((np.arange(0, top_depths.size, stride), [top_depths.size - 1])))
    depths, lows, highs, uncertainties = _models_spread(window)
    return ShearVelocityProfile(
        model=model,
        top_depths=tuple(round(float(value), 3) for value in top_depths[keep]),
        shear_velocities=tuple(round(float(value), 1) for value in velocity.shear_velocities[keep]),
        spread_depths=tuple(round(float(value), 3) for value in depths),
        spread_low_shear_velocities=tuple(round(float(value), 1) for value in lows),
        spread_high_shear_velocities=tuple(round(float(value), 1) for value in highs),
        shear_velocity_uncertainties=tuple(round(100 * float(value), 1) for value in uncertainties),
        interface_shares=tuple(round(100 * share, 1) for share in measures.interfaces)
        if measures is not None
        else (),
        max_depth=measures.depth_max_m if measures is not None else parameters.bottom,
        informed_depth=measures.useful_depth_m
        if measures is not None and informed_depth(measures) is not None
        else None,
        max_half_space_depth=model_depth(parameters),
    )


def _models_spread(window: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The kept models' shear velocities at PROFILE_POINTS depths at most (the band saved with
    the inversion), as their 10th and 90th percentiles (the curve's band's) and their relative
    uncertainty U: depths, lows, highs, U; empty without the band (an inversion saved before it
    was)."""
    spread = load_shear_velocity_spread(window)
    if spread is None:
        empty = np.zeros(0)
        return empty, empty, empty, empty
    keep = np.arange(0, spread.depths.size, max(1, -(-spread.depths.size // PROFILE_POINTS)))
    return (
        spread.depths[keep],
        spread.low_shear_velocities[keep],
        spread.high_shear_velocities[keep],
        spread.uncertainties()[keep],
    )


def _curve(window: Path, model: ModelName) -> FitCurve | None:
    observed = picked_curve(window, 0)
    if observed is None:
        return None
    kind = (observed.wave_type, observed.velocity_type, observed.mode)
    spread = load_dispersion_spread(window).get(kind)
    return fit_curve(observed, predicted_curve(window, observed, model), spread)


def fit_curve(
    observed: DispersionCurve,
    predicted: DispersionCurve | None,
    spread: DispersionSpread | None = None,
) -> FitCurve:
    """The picked curve and the one a model gives back, for the fit plot, with the kept models'
    spread around it when saved (where some models have the mode)."""
    stds = observed.velocity_stds
    band: tuple[tuple[float, ...], ...] = ((), (), ())
    if spread is not None:
        known = np.isfinite(spread.low_velocities) & np.isfinite(spread.high_velocities)
        band = tuple(
            _rounded(values[known])
            for values in (spread.frequencies, spread.low_velocities, spread.high_velocities)
        )
    return FitCurve(
        wave_type=observed.wave_type,
        velocity_type=observed.velocity_type,
        mode=observed.mode,
        observed_frequencies=_rounded(observed.frequencies),
        observed_velocities=_rounded(observed.velocities),
        observed_velocity_stds=_rounded(stds) if stds is not None else (),
        predicted_frequencies=_rounded(predicted.frequencies) if predicted is not None else (),
        predicted_velocities=_rounded(predicted.velocities) if predicted is not None else (),
        spread_frequencies=band[0],
        spread_low_velocities=band[1],
        spread_high_velocities=band[2],
    )


def _rounded(values: Iterable[float] | np.ndarray) -> tuple[float, ...]:
    return tuple(round(float(value), 3) for value in values)


def _convergence(measures: InversionMeasures) -> tuple[float | None, float | None, float | None]:
    """The chains' worst R-hat, fewest effective samples (on the series judged) and median
    acceptance."""
    judged = _judged(measures)
    rhats = [value for name, value in measures.rhat.items() if value is not None and name in judged]
    esses = [value for name, value in measures.ess.items() if value is not None and name in judged]
    acceptance = round(statistics.median(measures.acceptance), 2) if measures.acceptance else None
    return max(rhats, default=None), min(esses, default=None), acceptance


def _judged(measures: InversionMeasures) -> set[str]:
    """The series the chains are judged on: Vs at depths; every one for older runs."""
    return set(measures.watched) or set(measures.rhat)


def _layers(n_layers: int) -> str:
    """A model's layers in words: "3 layers over a half-space", "a half-space alone"."""
    if n_layers <= 1:
        return "a half-space alone"
    return f"{plural(n_layers - 1, 'layer')} over a half-space"


def _relative_steps(steps: dict[str, float]) -> dict[str, float]:
    """Steps in the logarithm of the values moved, as percentages of the values."""
    return {move: round(100 * step, 2) for move, step in steps.items()}


def _step(
    name: str, parameters: InversionParameters, steps: dict[str, float]
) -> tuple[float | None, str]:
    """A series' step as the sampler ran it, and its unit: when the data chose the layers, Vs at
    a depth moves by the Vs move's step, the noise factor by its own, both relative (%)."""
    if parameters.layering != "free":
        return steps.get(name), ""
    move = "vs" if name.startswith("vs@") else name if name == "noise" else None
    step = steps.get(move) if move is not None else None
    return (round(100 * step, 2), "%") if step is not None else (None, "")


def _rows(parameters: InversionParameters, measures: InversionMeasures) -> tuple[Convergence, ...]:
    """Each series' prior, posterior and sampling, as its report measured them: Vs at the
    depths watched, then the layers' own values when given (Vs first, top down; a value fixed, as
    it was), the number of layers, the noise factor."""
    priors = series_priors(parameters, measures.rhat)
    fixed = parameters.fixed()
    rows: list[Convergence] = []
    for name in sorted(set(measures.rhat) | set(fixed), key=series_order):
        if name in fixed:
            rows.append(
                Convergence(
                    parameter=name,
                    prior=None,
                    median=fixed[name],
                    low=None,
                    high=None,
                    rhat=None,
                    ess=None,
                    autocorrelation=None,
                    step=None,
                    step_unit="",
                    fixed=fixed[name],
                )
            )
            continue
        step, step_unit = _step(name, parameters, measures.steps)
        low, median, high = measures.percentiles.get(name, (None, None, None))
        rows.append(
            Convergence(
                parameter=name,
                prior=priors.get(name),
                median=median,
                low=low,
                high=high,
                rhat=measures.rhat.get(name),
                ess=measures.ess.get(name),
                autocorrelation=measures.autocorrelation.get(name),
                step=step,
                step_unit=step_unit,
            )
        )
    return tuple(rows)
