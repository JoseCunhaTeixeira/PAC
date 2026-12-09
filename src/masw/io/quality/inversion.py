"""The quality of a run's seismic inversions: what sigpipe measures of each window's posterior
(sigpipe.algorithms.measures.model: fits by band, R-hat, effective samples, autocorrelation,
acceptance, piling at the prior's bounds, the depth the data inform) against their limits, the
model itself and the curve it gives back, the chains, and the prior and sampling it was inverted with.
Shown along the line at each window's middle: the inversion strip of Visualization, and the
selected window's card. A window's inversion is read from its result (sigpipe's InversionResult),
its measures from the report sigpipe saves beside it (its ModelReport), its chains from those
sigpipe saves with it (load_chains)."""

import logging
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Literal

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
from sigpipe.algorithms.grounds.sections.velocity import DEFAULT_MODEL
from sigpipe.algorithms.inversion.dispersion.seismic.chains import series_order, series_priors
from sigpipe.algorithms.inversion.dispersion.seismic.posterior import predicted_curve
from sigpipe.algorithms.measures.model import informed_depth, model_depth
from sigpipe.applications.line.folder import window_folders, xmid_of
from sigpipe.applications.line.inversion import (
    CHAINS_FIGURE,
    IMAGE_FIGURE,
    MARGINALS_FIGURE,
    RESULT_FILE,
    WINDOW_FIGURE,
    is_inverted,
    load_chains,
    load_result,
    picked_curve,
)
from sigpipe.figures.grounds import ThinnedProfile, thinned_profile
from sigpipe.objects.dispersion.dispersion import DispersionCurve, VelocityType, WaveType
from sigpipe.objects.inversion.chains import Chains
from sigpipe.objects.inversion.inversion import (
    AnyPrior,
    DispersionSpread,
    FixedLayers,
    FreeLayers,
    InversionResult,
    ModelName,
    Sampling,
)
from sigpipe.objects.measures.report import (
    INTERFACE_DEPTH_STEP_M,
    BoundFraction,
    InversionMeasures,
    Measure,
    ModelFit,
    ModelReport,
    report_path,
    reported,
)

logger = logging.getLogger(__name__)

# A model's name in a sentence.
MODEL_WORDS: dict[str, str] = {
    "ensemble": "The median of the ensemble",
    "median": "The layered median",
    "smooth_median": "The smooth median",
    "best": "The layered best model",
    "smooth_best": "The smooth best model",
}
type FigureName = Literal["marginals", "density_curves", "dispersion_image", "chains"]
FIGURES: dict[FigureName, str] = {
    "marginals": MARGINALS_FIGURE,
    "density_curves": WINDOW_FIGURE,
    "dispersion_image": IMAGE_FIGURE,
    "chains": CHAINS_FIGURE,
}


class ShearVelocityProfile(ThinnedProfile):
    """A window's model against depth, for the profile plot: sigpipe's thinned profile (the model's
    shear velocities by layer, the kept models' spread of them: their 10th and 90th percentiles,
    as the curve's, and their relative uncertainty U = (P90 - P10) / (2 P50)) with the model's
    name, where the kept models place layer boundaries, how deep the models go and how deep the
    data inform them."""

    model: ModelName
    # Per `interface_depth_step_m` from the surface down: the fraction of the kept models placing a
    # layer boundary there.
    interface_fractions: tuple[float, ...] = ()
    interface_depth_step_m: float = INTERFACE_DEPTH_STEP_M
    max_depth_m: float  # the bottom of the models sigpipe builds
    informed_depth_m: float | None  # how deep the data inform them; None: to the bottom, or unknown
    max_half_space_depth_m: float  # the deepest the half-space's top could be (the prior's)


class FitCurve(BaseModel):
    """The picked curve, and the one the model gives back: of one wave's mode, by its velocity
    type."""

    model_config = ConfigDict(frozen=True)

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
    curve: FitCurve | None
    figures: tuple[FigureName, ...]  # the figures the inversion saved


def window_result(window: Path) -> InversionResult | None:
    """Window `window`'s inversion, sigpipe's result; None when it holds none. Raises
    FileUnreadable when its file does not read."""
    try:
        return load_result(window)
    except ValidationError as exc:
        raise FileUnreadable(f"{window.name}/{RESULT_FILE}") from exc


def window_report(window: Path) -> ModelReport | None:
    """Window `window`'s inversion's report (sigpipe's, beside its result); None when none is as
    new as its result: an inversion saved without its report, not measured."""
    unit = window / RESULT_FILE
    return ModelReport.load(report_path(unit)) if reported(unit) else None


def inversion_overview(folder: str) -> Overview:
    """Each window at its middle: its measures against their limits, and how deep the data
    inform its model of the depth modeled."""
    run_folder = folder_path(folder)
    cells: list[Cell] = []
    informed_depths_m: list[float] = []
    states = States(none="not inverted")
    for unit in window_folders(run_folder):
        xmid_m = xmid_of(unit)
        inverted = is_inverted(run_folder / unit)
        report = window_report(run_folder / unit) if inverted else None
        if report is None:
            if not inverted:
                states.add("none")
                said = "Not inverted"
            else:
                states.add_no_report()
                said = NO_REPORT.capitalize()
            cells.append(
                Cell(
                    key=unit,
                    x_m=xmid_m,
                    status="none",
                    hover=(f"xmid {number(xmid_m, 4)} m", said),
                    modes=(),
                )
            )
            continue
        measures, metrics = report.inversion, report.measures
        status = states.add(measured_status(metrics))
        bottom_depth_m = measures.max_depth_m
        informed_depth_m = informed_depth(measures)
        hover = [f"xmid {number(xmid_m, 4)} m", *state_lines(status, metrics)]
        layers = _layers(len(measures.layered_shear_velocities_m_per_s))
        hover.append(f"{layers[:1].upper()}{layers[1:]}, modeled to {number(bottom_depth_m)} m")
        informed_depths_m.append(informed_depth_m)
        hover.append(
            f"Informed to {number(informed_depth_m)} m"
            + (", its bottom" if measures.useful_depth_m is None else "")
        )
        misfits = [band.misfit for band in measures.fits[0].bands if band.misfit is not None]
        if misfits:
            hover.append(f"Misfit {number(max(misfits), 2)} at worst")
        cells.append(
            Cell(
                key=unit,
                x_m=xmid_m,
                status=status,
                hover=tuple(hover),
                value=informed_depth_m,
                total=bottom_depth_m,
                modes=(),
            )
        )
    said = [plural(len(cells), "window"), *states.counts()]
    if informed_depths_m:
        said.append(
            f"informed from {number(min(informed_depths_m))} to {number(max(informed_depths_m))} "
            "m deep"
        )
    return Overview(
        summary=" · ".join(said),
        legend=states.legend(),
        cells=tuple(cells),
        track=Track(
            label="Depth informed, of the depth modeled (m)", short="Depth informed", kind="depth"
        ),
    )


def inversion_settings(prior: AnyPrior, sampling: Sampling) -> tuple[Setting, ...]:
    """What a window's inversion ran with (`prior`, `sampling`), as PAC's inversion page set
    it."""
    free = isinstance(prior, FreeLayers)
    if isinstance(prior, FreeLayers):
        layers = ("chosen by the data", f"{prior.max_layer_count} layers at most")
        shear_velocity_bounds_m_per_s = (
            prior.min_shear_velocity_m_per_s or 0.0,
            prior.max_shear_velocity_m_per_s or 0.0,
        )
        thinnest_m = prior.min_depth_m or 0.0
    else:
        layers = (str(len(prior.layers) - 1), "over a half-space")
        shear_velocity_bounds_m_per_s = (
            min(layer.shear_velocity_bounds_m_per_s[0] for layer in prior.layers),
            max(layer.shear_velocity_bounds_m_per_s[1] for layer in prior.layers),
        )
        thinnest_m = min(layer.thickness_bounds_m[0] for layer in prior.layers[:-1])
    return (
        Setting(
            key="layers",
            label="Layers",
            value=layers[0],
            details=(layers[1],),
            why="",
            origin="you",
        ),
        Setting(
            key="vs",
            label="Vs bounds",
            value=span(*shear_velocity_bounds_m_per_s, "m/s", 4),
            why="",
            origin="you",
        ),
        Setting(
            key="thickness",
            label="Shallowest interface" if free else "Thinnest layer",
            value=f"{number(thinnest_m)} m",
            why="",
            origin="you",
        ),
        Setting(
            key="depth",
            label="Deepest interface",
            value=f"{number(model_depth(prior))} m at most",
            why="",
            origin="you",
        ),
        Setting(
            key="drop",
            label="Vs drop",
            value=f"{number(100 * prior.max_shear_velocity_drop_fraction)} % at most",
            details=("from a layer to the next",),
            why="",
            origin="you",
        ),
        Setting(
            key="ratio",
            label="Vp/Vs",
            value=number(prior.compressional_to_shear_ratio),
            details=("in every layer",),
            why="",
            origin="you",
        ),
        Setting(
            key="effort",
            label="Sampling",
            value=f"{grouped(sampling.iteration_count)} iterations",
            details=(
                f"{grouped(sampling.burn_in_count)} burn-in",
                plural(sampling.chain_count, "chain"),
            ),
            why="",
            origin="you",
        ),
    )


def inversion_card(folder: str, xmid_m: float, model: ModelName = DEFAULT_MODEL) -> InversionCard:
    run_folder = folder_path(folder)
    unit = f"xmid_{xmid_m:.2f}"
    window = run_folder / unit
    if not window.is_dir():
        raise ValueError(f"No window for folder={folder}, xmid={xmid_m}")
    result = window_result(window)
    title = f"xmid {number(xmid_m, 4)} m"
    if result is None:
        return _not_inverted(unit, title)
    report = window_report(window)
    prior, sampling = result.prior, result.sampling
    # What its files hold, shown; what only its report holds, none without it.
    measures = report.inversion if report is not None else None
    metrics = report.measures if report is not None else ()
    said: list[Sentence] = []
    if report is not None:
        said += _depth_sentences(report)
        said += _fit_sentences(report, model)
        said.append(_convergence_sentence(report))
    if fixed := _fixed(prior):
        said.append(Sentence(mark="info", text=f"Fixed, not sampled: {fixed}."))
    said += warnings(metrics)
    return InversionCard(
        key=unit,
        settings=inversion_settings(prior, sampling),
        status=measured_status(metrics) if report is not None else "none",
        # The layers given: their count; chosen by the data, the ensemble has none of its own.
        title=f"{title} · {_layers(len(prior.layers))}"
        if isinstance(prior, FixedLayers)
        else title,
        sentences=tuple(said),
        measures=metrics,
        no_report=report is None,
        inverted=True,
        prior=prior,
        sampling=sampling,
        acceptance_fractions=measures.acceptance_fractions if measures is not None else (),
        move_acceptance_fractions=dict(result.move_acceptance_fractions),
        move_step_fractions=_step_fractions(measures.step_sizes)
        if measures is not None and isinstance(prior, FreeLayers)
        else {},
        exchange_fraction=result.exchange_fraction,
        chain_sample_count=measures.chain_sample_count if measures is not None else 0,
        convergence=_rows(prior, measures) if measures is not None else (),
        fits=measures.fits if measures is not None else (),
        bound_fractions=measures.bound_fractions if measures is not None else (),
        profile=_profile(result, model, measures),
        curve=_curve(window, result, model),
        figures=tuple(name for name, file in FIGURES.items() if (window / file).exists()),
    )


def inversion_chains(folder: str, xmid_m: float) -> Chains:
    """The window's chains as sigpipe saved them with its inversion (load_chains): each series'
    trace and marginal per chain."""
    window = folder_path(folder) / f"xmid_{xmid_m:.2f}"
    if not is_inverted(window):
        raise ValueError(f"No inversion for folder={folder}, xmid={xmid_m}")
    chains = load_chains(window)
    if chains is None:
        raise NeedsMeasuring
    return chains


def figure_path(folder: str, xmid_m: float, name: FigureName) -> Path:
    path = folder_path(folder) / f"xmid_{xmid_m:.2f}" / FIGURES[name]
    if not path.exists():
        raise ValueError(f"No {name} figure for folder={folder}, xmid={xmid_m}")
    return path


def _not_inverted(unit: str, title: str) -> InversionCard:
    """The card of a window without an inversion."""
    return InversionCard(
        key=unit,
        status="none",
        title=title,
        sentences=(Sentence(mark="info", text="Not inverted."),),
        inverted=False,
        prior=None,
        sampling=None,
        acceptance_fractions=(),
        chain_sample_count=0,
        convergence=(),
        fits=(),
        bound_fractions=(),
        profile=None,
        curve=None,
        figures=(),
    )


def _depth_sentences(report: ModelReport) -> list[Sentence]:
    """How much of the model the data inform: down to where the kept models' relative
    uncertainty of Vs, U(z) = (P90 - P10) / (2 P50), gets above a limit, but at an interface they
    place at depths a little apart (sigpipe's useful_depth_m), enough or not as the report judged
    it (its depth_informed_m: no limit when the data chose the layers); its definition, on the
    measure's hover."""
    bottom_depth_m = report.inversion.max_depth_m
    informed_depth_m = report.inversion.useful_depth_m
    enough = next(
        (one.passed for one in report.measures if one.name == "depth_informed_m"), report.informed
    )
    if informed_depth_m is None:
        return [
            Sentence(
                mark="pass",
                text=f"The data inform the whole model, down to {number(bottom_depth_m)} m.",
            )
        ]
    if informed_depth_m <= 0:
        return [
            Sentence(
                mark="warn",
                text=f"The data inform none of the {number(bottom_depth_m)} m modeled.",
            )
        ]
    return [
        Sentence(
            mark="pass" if enough else "warn",
            text=f"The data inform it down to {number(informed_depth_m)} m of the "
            f"{number(bottom_depth_m)} m modeled.",
        )
    ]


def fit_sentence(who: str, misfits: Sequence[Measure]) -> Sentence:
    """How `who` fits its curve as its report judged it: its misfits (sigpipe's measures, by
    band of wavelength or one over the whole curve), the worst beyond its limit or, all within,
    the worst, with the limit they were judged at."""
    measured = [(one.value, one) for one in misfits if one.value is not None]
    if not measured:
        return Sentence(mark="warn", text=f"{who} could not be compared with its curve.")
    beyond = [(value, one) for value, one in measured if not one.passed]
    value, worst = max(beyond or measured, key=lambda pair: pair[0])
    allowed = f", {number(worst.threshold)} allowed" if worst.threshold is not None else ""
    if not beyond:
        at = " at worst" if len(measured) > 1 else ""
        return Sentence(mark="pass", text=f"{who} fits its curve: misfit {value:.2f}{at}{allowed}.")
    band = worst.name.removeprefix("misfit_")
    where = f" at the {band} wavelengths" if len(misfits) > 1 else ""
    return Sentence(mark="warn", text=f"{who} misfits its curve: {value:.2f}{where}{allowed}.")


def _fit_sentences(report: ModelReport, model: ModelName) -> list[Sentence]:
    """How `model` fits its curve when measured, else the monitored model, named, as the report
    judged it: the monitored model by band, the layered median over its whole curve; the picked
    points it has no fundamental mode at."""
    fit = next(
        (one for one in report.inversion.fits if one.model == model), report.inversion.fits[0]
    )
    layered = fit.model == "median"
    misfits = [
        one
        for one in report.measures
        if one.name.startswith("misfit_") and (one.name == "misfit_layered") == layered
    ]
    said = [fit_sentence(MODEL_WORDS.get(fit.model, fit.model), misfits)]
    if fit.missing_point_count:
        below = (
            f" below {number(fit.lowest_missing_frequency_hz)} Hz"
            if fit.lowest_missing_frequency_hz is not None
            else ""
        )
        said.append(
            Sentence(
                mark="warn",
                text="The model has no fundamental mode at "
                f"{plural(fit.missing_point_count, 'picked point')}{below}.",
            )
        )
    return said


def _convergence_sentence(report: ModelReport) -> Sentence:
    """Whether the chains agree on Vs at the depths watched, each with enough samples, and hold
    enough independent samples, as the report judged them; their numbers in the measures."""
    watched = len(report.inversion.watched_series)
    at = f" on Vs at the {plural(watched, 'depth')} watched" if watched else ""
    if report.converged:
        return Sentence(mark="pass", text=f"The chains agree{at}.")
    if report.chains_agree:
        return Sentence(
            mark="warn", text=f"The chains agree{at}, but hold few independent samples."
        )
    if any(not one.passed for one in report.measures if one.name == "sample_count_per_chain"):
        return Sentence(
            mark="warn",
            text=f"The chains hold too few samples each to tell whether they agree{at}.",
        )
    return Sentence(mark="warn", text=f"The chains disagree{at}.")


def _fixed(prior: AnyPrior) -> str:
    """The values fixed, not sampled, top down: "layer 1's thickness 3 m, layer 2's Vs 450 m/s"."""
    said: list[str] = []
    if not isinstance(prior, FixedLayers):
        return ""
    for place, layer in enumerate(prior.layers, 1):
        name = "the half-space's" if layer.is_half_space else f"layer {place}'s"
        if layer.fixed_thickness_m is not None:
            said.append(f"{name} thickness {number(layer.fixed_thickness_m)} m")
        if layer.fixed_shear_velocity_m_per_s is not None:
            said.append(f"{name} Vs {number(layer.fixed_shear_velocity_m_per_s)} m/s")
    return ", ".join(said)


def _profile(
    result: InversionResult, model: ModelName, measures: InversionMeasures | None
) -> ShearVelocityProfile:
    """Inversion `result`'s `model` against depth, the kept models' spread about it (sigpipe's
    thinned_profile); its measures' interfaces and the depth informed with them (`measures`, its
    report's: none without it)."""
    prior = result.prior
    thinned = thinned_profile(result.model(model), result.shear_velocity_spread)
    return ShearVelocityProfile(
        **dict(thinned),
        model=model,
        interface_fractions=measures.interface_fractions if measures is not None else (),
        max_depth_m=measures.max_depth_m if measures is not None else prior.bottom_depth_m,
        informed_depth_m=measures.useful_depth_m if measures is not None else None,
        max_half_space_depth_m=model_depth(prior),
    )


def _curve(window: Path, result: InversionResult, model: ModelName) -> FitCurve | None:
    """Window `window`'s picked mode 0 and the curve inversion `result`'s `model` gives back for
    it, with the kept models' spread of its kind (none for an inversion saved without it)."""
    observed = picked_curve(window, 0)
    if observed is None:
        return None
    kind = (observed.wave_type, observed.velocity_type, observed.mode)
    spread = next(
        (
            one
            for one in result.dispersion_spreads
            if (one.wave_type, one.velocity_type, one.mode) == kind
        ),
        None,
    )
    return fit_curve(observed, predicted_curve(result, observed, model), spread)


def fit_curve(
    observed: DispersionCurve,
    predicted: DispersionCurve | None,
    spread: DispersionSpread | None = None,
) -> FitCurve:
    """The picked curve and the one a model gives back, for the fit plot, with the kept models'
    spread around it when saved (where some models have the mode)."""
    velocity_stds_m_per_s = observed.velocity_stds_m_per_s
    spread_frequencies_hz: tuple[float, ...] = ()
    spread_low_velocities_m_per_s: tuple[float, ...] = ()
    spread_high_velocities_m_per_s: tuple[float, ...] = ()
    if spread is not None:
        reached = spread.reached()
        spread_frequencies_hz = _rounded(reached.frequencies_hz)
        spread_low_velocities_m_per_s = _rounded(reached.low_velocities_m_per_s)
        spread_high_velocities_m_per_s = _rounded(reached.high_velocities_m_per_s)
    return FitCurve(
        wave_type=observed.wave_type,
        velocity_type=observed.velocity_type,
        mode=observed.mode,
        observed_frequencies_hz=_rounded(observed.frequencies_hz),
        observed_velocities_m_per_s=_rounded(observed.velocities_m_per_s),
        observed_velocity_stds_m_per_s=(
            _rounded(velocity_stds_m_per_s) if velocity_stds_m_per_s is not None else ()
        ),
        predicted_frequencies_hz=(
            _rounded(predicted.frequencies_hz) if predicted is not None else ()
        ),
        predicted_velocities_m_per_s=(
            _rounded(predicted.velocities_m_per_s) if predicted is not None else ()
        ),
        spread_frequencies_hz=spread_frequencies_hz,
        spread_low_velocities_m_per_s=spread_low_velocities_m_per_s,
        spread_high_velocities_m_per_s=spread_high_velocities_m_per_s,
    )


def _rounded(values: Iterable[float]) -> tuple[float, ...]:
    return tuple(round(float(value), 3) for value in values)


def _layers(layer_count: int) -> str:
    """A model's layers in words: "3 layers over a half-space", "a half-space alone"."""
    if layer_count <= 1:
        return "a half-space alone"
    return f"{plural(layer_count - 1, 'layer')} over a half-space"


def _step_fractions(steps: dict[str, float]) -> dict[str, float]:
    """Steps in the logarithm of the values moved, as fractions of the values."""
    return {move: round(step, 4) for move, step in steps.items()}


def _step(name: str, prior: AnyPrior, steps: dict[str, float]) -> tuple[float | None, bool]:
    """A series' step as the sampler ran it, and whether it is relative: when the data chose the
    layers, Vs at a depth moves by the Vs move's step, the noise factor by its own, both as
    fractions of the value."""
    if not isinstance(prior, FreeLayers):
        return steps.get(name), False
    move = "vs" if name.startswith("vs@") else name if name == "noise" else None
    step = steps.get(move) if move is not None else None
    return (round(step, 4), True) if step is not None else (None, False)


def _rows(prior: AnyPrior, measures: InversionMeasures) -> tuple[Convergence, ...]:
    """Each series' prior, posterior and sampling, as its report measured them: Vs at the
    depths watched, then the layers' own values when given (Vs first, top down; a value fixed, as
    it was), the number of layers, the noise factor."""
    priors = series_priors(prior, measures.rhats)
    fixed = prior.fixed_values()
    rows: list[Convergence] = []
    for name in sorted(set(measures.rhats) | set(fixed), key=series_order):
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
                    step_relative=False,
                    fixed=fixed[name],
                )
            )
            continue
        step, step_relative = _step(name, prior, measures.step_sizes)
        low, median, high = measures.percentiles.get(name, (None, None, None))
        rows.append(
            Convergence(
                parameter=name,
                prior=priors.get(name),
                median=median,
                low=low,
                high=high,
                rhat=measures.rhats.get(name),
                ess=measures.effective_sample_sizes.get(name),
                autocorrelation=measures.autocorrelations.get(name),
                step=step,
                step_relative=step_relative,
            )
        )
    return tuple(rows)
