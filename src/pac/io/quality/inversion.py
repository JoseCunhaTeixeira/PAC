"""The quality of a run's seismic inversions: what sigpipe measures of each window's posterior
(sigpipe.algorithms.measures.model: fits by band, R-hat, effective samples, autocorrelation,
acceptance, piling at the prior's bounds, the depth the data inform) against their limits, the
model itself and the curve it gives back, the chains, and the prior and sampling it was inverted with,
with why the assistant chose them (its record, assistant.json). Shown along the line at each window's middle: the inversion strip of Visualization, and the
selected window's card. A window's inversion is read from its result (sigpipe's InversionResult),
its measures from the report sigpipe saves beside it (its ModelReport), its chains from those
sigpipe saves with it (load_chains)."""

import logging
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from paco.assistant.finishing import standing_models
from paco.assistant.record import AssistantRun, Choice, WindowCheck, read_assistant_record
from pydantic import ValidationError
from sigpipe.algorithms.grounds.sections.velocity import DEFAULT_MODEL
from sigpipe.algorithms.inversion.dispersion.seismic.chains import series_order, series_priors
from sigpipe.algorithms.inversion.dispersion.seismic.posterior import predicted_curve
from sigpipe.algorithms.measures.model import informed_depth_or_bottom, model_depth
from sigpipe.applications.line.folder import xmid_of
from sigpipe.applications.line.inversion import (
    CHAINS_FIGURE,
    IMAGE_FIGURE,
    MARGINALS_FIGURE,
    RESULT_FILE,
    WINDOW_FIGURE,
    is_inverted,
    load_chains,
    load_result,
    load_section_left_out,
)
from sigpipe.objects.dispersion.dispersion import DispersionCurve
from sigpipe.objects.inversion.chains import DEPTH_SERIES_PREFIX, NOISE_FACTOR, Chains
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
    InversionMeasures,
    Measure,
    ModelReport,
    report_path,
    reported,
)

from pac.bookkeeping.history import read_changes
from pac.io.paths import FileUnreadable, run_path, window_path
from pac.io.quality.files import NeedsMeasuring, run_windows
from pac.io.quality.settings import chosen, reasons
from pac.io.quality.view import (
    NO_REPORT,
    States,
    checked,
    checked_by_paco,
    grouped,
    measured_status,
    number,
    plural,
    span,
    state_lines,
    warnings,
    xmid_text,
)
from pac.models.visualization import (
    Badge,
    Cell,
    Convergence,
    FigureName,
    FitCurve,
    InversionCard,
    Overview,
    Sentence,
    Setting,
    ShearVelocityProfile,
    Track,
)
from pac.views import thinned_profile

logger = logging.getLogger(__name__)

# What a refused model's badge adds where it is left out of the line's Vs section (Task 11's).
OUT_OF_SECTION = "Left out of the line's section."

# A model's name in a sentence.
MODEL_WORDS: dict[str, str] = {
    "ensemble": "The median of the ensemble",
    "median": "The layered median",
    "smooth_median": "The smooth median",
    "best": "The layered best model",
    "smooth_best": "The smooth best model",
}
FIGURES: dict[FigureName, str] = {
    "marginals": MARGINALS_FIGURE,
    "density_curves": WINDOW_FIGURE,
    "dispersion_image": IMAGE_FIGURE,
    "chains": CHAINS_FIGURE,
}
# What each setting of the card says, as the chat's settings and the assistant's choices name it:
# the free layering's fields, the sampling's (any of them).
GIVEN_FIELDS: dict[str, tuple[str, ...]] = {
    "layers": ("prior.max_layer_count",),
    "vs": ("prior.min_shear_velocity_m_per_s", "prior.max_shear_velocity_m_per_s"),
    "thickness": ("prior.min_depth_m",),
    "depth": ("prior.max_depth_m",),
    "drop": ("prior.max_shear_velocity_drop_fraction",),
    "ratio": ("prior.compressional_to_shear_ratio",),
    "effort": ("sampling",),
}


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
    run_folder = run_path(folder)
    record = read_assistant_record(run_folder)
    standing = standing_models(run_folder, record) if checked_by_paco(record) else None
    left_out = load_section_left_out(run_folder)
    cells: list[Cell] = []
    informed_depths_m: list[float] = []
    states = States(none="not inverted")
    for unit in run_windows(folder):
        xmid_m = xmid_of(unit)
        inverted = is_inverted(run_folder / unit)
        report = window_report(run_folder / unit) if inverted else None
        if report is None:
            error = None if inverted else _failure(record, unit)
            if error is not None:
                status = states.add("failed")
                said = state_lines(status, why=error)
            elif not inverted:
                status = states.add("none")
                said = ["Not inverted"]
            else:
                status = states.add_no_report()
                said = [NO_REPORT.capitalize()]
            cells.append(
                Cell(
                    key=unit,
                    x_m=xmid_m,
                    status=status,
                    hover=(xmid_text(xmid_m), *said),
                    modes=(),
                )
            )
            continue
        measures, metrics = report.inversion, report.measures
        badge = _model_badge(unit, metrics, standing, left_out)
        status = states.add(badge.status)
        bottom_depth_m = measures.max_depth_m
        informed_depth_m = informed_depth_or_bottom(measures)
        hover = [xmid_text(xmid_m), *state_lines(status, metrics, badge.why)]
        layers = _layers(len(measures.layered_shear_velocities_m_per_s))
        hover.append(f"{layers[:1].upper()}{layers[1:]}, modeled to {number(bottom_depth_m)} m")
        informed_depths_m.append(informed_depth_m)
        hover.append(
            f"Informed to {number(informed_depth_m)} m"
            + (", the whole model" if measures.informed_depth_m is None else "")
        )
        normalized_rms_by_band = [
            band.normalized_rms
            for band in measures.fits[0].bands
            if band.normalized_rms is not None
        ]
        if normalized_rms_by_band:
            hover.append(f"Misfit {number(max(normalized_rms_by_band), 2)} at worst")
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
        said.append(f"informed to {span(min(informed_depths_m), max(informed_depths_m), 'm')}")
    return Overview(
        summary=" · ".join(said),
        legend=states.legend(),
        cells=tuple(cells),
        track=Track(
            label="Depth informed, of the depth modeled (m)", short="Depth informed", kind="depth"
        ),
    )


def inversion_settings(
    prior: AnyPrior, sampling: Sampling, choices: Sequence[Choice]
) -> tuple[Setting, ...]:
    """What a window's inversion ran with (`prior`, `sampling`), each setting with why the
    assistant chose it where it did (`choices`, its record's for the window: GIVEN_FIELDS)."""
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
    settings = (
        Setting(
            key="layers",
            label="Layers",
            value=layers[0],
            details=(layers[1],),
        ),
        Setting(
            key="vs",
            label="Vs bounds",
            value=span(*shear_velocity_bounds_m_per_s, "m/s", 4),
        ),
        Setting(
            key="thickness",
            label="Shallowest interface" if free else "Thinnest layer",
            value=f"{number(thinnest_m)} m",
        ),
        Setting(
            key="depth",
            label="Deepest interface",
            value=f"{number(model_depth(prior))} m at most",
        ),
        Setting(
            key="drop",
            label="Vs drop",
            value=f"{number(100 * prior.max_shear_velocity_drop_fraction)} % at most",
            details=("from a layer to the next",),
        ),
        Setting(
            key="ratio",
            label="Vp/Vs",
            value=number(prior.compressional_to_shear_ratio),
            details=("in every layer",),
        ),
        Setting(
            key="effort",
            label="Sampling",
            value=f"{grouped(sampling.iteration_count)} iterations",
            details=(
                f"{grouped(sampling.discarded_count)} burn-in",
                plural(sampling.chain_count, "chain"),
            ),
        ),
    )
    return tuple(
        one.replace(why=reasons(chosen(choices, GIVEN_FIELDS[one.key]))) for one in settings
    )


def _assistant_choices(window: Path, record: AssistantRun | None) -> tuple[Choice, ...]:
    """The assistant's choices for window `window`'s inversion, as its run's `record` says them;
    none where PAC's page inverted it again (its history holds the inversion), or where the
    assistant did not invert it."""
    if any(change.stage == "inversion" for change in read_changes(window)):
        return ()
    return () if record is None else record.windows.get(window.name, ())


def _model_badge(
    unit: str,
    measures: Iterable[Measure],
    standing: Mapping[str, WindowCheck] | None,
    left_out: frozenset[str],
) -> Badge:
    """Window `unit`'s model as its badge says it: by its `measures`, as PACo's check of it
    stands (standing_models'), refused, said out of the line's section where it is (`left_out`: the
    section's, load_section_left_out); the user's since PACo saved it, said so."""
    badge = checked(measured_status(measures), standing.get(unit) if standing is not None else None)
    if badge.status == "refused" and unit in left_out:
        return badge.replace(why=f"{badge.why} {OUT_OF_SECTION}".strip())
    return badge


def _failure(record: AssistantRun | None, unit: str) -> str | None:
    """Why PACo's inversion of window `unit` failed, as its `record` says it; None where it did
    not fail."""
    errors = [one.error for one in record.failures if one.where == unit] if record else []
    return f"Failed to invert: {errors[-1]}" if errors else None


def inversion_card(folder: str, xmid_m: float, model: ModelName = DEFAULT_MODEL) -> InversionCard:
    window = window_path(folder, xmid_m)
    unit = window.name
    result = window_result(window)
    title = xmid_text(xmid_m)
    record = read_assistant_record(window.parent)
    if result is None:
        return _not_inverted(unit, title, _failure(record, unit))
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
    badge = (
        _model_badge(
            unit,
            metrics,
            standing_models(window.parent, record, (unit,)) if checked_by_paco(record) else None,
            load_section_left_out(window.parent),
        )
        if report is not None
        else Badge(status="none")
    )
    return InversionCard(
        key=unit,
        settings=inversion_settings(prior, sampling, _assistant_choices(window, record)),
        status=badge.status,
        why=badge.why,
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
        move_step_fractions=_step_fractions(result.step_sizes)
        if isinstance(prior, FreeLayers)
        else {},
        exchange_fraction=result.exchange_fraction,
        chain_sample_count=measures.chain_sample_count if measures is not None else 0,
        convergence=_rows(prior, measures, result.step_sizes) if measures is not None else (),
        fits=measures.fits if measures is not None else (),
        bound_fractions=measures.bound_fractions if measures is not None else (),
        profile=_profile(result, model, measures),
        curves=_curves(result, model),
        figures={name: file for name, file in FIGURES.items() if (window / file).exists()},
    )


def inversion_chains(folder: str, xmid_m: float) -> Chains:
    """The window's chains as sigpipe saved them with its inversion (load_chains): each series'
    trace and marginal per chain."""
    window = window_path(folder, xmid_m)
    if not is_inverted(window):
        raise ValueError(f"Run {folder} has no inversion for xmid {xmid_m} m.")
    chains = load_chains(window)
    if chains is None:
        raise NeedsMeasuring
    return chains


def _not_inverted(unit: str, title: str, error: str | None) -> InversionCard:
    """The card of a window without an inversion: failed where PACo's did (`error`)."""
    return InversionCard(
        key=unit,
        status="none" if error is None else "failed",
        why=error or "",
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
        curves=(),
        figures={},
    )


def _depth_sentences(report: ModelReport) -> list[Sentence]:
    """How much of the model the data inform: down to where the kept models' relative
    uncertainty of Vs, U(z) = (P90 - P10) / (2 P50), gets above a limit, but at an interface they
    place at depths a little apart (sigpipe's informed_depth_m), enough or not as the report judged
    it (its measure of that name: no limit when the data chose the layers); its definition, on the
    measure's hover."""
    bottom_depth_m = report.inversion.max_depth_m
    informed_depth_m = report.inversion.informed_depth_m
    enough = next(
        (one.passed for one in report.measures if one.name == "informed_depth_m"), report.informed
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
            text=f"The data inform the model down to {number(informed_depth_m)} m of the "
            f"{number(bottom_depth_m)} m modeled.",
        )
    ]


def fit_sentence(who: str, fits: Sequence[Measure]) -> Sentence:
    """How `who` fits its curve as its report judged it: its normalized RMS (sigpipe's measures,
    by band of wavelength or one over the whole curve), the worst beyond its limit or, all
    within, the worst, with the limit they were judged at."""
    measured = [(one.value, one) for one in fits if one.value is not None]
    if not measured:
        return Sentence(mark="warn", text=f"{who} could not be compared with its curve.")
    beyond = [(value, one) for value, one in measured if not one.passed]
    value, worst = max(beyond or measured, key=lambda pair: pair[0])
    allowed = f", {number(worst.threshold)} allowed" if worst.threshold is not None else ""
    if not beyond:
        at = " at worst" if len(measured) > 1 else ""
        return Sentence(mark="pass", text=f"{who} fits its curve: misfit {value:.2f}{at}{allowed}.")
    band = worst.name.removeprefix("normalized_rms_")
    where = f" at the {band} wavelengths" if len(fits) > 1 else ""
    return Sentence(
        mark="warn", text=f"{who} does not fit its curve: misfit {value:.2f}{where}{allowed}."
    )


def _fit_sentences(report: ModelReport, model: ModelName) -> list[Sentence]:
    """How `model` fits its curve when measured, else the monitored model, named, as the report
    judged it: the monitored model by band, the layered median over its whole curve; the picked
    points it has no fundamental mode at."""
    fit = next(
        (one for one in report.inversion.fits if one.model == model), report.inversion.fits[0]
    )
    layered = fit.model == "median"
    fits = [
        one
        for one in report.measures
        if one.name.startswith("normalized_rms_")
        and (one.name == "normalized_rms_layered") == layered
    ]
    said = [fit_sentence(MODEL_WORDS.get(fit.model, fit.model), fits)]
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
            text=f"Each chain holds too few samples to tell whether the chains agree{at}.",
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
    thinned = thinned_profile(result.models[model], result.shear_velocity_spread)
    return ShearVelocityProfile(
        **dict(thinned),
        model=model,
        interface_fractions=measures.interface_fractions if measures is not None else None,
        max_depth_m=measures.max_depth_m if measures is not None else prior.bottom_depth_m,
        informed_depth_m=measures.informed_depth_m if measures is not None else None,
        max_half_space_depth_m=model_depth(prior),
    )


def _curves(result: InversionResult, model: ModelName) -> tuple[FitCurve, ...]:
    """Each curve inversion `result` inverted, in their order, with the curve its `model` gives
    back for it and the kept models' spread of its kind (none for an inversion saved without
    them): what the inversion fit, as its saved figure draws it."""
    spreads = {
        (one.wave_type, one.velocity_type, one.mode): one for one in result.dispersion_spreads
    }
    return tuple(
        fit_curve(
            observed,
            predicted_curve(result, observed, model),
            spreads.get((observed.wave_type, observed.velocity_type, observed.mode)),
        )
        for observed in result.observed_curves
    )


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
    move = (
        "shear_velocity"
        if name.startswith(DEPTH_SERIES_PREFIX)
        else "noise_factor"
        if name == NOISE_FACTOR
        else None
    )
    step = steps.get(move) if move is not None else None
    return (round(step, 4), True) if step is not None else (None, False)


def _rows(
    prior: AnyPrior, measures: InversionMeasures, step_sizes: dict[str, float]
) -> tuple[Convergence, ...]:
    """Each series' prior, posterior and sampling (`step_sizes`: the result's), as its report
    measured them: Vs at the depths watched, then the layers' own values when given (Vs first, top
    down; a value fixed, as it was), the number of layers, the noise factor."""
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
        step, step_relative = _step(name, prior, step_sizes)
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
