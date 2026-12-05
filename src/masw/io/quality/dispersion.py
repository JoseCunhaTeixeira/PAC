"""The quality of a run's dispersion images and picks: sigpipe's measures of each window's image
(sigpipe.algorithms.quality.image: the coherent band, peaks on the grid's edges, competing
ridges) and of its picked M0 (sigpipe.algorithms.quality.curve), against their limits, what each
picked curve's file gives (its points, band, wavelengths and uncertainties), and who picked each:
automatically, or a person by hand in PAC. Shown along the line at each window's middle: the
dispersion strip of Visualization, and the selected window's card."""

import logging
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
from pydantic import BaseModel, ConfigDict

from masw.io.paths import workspace
from masw.io.pick_origin import PICKED, agent_picks, mode_origin, pick_origin
from masw.io.quality.files import folder_path, fundamental, read_manifest, wavelengths
from masw.io.quality.records import (
    MEASURES_FILE,
    RecordGather,
    SavedSpectra,
    SignalMeasures,
    before_muting,
    gather_of,
    image_band,
    saved_measures,
    saved_spectra,
    single_precision,
)
from masw.io.quality.view import (
    WORDS,
    Card,
    Cell,
    Mark,
    Overview,
    Part,
    PartLegend,
    PartState,
    Sentence,
    States,
    Status,
    Track,
    informed,
    measured_status,
    number,
    plural,
    span,
    warnings,
    worst,
)
from sigpipe.algorithms.picking.dispersion.curve import (
    longest_reached_wavelength,
    min_resolvable_wavelength,
)
from sigpipe.algorithms.quality.curve import CurveLimits, measure_curve, pick_of
from sigpipe.algorithms.quality.image import ImageLimits, coherent_columns, measure_image
from sigpipe.algorithms.quality.measures import (
    Measure,
    SignalLimits,
    SignalReport,
    measure_signal,
    selection_measures,
)
from sigpipe.algorithms.selection.scores import SelectionScores
from sigpipe.base.dispersion_curve import DispersionCurve
from sigpipe.base.dispersion_image import DispersionImage
from sigpipe.base.profile import Profile
from sigpipe.base.stream import Stream
from sigpipe.base.window import MASWWindow, nearest_offset
from sigpipe.dataio.dispersion.picks import load_curves
from sigpipe.dataio.profile import ProfileError, load_profile
from sigpipe.dataio.run import RunManifest, load_image, window_folders, xmid_of
from sigpipe.dataio.run.finding import IMAGE_FILE
from sigpipe.dataio.run.history import read_changes
from sigpipe.dataio.run.origin import Origin
from sigpipe.dataio.run.reports import load_report
from sigpipe.dataio.selection_plotting import load_selection
from sigpipe.dataio.stream.loading import load_stream
from sigpipe.transformers.composites import PREPROCESSED, window_correlations

logger = logging.getLogger(__name__)

# The stacked correlations a passive or passive-active window's image is made of (the pipelines'
# saved stream).
WINDOW_STREAM = "Stream_0000.hdf5"
# A mode's label the images leave open: the next best labelling of the line costs less than this
# more (about one point's disagreement with a neighbour).
OPEN_MARGIN = 1.0


class CurveStats(BaseModel):
    """What a picked curve's file gives."""

    model_config = ConfigDict(frozen=True)

    label: str
    n_points: int
    band_hz: tuple[float, float]
    wavelength_m: tuple[float, float]
    uncertainty: float | None  # median over the velocity; None: no uncertainty saved


class DispersionCard(Card):
    """A window's card: its image's coherent band, its picks and who made them."""

    picked_by: Origin | None  # None: nothing picked
    curves: tuple[CurveStats, ...]
    band_hz: tuple[float, float] | None  # the image's coherent band
    # Where the curve's measures count its points apart: under, the aliasing zone; over, beyond
    # the window's reach.
    wavelength_limits_m: tuple[float | None, float | None]


def dispersion_overview(folder: str) -> Overview:
    """Each window at its middle: its image and its M0 apart, each by its measures against their
    limits (an M0 picked by hand, as it is), and the longest wavelength it picked."""
    run_folder = folder_path(folder)
    manifest = read_manifest(run_folder)
    cells: list[Cell] = []
    # Each part's states, and each window's, window by window.
    images = States(none="not made")
    curves = States(none="not picked")
    windows = States(none="not picked")
    pickers: Counter[Origin] = Counter()
    agent = agent_picks(run_folder)
    for unit in window_folders(run_folder):
        window = run_folder / unit
        curve = fundamental(window)
        saved = load_curves(window)
        found = saved.dispersion_curves if saved is not None else ()
        modes = tuple(
            one.mode.label
            for one in sorted(found, key=lambda one: (one.mode.number, one.mode.label))
        )
        picked_by = pick_origin(window, [one.mode for one in found], agent)
        if picked_by is not None:
            pickers[picked_by] += 1
        stats = curve_stats(curve) if curve is not None else None
        image_measures = _image_measures(run_folder, manifest, window)
        curve_measures = _saved_curve_measures(window, curve) if picked_by != "hand" else ()
        image, picks = _states(curve, picked_by, curve_measures, image_measures)
        images.add(image)
        curves.add(picks)
        status = windows.add(_status(image, picks))
        # Its image and its curve apart, as its cell's parts, then its curve's figures.
        hover = [f"xmid {number(xmid_of(unit), 4)} m"]
        hover += _part_lines("Image", image, image_measures or ())
        hover += _part_lines("Curve", picks, curve_measures)
        if stats is not None:
            hover.append(f"{stats.label}: {_points(stats)}")
            hover.append(f"λmax / 2 = {number(stats.wavelength_m[1] / 2)} m")
        if len(modes) > 1:
            hover.append(f"Also picked: {', '.join(modes[1:])}")
        cells.append(
            Cell(
                key=unit,
                x=xmid_of(unit),
                status=status,
                hover=tuple(hover),
                value=stats.wavelength_m[1] if stats is not None else None,
                parts=(image, picks),
                modes=modes,
            )
        )
    said = [
        plural(len(cells), "window"),
        *(f"{count} picked {PICKED[origin]}" for origin, count in pickers.items()),
        *windows.counts(),
    ]
    legends = (("Image", images), ("Curve", curves))
    return Overview(
        summary=" · ".join(said),
        legend={},
        cells=tuple(cells),
        parts=tuple(PartLegend(title=title, legend=states.legend()) for title, states in legends),
        track=Track(label="Longest wavelength picked (m)", short="λmax", kind="value"),
    )


def _part_lines(part: str, state: PartState, measures: Iterable[Measure] = ()) -> list[str]:
    """One of a window's parts on its cell's hover, as its legend says it: its state; its
    measures' warnings, a line of their own."""
    if state == "none":
        return [f"{part}: {'not picked' if part == 'Curve' else 'not made'}"]
    lines = [f"{part}: {WORDS[state]}"]
    if found := informed(measures):
        lines.append(f"Warning: {', '.join(found)}")
    return lines


def _states(
    curve: DispersionCurve | None,
    picked_by: Origin | None,
    curve_measures: tuple[Measure, ...],
    image_measures: tuple[Measure, ...] | None,
) -> tuple[PartState, PartState]:
    """A window's image and curve apart, each by its measures against their limits: its image
    none when not made; its curve by hand, or none (not picked)."""
    image: PartState = "none" if image_measures is None else measured_status(image_measures)
    if curve is None:
        return image, "none"
    if picked_by == "hand":
        return image, "hand"
    return image, measured_status(curve_measures)


def _status(image: PartState, curve: PartState) -> Status:
    """A window as one state: a curve by hand, as it is, its image's state kept; without a
    curve, none; else the worse of its image and its curve."""
    if curve == "hand":
        return "pass" if image in ("none", "hand") else cast(Status, image)
    if curve == "none":
        return "none"
    return worst(cast(Status, image), cast(Status, curve))


def _saved_curve_measures(window: Path, curve: DispersionCurve | None) -> tuple[Measure, ...]:
    """The measures of a window's saved curve, on its image; none without the image."""
    if curve is None or not (window / IMAGE_FILE).exists():
        return ()
    return curve_metrics(load_image(window), curve, CurveLimits(), _nearest(window))


def _nearest(window: Path) -> float | None:
    """The distance from the window's nearest shot to its receivers (sigpipe's nearest_offset);
    none on a passive line, whose records hold no shot (their source at the origin only by
    default)."""
    path = window / "window.json"
    manifest = read_manifest(window.parent)
    if not path.exists() or (manifest is not None and manifest.profile.kind == "passive"):
        return None
    return nearest_offset(MASWWindow.model_validate_json(path.read_text(encoding="utf-8")))


def _image_measures(
    run_folder: Path,
    manifest: RunManifest | None,
    window: Path,
    image: DispersionImage | None = None,
) -> tuple[Measure, ...] | None:
    """The measures of a window's image: a passive or passive-active window's stacked
    correlations and fk selection too; None without its image."""
    if image is None and not (window / IMAGE_FILE).exists():
        return None
    image = image if image is not None else load_image(window)
    return (
        image_metrics(image, ImageLimits(), records_band(run_folder, manifest, window))
        + _correlation_metrics(window)
        + _selection_metrics(load_selection(window), SignalLimits())
    )


def dispersion_card(folder: str, xmid: float) -> DispersionCard:
    run_folder = folder_path(folder)
    unit = f"xmid_{xmid:.2f}"
    window = run_folder / unit
    if not window.is_dir():
        raise ValueError(f"No window for folder={folder}, xmid={xmid}")
    manifest = read_manifest(run_folder)
    image = load_image(window) if (window / IMAGE_FILE).exists() else None
    saved = load_curves(window)
    curves = saved.dispersion_curves if saved is not None else ()
    m0 = fundamental(window)
    agent = agent_picks(run_folder)
    picked_by = pick_origin(window, [one.mode for one in curves], agent)
    lambda_min = min_resolvable_wavelength(image.acquisition) if image is not None else None
    lambda_max = longest_reached_wavelength(image.acquisition) if image is not None else None
    image_measures = (
        _image_measures(run_folder, manifest, window, image) if image is not None else None
    )
    band = coherent_band(image, ImageLimits())[0] if image is not None else None
    curve_measures = (
        curve_metrics(image, m0, CurveLimits(), _nearest(window))
        if m0 is not None and image is not None
        else ()
    )
    said: list[Sentence] = []
    if image is None:
        said.append(Sentence(mark="fail", text="No dispersion image."))
    elif band is None:
        said.append(Sentence(mark="warn", text="No coherent band in its dispersion image."))
    else:
        # Its measures (the share of its columns coherent) in its table.
        said.append(
            Sentence(
                mark="info",
                text=f"Its dispersion image is coherent from {number(band[0])} to "
                f"{number(band[1])} Hz.",
            )
        )
    stats = [curve_stats(curve) for curve in curves]
    origins: dict[str, Origin] = {
        curve.mode.label: mode_origin(window, curve.mode, agent) for curve in curves
    }
    said += _picks(stats, picked_by, curve_measures, lambda_min, origins)
    said += _labels(
        _latest_labels(window, [label for label, by in origins.items() if by == "auto"])
    )
    said += warnings(image_measures or ())
    if picked_by != "hand":
        said += warnings(curve_measures)
    # Its image and its curve apart, as its cell's parts.
    image_state, curve_state = _states(m0, picked_by, curve_measures, image_measures)
    return DispersionCard(
        key=unit,
        status=_status(image_state, curve_state),
        title=f"xmid {number(xmid, 4)} m",
        sentences=tuple(said),
        measures=(*(image_measures or ()), *curve_measures),
        parts=(Part(label="image", state=image_state), Part(label="curve", state=curve_state)),
        picked_by=picked_by,
        curves=tuple(stats),
        band_hz=band,
        wavelength_limits_m=(lambda_min, lambda_max),
    )


def _points(stats: CurveStats) -> str:
    """A curve's points and band: "53 points, 6-41.5 Hz"."""
    return f"{plural(stats.n_points, 'point')}, {span(*stats.band_hz, 'Hz')}"


def _picks(
    stats: Sequence[CurveStats],
    picked_by: Origin | None,
    measures: tuple[Measure, ...],
    lambda_min: float | None,
    origins: Mapping[str, Origin],
) -> list[Sentence]:
    """What was picked and how (`picked_by`: the first curve's; each higher mode's, `origins`, by
    its label), the wavelengths it spans, where they may alias."""
    if not stats:
        return [Sentence(mark="info", text="Not picked.")]
    first, *others = stats
    # The pick's state as its sentence's mark: beyond its limits, a warning.
    marks: dict[Status, Mark] = {"pass": "pass", "note": "warn"}
    mark = "info" if picked_by == "hand" else marks.get(measured_status(measures), "info")
    shortest, longest = first.wavelength_m
    said = [
        Sentence(
            mark=mark,
            text=f"{first.label} picked {PICKED[picked_by or 'hand']}: {_points(first)}.",
        ),
        Sentence(
            mark="info",
            text=f"Its wavelengths from {number(shortest)} to {number(longest)} m: λmax / 2 = "
            f"{number(longest / 2)} m.",
        ),
    ]
    if lambda_min is not None:
        said.append(
            Sentence(
                mark="info",
                text=f"Under {number(lambda_min)} m, wavelengths may alias at this receiver "
                "spacing.",
            )
        )
    grouped: dict[str, list[CurveStats]] = {}
    for one in others:
        how = "by hand" if origins.get(one.label) == "hand" else "with the line's labels"
        grouped.setdefault(how, []).append(one)
    for how, modes in grouped.items():
        said.append(
            Sentence(
                mark="info",
                text=f"Also picked {how}: "
                + ", ".join(f"{one.label} ({_points(one)})" for one in modes)
                + ".",
            )
        )
    return said


def _latest_labels(window: Path, automatic: Sequence[str]) -> dict[str, Mapping[str, Any]]:
    """What the window's latest labelling of the line's modes (PAC's Auto-pick) said of each of
    its `automatic` curves' modes, by label: its band, its margin."""
    found = [
        (change.at, cast(dict[str, Mapping[str, Any]], modes))
        for change in (read_changes(window) if window.is_dir() else ())
        if change.stage == "picking"
        and change.how == "auto"
        and isinstance(labels := change.inputs.get("labels"), dict)
        and isinstance(modes := cast(dict[str, Any], labels).get("modes"), dict)
    ]
    latest = max(found, key=lambda one: one[0])[1] if found else {}
    return {label: latest[label] for label in automatic if label in latest}


def _labels(labels: Mapping[str, Mapping[str, Any]]) -> list[Sentence]:
    """The line's labels of the window's automatic curves: each mode's band and margin (how much
    worse the next best labelling is), a label the images leave open said apart."""
    if not labels:
        return []
    parts: list[str] = []
    open_: list[str] = []
    for label, said in labels.items():
        band = span(float(said.get("fmin", 0.0)), float(said.get("fmax", 0.0)), "Hz", 4)
        value = said.get("margin")
        if isinstance(value, int | float):
            parts.append(f"{label} at {band} (margin {number(value)})")
            if value < OPEN_MARGIN:
                open_.append(label)
        else:
            parts.append(f"{label} at {band}")
    sentences = [
        Sentence(
            mark="info",
            text="Labelled with the line's other windows: " + ", ".join(parts) + ".",
            detail="Each mode's margin: how much worse the line's next best labelling, giving one "
            "of its pieces another mode, is.",
        )
    ]
    if open_:
        sentences.append(
            Sentence(
                mark="warn",
                text=f"{', '.join(open_)}: a label the images leave open (margin under "
                f"{number(OPEN_MARGIN)}); a person relabels it in Dispersion picking.",
            )
        )
    return sentences


def coherent_band(
    image: DispersionImage, limits: ImageLimits
) -> tuple[tuple[float, float] | None, float]:
    """The band of the image's coherent columns, and their share of its columns."""
    coherent = coherent_columns(image, limits.coherent_level)
    share = round(float(coherent.mean()), 3) if coherent.size else 0.0
    if not coherent.any():
        return None, share
    fs = np.asarray(image.fs, dtype=float)[coherent]
    return (round(float(fs.min()), 2), round(float(fs.max()), 2)), share


def image_metrics(
    image: DispersionImage, limits: ImageLimits, usable_band: tuple[float, float] | None = None
) -> tuple[Measure, ...]:
    """The image's measures (sigpipe's measure_image), each saying what it covers; with the
    records' `usable_band`, the coherent band's share of it."""
    return measure_image(image, limits, usable_band).measures


def records_band(
    run_folder: Path, manifest: RunManifest | None, window: Path
) -> tuple[float, float] | None:
    """The band every record of `window` keeps usable, as sigpipe measured them (their reports):
    the highest low edge, the lowest high edge; None when none says one."""
    path = window / "window.json"
    if manifest is None or not path.exists():
        return None
    selected = MASWWindow.model_validate_json(path.read_text(encoding="utf-8")).selected_files
    folders = {record.name: record.folder for record in manifest.records}
    bands = [
        band
        for one in selected
        if one.name in folders
        and (report := load_report(run_folder / folders[one.name] / PREPROCESSED, SignalReport))
        is not None
        and (band := report.band) is not None
    ]
    if not bands:
        return None
    low, high = max(band[0] for band in bands), min(band[1] for band in bands)
    return (low, high) if low < high else None


def curve_stats(curve: DispersionCurve) -> CurveStats:
    fs, vs = np.asarray(curve.fs, dtype=float), np.asarray(curve.vs, dtype=float)
    lengths = wavelengths(curve)
    return CurveStats(
        label=curve.mode.label,
        n_points=int(fs.size),
        band_hz=(round(float(fs.min()), 2), round(float(fs.max()), 2)),
        wavelength_m=(round(float(lengths.min()), 2), round(float(lengths.max()), 2)),
        uncertainty=_uncertainty(curve, vs),
    )


def curve_metrics(
    image: DispersionImage,
    curve: DispersionCurve,
    limits: CurveLimits,
    nearest_offset: float | None = None,
) -> tuple[Measure, ...]:
    """A saved curve's measures (sigpipe's measure_curve), sampled as a pick is on its image
    (pick_of), each saying what it covers."""
    return measure_curve(image, pick_of(curve, image), limits, nearest_offset).measures


def _uncertainty(curve: DispersionCurve, vs: np.ndarray) -> float | None:
    if curve.vs_err is None:
        return None
    errors = np.asarray(curve.vs_err, dtype=float)
    known = np.isfinite(errors) & (vs > 0)
    return round(float(np.median(errors[known] / vs[known])), 3) if known.any() else None


def _selection_metrics(
    selection: SelectionScores | None, limits: SignalLimits
) -> tuple[Measure, ...]:
    """A passive window's fk selection among its image's measures (sigpipe's selection_measures:
    the share of segments kept against its limit)."""
    if selection is None:
        return ()
    return selection_measures(selection, limits)


def _correlation_metrics(window: Path) -> tuple[Measure, ...]:
    """A passive or passive-active window's stacked correlations measured as a record is, as
    PAC's job saved them (measure_windows); none saved as new as the correlations: none."""
    metrics, _ = saved_measures(window / WINDOW_STREAM)
    return metrics


def measure_windows(run_folder: Path) -> None:
    """Save the measures of every passive or passive-active window's stacked correlations beside
    them: measured as a record is (sigpipe's measure_signal, from the virtual source). A muted
    line's SNR and band on its correlations made again from its records before their muting (a
    muting zeroes their noise, and the correlations' after the slowest arrival); not measured
    without them."""
    manifest = read_manifest(run_folder)
    if manifest is None or str(manifest.preset.mode) not in ("passive", "passive-active"):
        return
    limits = SignalLimits()
    values: dict[str, Any] = manifest.preset.model_dump()
    muting: dict[str, Any] = values.get("muting") or {}
    muted = muting.get("method", "none") != "none"
    profile: Profile | None = None
    if muted:
        try:
            profile = load_profile(manifest.profile.name, workspace())
        except ProfileError:
            profile = None
    unmuted: dict[str, Stream | None] = {}

    def record(name: str) -> Stream | None:
        if name not in unmuted:
            found = before_muting(manifest.preset, profile, name)
            unmuted[name] = None if found is None else single_precision(found)[0]
        return unmuted[name]

    for window in manifest.windows:
        path = run_folder / window.folder / WINDOW_STREAM
        if window.status != "succeeded" or not path.exists():
            continue
        before = (
            _correlations_before_muting(path.parent, manifest, record)
            if profile is not None
            else None
        )
        report = measure_signal(
            load_stream([path])[0],
            limits,
            source="virtual",
            spectra=True,
            records_muted=muted,
            before_muting=None if before is None else (before, 0.0),
            image_band=image_band(manifest.preset),
        )
        band = report.band
        measures = SignalMeasures(
            metrics=report.measures,
            band_hz=None if band is None else (round(band[0], 2), round(band[1], 2)),
        )
        (path.parent / MEASURES_FILE).write_text(
            measures.model_dump_json(indent=2), encoding="utf-8"
        )


def _correlations_before_muting(
    folder: Path, manifest: RunManifest, record: Callable[[str], Stream | None]
) -> Stream | None:
    """A passive-active window's stacked correlations made again from its records before their
    muting (`record`, by name), as its pipeline made them; None without them all."""
    preset = manifest.preset
    if str(preset.mode) != "passive-active":
        return None
    window = MASWWindow.model_validate_json((folder / "window.json").read_text(encoding="utf-8"))
    streams: dict[str, Stream] = {}
    for path in window.selected_files:
        found = record(path.name)
        if found is None:
            return None
        streams[path.name] = found
    try:
        return window_correlations(preset, window, streams)
    except Exception:
        logger.exception("Could not correlate the records of %s before their muting", folder)
        return None


def window_selection(folder: str, xmid: float) -> SelectionScores:
    """Window `xmid`'s fk segment selection as its job saved it (a passive window with the fk
    selection on); a ValueError else."""
    found = load_selection(folder_path(folder) / f"xmid_{xmid:.2f}")
    if found is None:
        raise ValueError(f"No fk selection saved for folder={folder}, xmid={xmid}")
    return found


def window_spectra(folder: str, xmid: float) -> SavedSpectra:
    """The spectra of the stacked correlations window `xmid`'s image was made of (passive and
    passive-active), as its job saved them."""
    return saved_spectra(
        folder_path(folder) / f"xmid_{xmid:.2f}", f"window xmid={xmid} in folder={folder}"
    )


def window_gather(folder: str, xmid: float, norm: str = "trace") -> RecordGather:
    """The stacked correlations window `xmid`'s image was made of (passive and passive-active:
    its Stream_0000.hdf5), as the wiggle plot takes them, the whole of them; the virtual source
    its star. None in an active window: a ValueError."""
    path = folder_path(folder) / f"xmid_{xmid:.2f}" / WINDOW_STREAM
    if not path.exists():
        raise ValueError(f"No stacked correlations for folder={folder}, xmid={xmid}")
    stream = load_stream([path])[0]
    return gather_of(stream, f"xmid {xmid:g} m", norm)
