"""The quality of a run's records: sigpipe's measures of each preprocessed record
(sigpipe.algorithms.quality.signal: dead, clipped and NaN traces, the SNR and usable band from a
surface-wave window against a noise window, the neighbouring traces' coherence, the trigger the
first breaks point to), against their limits, and the records and traces the run left out. Shown
along the line at each record's shot: the records strip of Visualization, and the selected
record's card."""

import logging
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict

from masw.io.paths import workspace
from masw.io.quality.files import folder_path, line_geometry, read_manifest
from masw.io.quality.sources import stacking_windows
from masw.io.quality.view import (
    Card,
    Cell,
    Overview,
    Sentence,
    States,
    Status,
    Track,
    measured_status,
    number,
    plural,
    span,
    state_lines,
    warnings,
)
from sigpipe.algorithms.presets import Preset
from sigpipe.algorithms.quality.measures import Measure, SignalLimits, line_reach, measure_signal
from sigpipe.base.profile import Profile, Record
from sigpipe.base.stream import Stream
from sigpipe.dataio.profile import ProfileError, load_profile
from sigpipe.dataio.run import RunManifest, xmid_of
from sigpipe.dataio.signal_plotting import TraceSpectra, load_spectra, save_spectra, stream_spectra
from sigpipe.dataio.stream.loading import load_stream
from sigpipe.transformers.composites import (
    PREPROCESSED,
    shot_time_s,
    trigger_shift_s,
    unmuted_record,
)

logger = logging.getLogger(__name__)

MEASURES_FILE = "SignalMeasures_0000.json"  # beside a record's preprocessed file, PAC's job's
GATHER_SAMPLES = 1_200  # the most samples a trace keeps for the wiggle plot


class SignalMeasures(BaseModel):
    """A preprocessed record's measures against their limits and its usable band, saved when
    PAC's job processed it: Visualization reads them and never measures."""

    model_config = ConfigDict(frozen=True)

    metrics: tuple[Measure, ...]
    band_hz: tuple[float, float] | None


def measure_records(run_folder: Path) -> None:
    """Save the measures of every record run `run_folder` preprocessed, beside it, and its
    spectra's figure (the preprocessed record's): its noise measured before its muting
    (before_muting), within the line's reach (sigpipe's line_reach: where the traces' SNR, by
    distance from the shots, falls under its limit; an active line's)."""
    manifest = read_manifest(run_folder)
    if manifest is None:
        return
    limits = SignalLimits()
    active = manifest.profile.kind == "active"
    try:
        profile: Profile | None = load_profile(manifest.profile.name, workspace())
    except ProfileError:
        profile = None
    records = {one.path.name: one for one in profile.records} if profile is not None else {}
    done = [
        (record, path)
        for record in manifest.records
        if record.status == "succeeded"
        and (path := run_folder / record.folder / PREPROCESSED).exists()
    ]
    # Each record before its muting and where its shot is on it: what its noise is measured on.
    unmuted = {
        record.name: single_precision(found)
        for record, _ in done
        if (found := before_muting(manifest.preset, profile, record.name)) is not None
    }
    reach_m = (
        line_reach(
            (
                unmuted.get(record.name)
                or (
                    load_stream([path])[0],
                    shot_context(manifest.preset, records.get(record.name))[0],
                )
                for record, path in done
            ),
            limits,
            _span(profile),
        )
        if active and profile is not None
        else None
    )
    for record, path in done:
        stream = load_stream([path])[0]
        shot_s, applied_s = shot_context(manifest.preset, records.get(record.name))
        metrics, band = signal_metrics(
            stream,
            limits,
            active=active,
            shot_s=shot_s,
            applied_s=applied_s,
            excluded=manifest.exclusions.traces.get(record.name, ()),
            reach_m=reach_m,
            unmuted=unmuted.get(record.name),
            spectra=True,
            image_band=image_band(manifest.preset),
        )
        measures = SignalMeasures(metrics=metrics, band_hz=band)
        (path.parent / MEASURES_FILE).write_text(
            measures.model_dump_json(indent=2), encoding="utf-8"
        )
        try:
            save_spectra(stream, path.parent, band)
        except Exception:  # a figure must not lose the measures
            logger.exception("Could not draw the spectra of %s", path.parent)


def single_precision(found: tuple[Stream, float]) -> tuple[Stream, float]:
    """A record before its muting in single precision: a line's records held at once."""
    stream, shot_s = found
    return stream.replace(xt=np.asarray(stream.xt, dtype=np.float32)), shot_s


def _span(profile: Profile) -> float:
    positions = [receiver.x for receiver in profile.receivers]
    return max(positions) - min(positions) if positions else 0.0


def before_muting(
    preset: Preset, profile: Profile | None, name: str
) -> tuple[Stream, float] | None:
    """Record `name` before its muting, and where its shot is on it (s): what its noise is
    measured on (a muting zeroes the noise window after the slowest arrival; a trigger's shift,
    part of the muting, drops the one before the trigger), preprocessed as `preset` has it from
    its input file (sigpipe's unmuted_record: neither its trigger shifted nor muted, its shot
    at shot_time_s). None when it is not muted (its saved record is the same), or its input is
    not at hand."""
    values: dict[str, Any] = preset.model_dump()
    muting: dict[str, Any] = values.get("muting") or {}
    records = profile.records if profile is not None else ()
    found = next((one for one in records if one.path.name == name), None)
    if (
        profile is None
        or found is None
        or muting.get("method", "none") == "none"
        or not found.path.exists()
    ):
        return None
    return unmuted_record(preset, found, profile), shot_time_s(preset, found)


class RecordCard(Card):
    """A record's card: its measures, what the windows took of it."""

    x: float | None  # its shot along the line; None: no source (passive)
    windows: tuple[str, ...]  # the windows that stack it
    excluded_traces: tuple[int, ...]


def records_overview(folder: str) -> Overview:
    """Each record at its shot: its measures against their limits, and its median SNR."""
    run_folder = folder_path(folder)
    manifest = _manifest(run_folder, folder)
    sources = line_geometry(run_folder, manifest).sources
    excluded = set(manifest.exclusions.records)
    cells: list[Cell] = []
    # A record's red: failed to preprocess, or left out of every window.
    states = States(none="not measured", failed="not used")
    for record in manifest.records:
        metrics, band = _measured(run_folder, manifest, record.name)
        snr = next((one.value for one in metrics if one.name == "snr_db"), None)
        if record.status == "failed":
            status = states.add("fail")
            said = ["Failed to preprocess"]
        elif record.name in excluded:
            status = states.add("fail")
            said = ["Left out of every window"]
        else:
            status = states.add(measured_status(metrics))
            said = state_lines(status, metrics)
        hover = [
            record.name
            + (f" · shot at {number(sources[record.name], 4)} m" if record.name in sources else ""),
            *said,
        ]
        if snr is not None:
            hover.append(f"Median SNR {number(snr)} dB")
        if band is not None:
            hover.append(f"Usable band {span(*band, 'Hz')}")
        if left := manifest.exclusions.traces.get(record.name, ()):
            hover.append(f"{plural(len(left), 'trace')} left out")
        cells.append(
            Cell(
                key=record.name,
                x=sources.get(record.name),
                status=status,
                hover=tuple(hover),
                value=snr,
            )
        )
    traces = sum(len(one) for one in manifest.exclusions.traces.values())
    said = [plural(len(manifest.records), "record"), *states.counts()]
    if traces:
        said.append(f"{plural(traces, 'trace')} left out")
    return Overview(
        summary=" · ".join(said),
        legend=states.legend(),
        cells=tuple(cells),
        track=Track(
            label="Median SNR (dB)",
            short="SNR",
            kind="value",
            limit=SignalLimits().min_snr_db,
            bound="min",
        ),
    )


class RecordGather(BaseModel):
    """A record as the windows used it (preprocessed), for the wiggle plot along the line."""

    model_config = ConfigDict(frozen=True)

    name: str
    positions: tuple[float, ...]  # m along the line, each trace's receiver
    source: float | None  # the shot's; None: none (passive)
    dt: float  # s between the samples kept
    traces: tuple[tuple[float, ...], ...]  # each normalized to its largest value, or the record's
    excluded: tuple[int, ...]  # the traces left out of the windows


def record_gather(folder: str, name: str, norm: str = "trace") -> RecordGather:
    """Record `name` preprocessed, every trace at most GATHER_SAMPLES samples (kept one in
    several: the display does not need the rest), normalized by trace or over the record."""
    run_folder = folder_path(folder)
    manifest = _manifest(run_folder, folder)
    record = next((one for one in manifest.records if one.name == name), None)
    if record is None or record.status != "succeeded":
        raise ValueError(f"No preprocessed record {name} in folder={folder}")
    path = run_folder / record.folder / PREPROCESSED
    if not path.exists():
        raise ValueError(f"No preprocessed file for record {name} in folder={folder}")
    stream = load_stream([path])[0]
    return gather_of(
        stream,
        name,
        norm,
        with_source=manifest.profile.kind != "passive",
        excluded=manifest.exclusions.traces.get(name, ()),
    )


def gather_of(
    stream: Stream,
    name: str,
    norm: str = "trace",
    with_source: bool = True,
    excluded: tuple[int, ...] = (),
) -> RecordGather:
    """`stream` as the wiggle plot takes it, the whole of it: every trace at most GATHER_SAMPLES
    samples (kept one in several: the display does not need the rest), normalized by trace or
    over the gather; its source's position when `with_source`."""
    xt = np.nan_to_num(np.asarray(stream.xt, dtype=float))
    stride = max(1, -(-xt.shape[1] // GATHER_SAMPLES))
    kept = xt[:, ::stride]
    scale = (
        np.abs(kept).max(axis=1, keepdims=True)
        if norm == "trace"
        else np.full((kept.shape[0], 1), np.abs(kept).max())
    )
    kept = kept / np.where(scale > 0, scale, 1.0)
    source = stream.acquisition.source
    ts = np.asarray(stream.ts, dtype=float)
    return RecordGather(
        name=name,
        positions=tuple(round(float(receiver.x), 3) for receiver in stream.acquisition.receivers),
        source=round(float(source.x), 3) if with_source else None,
        dt=float(ts[1] - ts[0]) * stride,
        traces=tuple(tuple(round(float(value), 2) for value in trace) for trace in kept),
        excluded=excluded,
    )


class SavedSpectra(BaseModel):
    """A stream's spectra as its job saved them beside it (sigpipe's save_spectra), for the
    spectrum view: each trace's amplitude spectrum at its receiver along the line."""

    model_config = ConfigDict(frozen=True)

    positions: tuple[float, ...]  # m
    freqs: tuple[float, ...]  # Hz, 0 to Nyquist
    amplitude: tuple[tuple[float, ...], ...]  # traces x freqs, 0 to 1 of each trace's largest
    band_hz: tuple[float, float] | None  # the band drawn over them: the record's usable band


def saved_spectra(folder: Path, what: str) -> SavedSpectra:
    """The spectra saved in `folder` (a record's, a window's stacked correlations'), as they
    were saved; a ValueError when none were (a run from before they were)."""
    found = load_spectra(folder)
    if found is None:
        raise ValueError(f"No spectra saved for {what}")
    return _as_view(found)


def _as_view(found: TraceSpectra) -> SavedSpectra:
    return SavedSpectra(
        positions=tuple(round(float(x), 3) for x in found.positions),
        freqs=tuple(round(float(f), 3) for f in found.freqs),
        amplitude=tuple(tuple(round(float(v), 3) for v in trace) for trace in found.amplitude),
        band_hz=found.band,
    )


def record_spectra(folder: str, name: str) -> SavedSpectra:
    """Record `name`'s spectra, preprocessed, as its job saved them; computed from its saved
    record when it saved none (a run from before they were saved), with the usable band its
    measures give."""
    run_folder = folder_path(folder)
    manifest = _manifest(run_folder, folder)
    record = next((one for one in manifest.records if one.name == name), None)
    if record is None or record.status != "succeeded":
        raise ValueError(f"No preprocessed record {name} in folder={folder}")
    found = load_spectra(run_folder / record.folder)
    if found is None:
        path = run_folder / record.folder / PREPROCESSED
        if not path.exists():
            raise ValueError(f"No preprocessed file for record {name} in folder={folder}")
        _, band = _measured(run_folder, manifest, name)
        found = stream_spectra(load_stream([path])[0], band)
    return _as_view(found)


def record_card(folder: str, name: str) -> RecordCard:
    run_folder = folder_path(folder)
    manifest = _manifest(run_folder, folder)
    record = next((one for one in manifest.records if one.name == name), None)
    if record is None:
        raise ValueError(f"No record {name} in folder={folder}")
    metrics, _ = _measured(run_folder, manifest, name)
    sources = line_geometry(run_folder, manifest).sources
    windows = stacking_windows(run_folder).get(name, ())
    excluded_traces = manifest.exclusions.traces.get(name, ())
    left_out = name in manifest.exclusions.records
    said: list[Sentence] = []
    if record.status == "failed":
        said.append(Sentence(mark="fail", text=f"Failed to preprocess: {record.error}."))
    elif left_out:
        said.append(Sentence(mark="fail", text="Left out of every window."))
    if excluded_traces:
        said.append(_traces(excluded_traces, run_folder, manifest))
    said += warnings(metrics)
    if windows:
        xmids = [xmid_of(unit) for unit in windows]
        said.append(
            Sentence(
                mark="info",
                text=f"Used by the {plural(len(windows), 'window')} centred from "
                f"{number(min(xmids), 4)} to {number(max(xmids), 4)} m."
                if len(windows) > 1
                else f"Used by the window centred at {number(xmids[0], 4)} m.",
            )
        )
    elif record.status == "succeeded" and not left_out:
        said.append(
            Sentence(mark="info", text="Used by no window: its shot is beyond the shots used.")
        )
    x = sources.get(name)
    status: Status = "fail" if record.status == "failed" or left_out else measured_status(metrics)
    return RecordCard(
        key=name,
        status=status,
        title=name + (f" · shot at {number(x, 4)} m" if x is not None else ""),
        sentences=tuple(said),
        measures=metrics,
        x=x,
        windows=windows,
        excluded_traces=excluded_traces,
    )


def _measured(
    run_folder: Path, manifest: RunManifest, name: str
) -> tuple[tuple[Measure, ...], tuple[float, float] | None]:
    """Record `name`'s measures and usable band, as PAC's job saved them beside its preprocessed
    file; none for a record not preprocessed."""
    record = next((one for one in manifest.records if one.name == name), None)
    if record is None or record.status != "succeeded":
        return (), None
    return saved_measures(run_folder / record.folder / PREPROCESSED)


def _traces(traces: tuple[int, ...], run_folder: Path, manifest: RunManifest) -> Sentence:
    receivers = line_geometry(run_folder, manifest).receivers
    where = ", ".join(
        f"{number(receivers[trace], 4)} m" if trace < len(receivers) else f"#{trace}"
        for trace in traces
    )
    return Sentence(
        mark="info",
        text=f"Its {'trace' if len(traces) == 1 else 'traces'} at {where} left out of the windows.",
    )


def signal_metrics(
    stream: Stream,
    limits: SignalLimits,
    *,
    active: bool,
    shot_s: float = 0.0,
    applied_s: float | None = None,
    excluded: tuple[int, ...] = (),
    reach_m: float | None = None,
    unmuted: tuple[Stream, float] | None = None,
    spectra: bool = False,
    image_band: tuple[float, float] | None = None,
) -> tuple[tuple[Measure, ...], tuple[float, float] | None]:
    """Preprocessed record `stream`'s measures (sigpipe's measure_signal): its traces `excluded`
    left out, those within `reach_m` of the shot (the line's reach) measured, its times from the
    shot at `shot_s` (`applied_s`: the shift its muting applied), its noise on the record before
    its muting (`unmuted`), its traces against their neighbours' spectra with `spectra`, its SNR
    and coherence in the part of its usable band the dispersion images use (`image_band`).
    Returns the measures, each with what it covers, and the usable band itself."""
    report = measure_signal(
        stream,
        limits,
        source="shot" if active else "none",
        shot_s=shot_s,
        applied_s=applied_s,
        excluded=excluded,
        reach_m=reach_m,
        before_muting=unmuted,
        spectra=spectra,
        image_band=image_band,
    )
    band = report.band
    rounded = None if band is None else (round(band[0], 2), round(band[1], 2))
    return report.measures, rounded


def image_band(preset: Preset) -> tuple[float, float] | None:
    """The band the run's dispersion images use (its dispersion's fmin and fmax), what a
    signal's SNR and coherence are measured in; None when either is not set."""
    dispersion: dict[str, Any] = preset.model_dump().get("dispersion") or {}
    fmin, fmax = dispersion.get("fmin"), dispersion.get("fmax")
    if isinstance(fmin, int | float) and isinstance(fmax, int | float):
        return float(fmin), float(fmax)
    return None


def shot_context(preset: Preset, found: Record | None) -> tuple[float, float | None]:
    """Where record `found`'s shot is on its preprocessed file, and the shift its muting applied
    (None: off): with its muting on, at 0 once moved by the trigger; off, where its file puts it
    (0 when it says nothing)."""
    if found is None:
        return 0.0, None
    shift = trigger_shift_s(preset, found)
    muting: dict[str, Any] = preset.model_dump().get("muting") or {}
    muted = muting.get("method", "none") != "none" and "trigger" in type(preset).model_fields
    return shot_time_s(preset, found) - shift, shift if muted else None


def saved_measures(path: Path) -> tuple[tuple[Measure, ...], tuple[float, float] | None]:
    """The measures of the preprocessed record in `path` as PAC's job saved them; none when it
    saved none as new as the record (a run processed before they were saved)."""
    saved = path.parent / MEASURES_FILE
    if not path.exists() or not saved.exists() or saved.stat().st_mtime < path.stat().st_mtime:
        return (), None
    measures = SignalMeasures.model_validate_json(saved.read_text(encoding="utf-8"))
    return measures.metrics, measures.band_hz


def _manifest(run_folder: Path, folder: str) -> RunManifest:
    manifest = read_manifest(run_folder)
    if manifest is None:
        raise ValueError(f"No run manifest in folder={folder}: a folder of the older layout")
    return manifest
