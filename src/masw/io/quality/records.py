"""The quality of a run's records, as sigpipe measured each as it preprocessed it (its report,
beside it: sigpipe.algorithms.quality.signal's dead, clipped and NaN traces, the SNR and usable
band from a surface-wave window against a noise window, the neighbouring traces' coherence, the
trigger the first breaks point to), against their limits, and the records and traces the run
left out. Shown along the line at each record's shot: the records strip of Visualization, and
the selected record's card."""

from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict

from masw.io.quality.files import NeedsMeasuring, folder_path, line_geometry, read_manifest
from masw.io.quality.sources import stacking_windows
from masw.io.quality.view import (
    NO_REPORT,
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
from sigpipe.algorithms.quality.measures import SignalLimits, SignalReport
from sigpipe.base.stream import Stream
from sigpipe.dataio.run import RunManifest, xmid_of
from sigpipe.dataio.run.reports import load_report
from sigpipe.dataio.signal_plotting import TraceSpectra, load_spectra
from sigpipe.dataio.stream.loading import load_stream
from sigpipe.transformers.composites import PREPROCESSED

GATHER_SAMPLES = 1_200  # the most samples a trace keeps for the wiggle plot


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
    states = States(none=NO_REPORT, failed="not used")
    for record in manifest.records:
        report = _report(run_folder, manifest, record.name)
        metrics = report.measures if report is not None else ()
        band = report.band if report is not None else None
        snr = next((one.value for one in metrics if one.name == "snr_db"), None)
        if record.status == "failed":
            status = states.add("fail")
            said = ["Failed to preprocess"]
        elif record.name in excluded:
            status = states.add("fail")
            said = ["Left out of every window"]
        elif report is None:
            status = states.add_no_report()
            said = [NO_REPORT.capitalize()]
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
                modes=(),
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
    ts = stream.ts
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
    """Record `name`'s spectra, preprocessed, as sigpipe saved them as it measured it;
    NeedsMeasuring when it saved none (a run from before they were saved: the run's Measure saves
    them)."""
    run_folder = folder_path(folder)
    manifest = _manifest(run_folder, folder)
    record = next((one for one in manifest.records if one.name == name), None)
    if record is None or record.status != "succeeded":
        raise ValueError(f"No preprocessed record {name} in folder={folder}")
    found = load_spectra(run_folder / record.folder)
    if found is None:
        raise NeedsMeasuring
    return _as_view(found)


def record_card(folder: str, name: str) -> RecordCard:
    run_folder = folder_path(folder)
    manifest = _manifest(run_folder, folder)
    record = next((one for one in manifest.records if one.name == name), None)
    if record is None:
        raise ValueError(f"No record {name} in folder={folder}")
    report = _report(run_folder, manifest, name)
    metrics = report.measures if report is not None else ()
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
        no_report=record.status == "succeeded" and not left_out and report is None,
        x=x,
        windows=windows,
        excluded_traces=excluded_traces,
    )


def _report(run_folder: Path, manifest: RunManifest, name: str) -> SignalReport | None:
    """Record `name`'s report, sigpipe's beside its preprocessed file; None for a record not
    preprocessed, or saved without it."""
    record = next((one for one in manifest.records if one.name == name), None)
    if record is None or record.status != "succeeded":
        return None
    return load_report(run_folder / record.folder / PREPROCESSED, SignalReport)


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


def _manifest(run_folder: Path, folder: str) -> RunManifest:
    manifest = read_manifest(run_folder)
    if manifest is None:
        raise ValueError(f"No run manifest in folder={folder}: a folder of the older layout")
    return manifest
