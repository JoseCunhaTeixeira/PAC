"""The quality of a run's records, as sigpipe measured each as it preprocessed it (its report,
beside it: sigpipe.algorithms.measures.traces' dead, clipped and NaN traces, the SNR and usable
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
from sigpipe.applications.line.folder import SPECTRA_FILE, STREAM_FILE, xmid_of
from sigpipe.applications.line.manifest import RunManifest
from sigpipe.objects.measures.limits import SignalLimits
from sigpipe.objects.measures.report import SignalReport, report_path, reported
from sigpipe.objects.records.spectra import TraceSpectra
from sigpipe.objects.records.stream import Stream

GATHER_SAMPLES = 1_200  # the most samples a trace keeps for the wiggle plot


class RecordCard(Card):
    """A record's card: its measures, what the windows took of it."""

    x_m: float | None  # its shot along the line; None: no source (passive)
    windows: tuple[str, ...]  # the windows that stack it
    excluded_traces: tuple[int, ...]


def records_overview(folder: str) -> Overview:
    """Each record at its shot: its measures against their limits, and its median SNR."""
    run_folder = folder_path(folder)
    manifest = _manifest(run_folder, folder)
    source_positions_m = line_geometry(manifest).source_positions_m
    excluded = set(manifest.exclusions.records)
    cells: list[Cell] = []
    # A record's red: failed to preprocess, or left out of every window.
    states = States(none=NO_REPORT, failed="not used")
    for record in manifest.records:
        report = _report(run_folder, manifest, record.name)
        metrics = report.measures if report is not None else ()
        usable_band_hz = report.usable_band_hz if report is not None else None
        snr_db = next((one.value for one in metrics if one.name == "snr_db"), None)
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
            + (
                f" · shot at {number(source_positions_m[record.name], 4)} m"
                if record.name in source_positions_m
                else ""
            ),
            *said,
        ]
        if snr_db is not None:
            hover.append(f"Median SNR {number(snr_db)} dB")
        if usable_band_hz is not None:
            hover.append(f"Usable band {span(*usable_band_hz, 'Hz')}")
        if left := manifest.exclusions.traces.get(record.name, ()):
            hover.append(f"{plural(len(left), 'trace')} left out")
        cells.append(
            Cell(
                key=record.name,
                x_m=source_positions_m.get(record.name),
                status=status,
                hover=tuple(hover),
                value=snr_db,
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
    positions_m: tuple[float, ...]  # along the line, each trace's receiver
    source_position_m: float | None  # the shot's; None: none (passive)
    time_step_s: float  # between the samples kept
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
    path = run_folder / record.folder / STREAM_FILE
    if not path.exists():
        raise ValueError(f"No preprocessed file for record {name} in folder={folder}")
    stream = Stream.load(path)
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
    amplitudes = np.nan_to_num(np.asarray(stream.amplitudes, dtype=float))
    stride = max(1, -(-amplitudes.shape[1] // GATHER_SAMPLES))
    kept = amplitudes[:, ::stride]
    scale = (
        np.abs(kept).max(axis=1, keepdims=True)
        if norm == "trace"
        else np.full((kept.shape[0], 1), np.abs(kept).max())
    )
    kept = kept / np.where(scale > 0, scale, 1.0)
    source = stream.acquisition.source
    times_s = stream.times_s
    return RecordGather(
        name=name,
        positions_m=tuple(
            round(float(receiver.x_m), 3) for receiver in stream.acquisition.receivers
        ),
        source_position_m=round(float(source.x_m), 3) if with_source else None,
        time_step_s=float(times_s[1] - times_s[0]) * stride,
        traces=tuple(tuple(round(float(value), 2) for value in trace) for trace in kept),
        excluded=excluded,
    )


def _spectra_in(folder: Path) -> TraceSpectra | None:
    """The spectra sigpipe saved in `folder` (a record's, a window's stacked correlations'), for
    the spectrum view; None when it saved none."""
    path = folder / SPECTRA_FILE
    return TraceSpectra.load(path) if path.exists() else None


def saved_spectra(folder: Path, what: str) -> TraceSpectra:
    """The spectra saved in `folder` (a record's, a window's stacked correlations'), as they
    were saved; a ValueError when none were (a run from before they were)."""
    found = _spectra_in(folder)
    if found is None:
        raise ValueError(f"No spectra saved for {what}")
    return found


def record_spectra(folder: str, name: str) -> TraceSpectra:
    """Record `name`'s spectra, preprocessed, as sigpipe saved them as it measured it;
    NeedsMeasuring when it saved none (a run from before they were saved: the run's Measure saves
    them)."""
    run_folder = folder_path(folder)
    manifest = _manifest(run_folder, folder)
    record = next((one for one in manifest.records if one.name == name), None)
    if record is None or record.status != "succeeded":
        raise ValueError(f"No preprocessed record {name} in folder={folder}")
    found = _spectra_in(run_folder / record.folder)
    if found is None:
        raise NeedsMeasuring
    return found


def record_card(folder: str, name: str) -> RecordCard:
    run_folder = folder_path(folder)
    manifest = _manifest(run_folder, folder)
    record = next((one for one in manifest.records if one.name == name), None)
    if record is None:
        raise ValueError(f"No record {name} in folder={folder}")
    report = _report(run_folder, manifest, name)
    metrics = report.measures if report is not None else ()
    source_positions_m = line_geometry(manifest).source_positions_m
    windows = stacking_windows(run_folder).get(name, ())
    excluded_traces = manifest.exclusions.traces.get(name, ())
    left_out = name in manifest.exclusions.records
    said: list[Sentence] = []
    if record.status == "failed":
        said.append(Sentence(mark="fail", text=f"Failed to preprocess: {record.error}."))
    elif left_out:
        said.append(Sentence(mark="fail", text="Left out of every window."))
    if excluded_traces:
        said.append(_traces(excluded_traces, manifest))
    said += warnings(metrics)
    if windows:
        xmids_m = [xmid_of(unit) for unit in windows]
        said.append(
            Sentence(
                mark="info",
                text=f"Used by the {plural(len(windows), 'window')} centred from "
                f"{number(min(xmids_m), 4)} to {number(max(xmids_m), 4)} m."
                if len(windows) > 1
                else f"Used by the window centred at {number(xmids_m[0], 4)} m.",
            )
        )
    elif record.status == "succeeded" and not left_out:
        said.append(
            Sentence(mark="info", text="Used by no window: its shot is beyond the shots used.")
        )
    x_m = source_positions_m.get(name)
    status: Status = "fail" if record.status == "failed" or left_out else measured_status(metrics)
    return RecordCard(
        key=name,
        status=status,
        title=name + (f" · shot at {number(x_m, 4)} m" if x_m is not None else ""),
        sentences=tuple(said),
        measures=metrics,
        no_report=record.status == "succeeded" and not left_out and report is None,
        x_m=x_m,
        windows=windows,
        excluded_traces=excluded_traces,
    )


def _report(run_folder: Path, manifest: RunManifest, name: str) -> SignalReport | None:
    """Record `name`'s report, sigpipe's beside its preprocessed file; None for a record not
    preprocessed, or saved without it."""
    record = next((one for one in manifest.records if one.name == name), None)
    if record is None or record.status != "succeeded":
        return None
    unit = run_folder / record.folder / STREAM_FILE
    return SignalReport.load(report_path(unit)) if reported(unit) else None


def _traces(traces: tuple[int, ...], manifest: RunManifest) -> Sentence:
    receiver_positions_m = line_geometry(manifest).receiver_positions_m
    where = ", ".join(
        f"{number(receiver_positions_m[trace], 4)} m"
        if trace < len(receiver_positions_m)
        else f"#{trace}"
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
