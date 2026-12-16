"""The quality of a run's records, as sigpipe measured each as it preprocessed it (its report,
beside it: sigpipe.algorithms.measures.traces' dead, clipped and NaN traces, the SNR and usable
band from a surface-wave window against a noise window, the neighbouring traces' coherence, the
trigger the first breaks point to), against their limits, the records and traces the run left
out, and what was done to each (its trigger and mute: units.unit_settings). Shown along the line
at each record's shot: the records strip of Visualization, and the selected record's card, its
state and its measures' warnings."""

from collections.abc import Iterable
from pathlib import Path

from sigpipe.applications.line.folder import SPECTRA_FILE, STREAM_FILE, xmid_of
from sigpipe.applications.line.manifest import RecordOutcome, RunManifest
from sigpipe.objects.acquisition.acquisition import known_acquisition
from sigpipe.objects.measures.report import Measure, SignalReport, report_path, reported
from sigpipe.objects.records.spectra import TraceSpectra
from sigpipe.objects.records.stream import Stream
from sigpipe.pipelines.steps.records import Mute

from pac.io.paths import run_path
from pac.io.quality.files import NeedsMeasuring, line_geometry, run_manifest
from pac.io.quality.sources import stacking_windows
from pac.io.quality.units import unit_settings
from pac.io.quality.view import (
    NO_REPORT,
    States,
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
    Overview,
    RecordCard,
    RecordGather,
    RecordMuting,
    Sentence,
    Track,
)
from pac.views import GATHER_SAMPLES, gather_view


def records_overview(folder: str) -> Overview:
    """Each record at its shot: its measures against their limits, and its median SNR."""
    run_folder = run_path(folder)
    manifest = run_manifest(folder)
    source_positions_m = line_geometry(manifest).source_positions_m
    excluded = set(manifest.exclusions.records)
    cells: list[Cell] = []
    # The SNR's limit, as the reports judged it: none to draw when they were judged at others.
    snr_limits_db: set[float | None] = set()
    states = States(none=NO_REPORT)
    for record in manifest.records:
        report = _report(run_folder, manifest, record.name)
        metrics = report.measures if report is not None else ()
        snr_limits_db |= {one.threshold for one in metrics if one.name == "snr_db"}
        usable_band_hz = report.usable_band_hz if report is not None else None
        snr_db = next((one.value for one in metrics if one.name == "snr_db"), None)
        if record.status == "succeeded" and record.name not in excluded and report is None:
            status = states.add_no_report()
            said = [NO_REPORT.capitalize()]
        else:
            badge = _badge(record, record.name in excluded, metrics)
            status = states.add(badge.status)
            said = state_lines(status, metrics, badge.why)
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
            limit=snr_limits_db.pop() if len(snr_limits_db) == 1 else None,
            bound="min",
        ),
    )


def record_gather(folder: str, name: str, norm: str = "trace") -> RecordGather:
    """Record `name` preprocessed, as sigpipe's gather view shows it (gather_of), normalized by
    trace or over the record."""
    run_folder = run_path(folder)
    manifest = run_manifest(folder)
    record = next((one for one in manifest.records if one.name == name), None)
    if record is None or record.status != "succeeded":
        raise ValueError(f"Run {folder} has no preprocessed record {name}.")
    path = run_folder / record.folder / STREAM_FILE
    if not path.exists():
        raise ValueError(f"Run {folder} has no preprocessed file for record {name}.")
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
    """`stream` as the wiggle plot takes it, the whole of it: sigpipe's gather view (every trace
    at most GATHER_SAMPLES samples, normalized by trace or over the gather), its values rounded for
    the answer; its source's position, and each trace's distance from it (as sigpipe's mute
    measures them, along the ground), when `with_source`. ValueError where its receivers are not
    known (sigpipe's known_acquisition)."""
    view = gather_view(stream, GATHER_SAMPLES, per_trace=norm == "trace")
    acquisition = known_acquisition(view.acquisition)
    return RecordGather(
        name=name,
        positions_m=tuple(round(receiver.x_m, 3) for receiver in acquisition.receivers),
        source_position_m=round(acquisition.source.x_m, 3) if with_source else None,
        offsets_m=(
            tuple(round(float(offset_m), 3) for offset_m in acquisition.offsets_m)
            if with_source
            else None
        ),
        time_step_s=1 / view.sampling_frequency_hz,
        traces=tuple(tuple(round(float(value), 2) for value in trace) for trace in view.amplitudes),
        excluded=excluded,
    )


def _spectra_in(folder: Path) -> TraceSpectra | None:
    """The spectra sigpipe saved in a record's `folder`, for the spectrum view; None when it saved
    none."""
    path = folder / SPECTRA_FILE
    return TraceSpectra.load(path) if path.exists() else None


def record_spectra(folder: str, name: str) -> TraceSpectra:
    """Record `name`'s spectra, preprocessed, as sigpipe saved them as it measured it;
    NeedsMeasuring when it saved none (a run from before they were saved: the run's Measure saves
    them)."""
    run_folder = run_path(folder)
    manifest = run_manifest(folder)
    record = next((one for one in manifest.records if one.name == name), None)
    if record is None or record.status != "succeeded":
        raise ValueError(f"Run {folder} has no preprocessed record {name}.")
    found = _spectra_in(run_folder / record.folder)
    if found is None:
        raise NeedsMeasuring
    return found


# Why a record is refused: PAC leaves none out, a workflow's cleaning does (PACo's).
CLEANED_OUT = "Left out of every window by the cleaning"


def _badge(record: RecordOutcome, left_out: bool, measures: Iterable[Measure]) -> Badge:
    """A record's badge: failed to preprocess, its error said; refused where the cleaning left
    it out of every window (`left_out`); else by its `measures`."""
    if record.status == "failed":
        return Badge(
            status="failed", why=f"Failed to preprocess: {record.error or 'no error saved'}"
        )
    if left_out:
        return Badge(status="refused", why=CLEANED_OUT)
    return Badge(status=measured_status(measures))


def record_card(folder: str, name: str) -> RecordCard:
    run_folder = run_path(folder)
    manifest = run_manifest(folder)
    record = next((one for one in manifest.records if one.name == name), None)
    if record is None:
        raise ValueError(f"Run {folder} has no record {name}.")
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
                text=f"Used by the {plural(len(windows), 'window')} from "
                f"{xmid_text(min(xmids_m))} to {xmid_text(max(xmids_m))}."
                if len(windows) > 1
                else f"Used by the window at {xmid_text(xmids_m[0])}.",
            )
        )
    elif record.status == "succeeded" and not left_out:
        said.append(
            Sentence(
                mark="info",
                text="Used by no window. Its shot is outside every window's shot range.",
            )
        )
    x_m = source_positions_m.get(name)
    badge = _badge(record, left_out, metrics)
    return RecordCard(
        key=name,
        status=badge.status,
        why=badge.why,
        title=name + (f" · shot at {number(x_m, 4)} m" if x_m is not None else ""),
        sentences=tuple(said),
        no_report=record.status == "succeeded" and not left_out and report is None,
        settings=unit_settings(folder, name),
        x_m=x_m,
        windows=windows,
        excluded_traces=excluded_traces,
        muting=_muting(manifest, name),
    )


def _muting(manifest: RunManifest, name: str) -> RecordMuting | None:
    """Record `name`'s mute as its steps ran it (its own, else the records'), its signal width and
    its taper in seconds of the record; None without a mute."""
    muting = manifest.processing.steps_of(name).first(Mute)
    record = next((one for one in manifest.profile.records if one.name == name), None)
    if muting is None or record is None:
        return None
    sampling_frequency_hz = record.sampling_frequency_hz
    return RecordMuting(
        min_time_s=muting.min_time_s,
        max_time_s=muting.max_time_s,
        min_velocity_m_per_s=muting.min_velocity_m_per_s,
        max_velocity_m_per_s=muting.max_velocity_m_per_s,
        pulse_duration_s=muting.pulse_duration_at(sampling_frequency_hz),
        taper_duration_s=muting.taper_sample_count / sampling_frequency_hz,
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
        text=f"Left out of the windows: its {'trace' if len(traces) == 1 else 'traces'} "
        f"at {where}.",
    )
