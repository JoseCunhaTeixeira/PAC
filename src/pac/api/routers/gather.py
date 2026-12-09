"""A profile's record as recorded, for the computing pages' previews (before any run has
processed it): its gather and its spectra, sigpipe's, the record read as the line reads it."""

from typing import Literal

from fastapi import APIRouter, HTTPException

from pac.io.profiles import load_profile
from pac.io.quality.records import gather_of
from pac.models.visualization import RecordGather
from sigpipe.algorithms.records.spectra import stream_spectra
from sigpipe.applications.line.processing import read_record
from sigpipe.objects.acquisition.profile import Record
from sigpipe.objects.records.spectra import TraceSpectra
from sigpipe.objects.records.stream import Stream

router = APIRouter(tags=["gather"])


def _record(folder: str, file: str) -> tuple[Record, Stream]:
    """Record `file` of profile `folder` (a field or synthetic profile: pac.io.profiles), read
    as the line reads it: a 404 where the profile (any name no profile has) or the record is not
    there, or the record does not read (its header read with the profile's, its traces of
    unequal lengths, say), said as sigpipe says a header that does not."""
    try:
        path, profile = load_profile(folder)
        record = profile.record(file)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    try:
        return record, read_record(path, profile, record)
    except ValueError as exc:
        raise HTTPException(
            status_code=404,
            detail=f"Profile '{folder}': sigpipe cannot load record {file} ({exc}).",
        ) from exc


@router.get("/gather/{folder}/{file}")
def get_gather(folder: str, file: str, norm: Literal["trace", "global"] = "trace") -> RecordGather:
    """The record as recorded, each trace at its receiver along the line, normalized by trace or
    over the record (sigpipe's gather view)."""
    record, stream = _record(folder, file)
    return gather_of(stream, file, norm, with_source=record.source is not None)


@router.get("/spectrum/{folder}/{file}")
def get_spectrum(folder: str, file: str) -> TraceSpectra:
    """Each trace's amplitude spectrum as the record's saved figure has it (sigpipe's
    stream_spectra: its mean removed, the whole of it, 0 to Nyquist, each scaled to its own
    largest): where its energy lies, for a filter's band to be chosen by it (a computing page's
    preview)."""
    return stream_spectra(_record(folder, file)[1])
