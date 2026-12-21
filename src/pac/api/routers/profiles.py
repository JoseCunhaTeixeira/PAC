"""The profiles the processing pages list and read: each by its name, with its records (a field
profile's or a synthetic one's), a profile as sigpipe reads it, a record of it as recorded (its
gather and its spectra, sigpipe's, the record read as its processing reads it: the computing pages'
previews, before any run has processed it), and the windows a windowing makes of it."""

from typing import Literal

from fastapi import APIRouter, HTTPException
from sigpipe.algorithms.acquisition.windowing import build_windows
from sigpipe.algorithms.records.spectra import stream_spectra
from sigpipe.applications.profile.processing import muting_keeps_everything, read_record
from sigpipe.objects.acquisition.profile import Profile, Record
from sigpipe.objects.acquisition.window import Windowing
from sigpipe.objects.records.spectra import TraceSpectra
from sigpipe.objects.records.stream import Stream
from sigpipe.pipelines.pipeline import Pipeline

from pac.api.answers import answered
from pac.io.profiles import listed_profiles, load_profile
from pac.io.quality.records import gather_of
from pac.models.processing import ListedProfile, WindowSummary
from pac.models.visualization import RecordGather

router = APIRouter(tags=["profiles"])


@router.get("/profiles")
def list_profiles() -> list[ListedProfile]:
    """The profiles, each with its records: the field profiles, then the synthetic ones, each by
    name."""
    return listed_profiles()


@router.get("/profiles/{profile}")
def get_profile(profile: str) -> Profile:
    """Profile `profile` as sigpipe reads it: its records and its receivers; a 404 when no profile
    has the name, or when it does not read."""
    return answered(lambda: load_profile(profile)[1])


@router.get("/profiles/{profile}/records/{record}/gather")
def get_gather(
    profile: str, record: str, norm: Literal["trace", "global"] = "trace"
) -> RecordGather:
    """The record as recorded, each trace at its receiver along the profile, normalized by trace or
    over the record (sigpipe's gather view)."""
    found, stream = _record(profile, record)
    return gather_of(stream, record, norm, with_source=found.source is not None)


@router.get("/profiles/{profile}/records/{record}/spectra")
def get_spectra(profile: str, record: str) -> TraceSpectra:
    """Each trace's amplitude spectrum as the record's saved figure has it (sigpipe's
    stream_spectra: its mean removed, the whole of it, 0 to Nyquist, each scaled to its own
    largest): where its energy lies, for a filter's band to be chosen by it (a computing page's
    preview)."""
    return stream_spectra(_record(profile, record)[1])


@router.post("/profiles/{profile}/windows")
def preview_windows(profile: str, windowing: Windowing) -> list[WindowSummary]:
    """The windows `windowing` makes of the profile, as the processing form previews them; a 422
    where the profile does not read or the windowing makes none."""
    try:
        windows = build_windows(load_profile(profile)[1], windowing)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return [
        WindowSummary(
            xmid_m=window.xmid_m,
            start_index=window.receiver_indices[0],
            end_index=window.receiver_indices[-1],
            shot_count=len(window.records),
            source_positions_m=[acquisition.source.x_m for acquisition in window.acquisitions],
        )
        for window in windows
    ]


@router.post("/profiles/{profile}/muting")
def check_muting(profile: str, steps: Pipeline) -> bool:
    """Whether the muting row's steps (its Shift and Mute) keep everything of the profile's
    records, which sigpipe refuses (muting_keeps_everything): the processing form holds Compute
    then; a 404 where the profile is not there."""
    return muting_keeps_everything(steps, answered(lambda: load_profile(profile))[1].records)


def _record(profile: str, record: str) -> tuple[Record, Stream]:
    """Record `record` of profile `profile` (a field or synthetic profile: pac.io.profiles), read as
    its processing reads it: a 404 where the profile (any name no profile has) or the record is not
    there, or the record does not read (its header read with the profile's, its traces of unequal
    lengths, say), said as sigpipe says a header that does not."""
    path, read = answered(lambda: load_profile(profile))
    found = answered(lambda: read.record(record))
    try:
        return found, read_record(path, read, found)
    except ValueError as exc:
        raise HTTPException(
            status_code=404,
            detail=f"Profile '{profile}': record {record} cannot be loaded ({exc}).",
        ) from exc
