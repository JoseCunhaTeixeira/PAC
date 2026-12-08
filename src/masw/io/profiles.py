"""A profile as PAC's pages show it: its records (file, duration, sampling frequency, source)
and its receivers, read by sigpipe's MASW layer."""

from pathlib import Path

from pydantic import BaseModel

from masw.io.paths import INPUT_DIR
from sigpipe.io.profile_folder import profile_folder, read_profile

type PositionXZ = tuple[float, float]


class Acquisition(BaseModel):
    """What the computing pages read of a profile. Source positions are empty for a passive
    profile."""

    folder_path: Path
    files: list[str]
    durations_s: list[float]
    sampling_frequencies_hz: list[float]
    source_positions_m: list[PositionXZ]
    receiver_positions_m: list[PositionXZ]
    # Each record's trigger, after its first sample, from its file (SEG-2's DELAY); None when the
    # file does not say. The muting moves the record's time origin by it.
    trigger_times_s: list[float | None]
    kind: str
    modes: list[str]


def load_acquisition(folder_name: str) -> Acquisition:
    """Profile `folder_name`; raises sigpipe's ProfileError (a ValueError) when it is unknown or
    malformed."""
    folder = profile_folder(INPUT_DIR, folder_name)
    profile = read_profile(folder)
    return Acquisition(
        folder_path=folder,
        files=[record.name for record in profile.records],
        durations_s=[record.duration_s for record in profile.records],
        sampling_frequencies_hz=[record.sampling_frequency_hz for record in profile.records],
        source_positions_m=[
            (record.source.x_m, record.source.z_m)
            for record in profile.records
            if record.source is not None
        ],
        receiver_positions_m=[(receiver.x_m, receiver.z_m) for receiver in profile.receivers],
        trigger_times_s=[record.trigger_time_s for record in profile.records],
        kind=profile.kind.value,
        modes=[mode.value for mode in profile.modes],
    )
