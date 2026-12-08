"""A profile as PAC's pages show it: its records (file, duration, sampling frequency, source)
and its receivers, read by sigpipe's MASW layer."""

from pathlib import Path

from pydantic import BaseModel

from masw.io.paths import INPUT_DIR
from sigpipe.objects.profile_folder import profile_folder, read_profile

type PositionXZ = tuple[float, float]


class Acquisition(BaseModel):
    """What the computing pages read of a profile. Source positions are empty for a passive
    profile."""

    folder_path: Path
    files: list[str]
    durations: list[float]
    sampling_frequencies: list[float]
    source_positions: list[PositionXZ]
    receiver_positions: list[PositionXZ]
    # Each record's trigger, s after its first sample, from its file (SEG-2's DELAY); None when
    # the file does not say. The muting moves the record's time origin by it.
    triggers: list[float | None]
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
        durations=[record.duration for record in profile.records],
        sampling_frequencies=[record.sampling_frequency for record in profile.records],
        source_positions=[
            (record.source.x, record.source.z)
            for record in profile.records
            if record.source is not None
        ],
        receiver_positions=[(receiver.x, receiver.z) for receiver in profile.receivers],
        triggers=[record.trigger_time for record in profile.records],
        kind=profile.kind.value,
        modes=[mode.value for mode in profile.modes],
    )
