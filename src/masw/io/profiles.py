"""A profile as PAC's pages show it: its records (file, duration, sampling frequency, source)
and its receivers, read by sigpipe's MASW layer."""

from pathlib import Path

from pydantic import BaseModel

from masw.io.paths import INPUT_DIR
from sigpipe.io.profile_folder import profile_folder, read_profile
from sigpipe.objects.acquisition.profile import Profile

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


# What a profile's folder holds, each file by its name, size and modification time.
type Listing = tuple[tuple[str, int, int], ...]
# Each profile's folder, with what it held when sigpipe read it.
_PROFILES: dict[Path, tuple[Listing, Profile]] = {}


def load_profile(folder_name: str) -> tuple[Path, Profile]:
    """Profile `folder_name`, its folder and what sigpipe reads of it; raises sigpipe's
    ProfileError (a ValueError) when it is unknown or malformed. sigpipe reads the header of each
    record (a second for a hundred), and a computing page asks for the profile at every record it
    previews: read again only when the folder's files change."""
    folder = profile_folder(INPUT_DIR, folder_name)
    listing: Listing = tuple(
        (entry.name, stat.st_size, stat.st_mtime_ns)
        for entry in sorted(folder.iterdir())
        for stat in (entry.stat(),)
    )
    held = _PROFILES.get(folder)
    if held is None or held[0] != listing:
        held = _PROFILES[folder] = (listing, read_profile(folder))
    return folder, held[1]


def load_acquisition(folder_name: str) -> Acquisition:
    """Profile `folder_name`; raises sigpipe's ProfileError (a ValueError) when it is unknown or
    malformed."""
    folder, profile = load_profile(folder_name)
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
