"""The profiles PAC's processing pages list, read and process alike, by their records
(ProfileRecords): a field profile's, a folder of the records folder (as sigpipe's profile_folder
finds it), or a synthetic one's, the records a drawing of the modeling folder made (its
RECORDS_FOLDER, sigpipe's write_line's); each profile by its name alone (profile_folder: the one
way to a profile's folder), a name both hold refused. And a profile as PAC's pages show it: its
records (file, duration, sampling frequency, source) and its receivers, read by sigpipe's MASW
layer."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from masw.io.drawings import RECORDS_FOLDER
from masw.io.paths import MODELING_DIR, RECORDS_DIR
from sigpipe.io.profile_folder import ProfileError, profile_names, read_profile
from sigpipe.objects.acquisition.profile import Profile

type PositionXZ = tuple[float, float]
# Whose records a profile's are: a field profile's (the records folder's) or a synthetic one's (a
# drawing's).
type ProfileRecords = Literal["field", "synthetic"]


class Acquisition(BaseModel):
    """What the computing pages read of profile `name`. Source positions are empty for a passive
    profile."""

    name: str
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


class ListedProfile(BaseModel):
    """A profile as the processing pages list it: its `name` (its folder's, a synthetic one's
    its drawing's) and its `records`."""

    name: str
    records: ProfileRecords


def listed_profiles() -> list[ListedProfile]:
    """The profiles: the field profiles (the records folder's, as sigpipe's profile_names lists
    them), then the synthetic ones (the drawings that made their records), each by name."""
    fields = profile_names(RECORDS_DIR) if RECORDS_DIR.is_dir() else []
    drawings = profile_names(MODELING_DIR) if MODELING_DIR.is_dir() else []
    return [
        *(ListedProfile(name=name, records="field") for name in fields),
        *(
            ListedProfile(name=name, records="synthetic")
            for name in drawings
            if (MODELING_DIR / name / RECORDS_FOLDER).is_dir()
        ),
    ]


def records_by_profile() -> dict[str, ProfileRecords | None]:
    """The records of each listed profile, by its name, in the listing's order: None where a field
    profile and a synthetic one both have the name, which profile_folder refuses."""
    records: dict[str, ProfileRecords | None] = {}
    for profile in listed_profiles():
        records[profile.name] = None if profile.name in records else profile.records
    return records


def profile_folder(name: str) -> Path:
    """The folder of profile `name`: a field profile's in the records folder, a synthetic one's
    in its drawing's folder. sigpipe's ProfileError where no profile has that name, or where a
    field profile and a synthetic one both have it."""
    records = records_by_profile()
    if name not in records:
        available = ", ".join(records) or "none"
        raise ProfileError(f"Unknown profile '{name}'. Available profiles: {available}.")
    match records[name]:
        case "field":
            return RECORDS_DIR / name
        case "synthetic":
            return MODELING_DIR / name / RECORDS_FOLDER
        case None:
            raise ProfileError(
                f"Profile '{name}' is both a field profile and a drawing's synthetic records: "
                "rename one, the field profile's folder or the drawing's."
            )


# What a profile's folder holds, each file by its name, size and modification time.
type Listing = tuple[tuple[str, int, int], ...]
# Each profile's folder, with what it held when sigpipe read it.
_PROFILES: dict[Path, tuple[Listing, Profile]] = {}


def load_profile(name: str) -> tuple[Path, Profile]:
    """Profile `name`, its folder (profile_folder) and what sigpipe reads of it, named `name` (a
    synthetic profile's folder is its drawing's RECORDS_FOLDER); raises sigpipe's ProfileError (a
    ValueError) when it is unknown, malformed or of a name a field and a synthetic profile both
    hold. sigpipe reads the header of each record (a second for a hundred), and a computing page
    asks for the profile at every record it previews: read again only when the folder's files
    change."""
    folder = profile_folder(name)
    listing: Listing = tuple(
        (entry.name, stat.st_size, stat.st_mtime_ns)
        for entry in sorted(folder.iterdir())
        for stat in (entry.stat(),)
    )
    held = _PROFILES.get(folder)
    if held is None or held[0] != listing:
        held = _PROFILES[folder] = (listing, read_profile(folder).replace(name=name))
    return folder, held[1]


def load_acquisition(name: str) -> Acquisition:
    """Profile `name` (load_profile); raises sigpipe's ProfileError (a ValueError) when it is
    unknown or malformed."""
    profile = load_profile(name)[1]
    return Acquisition(
        name=profile.name,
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
