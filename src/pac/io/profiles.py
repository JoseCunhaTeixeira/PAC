"""The profiles PAC's processing pages list, read and process alike, by their records' kind
(RecordKind): a field profile's, a folder of the records folder (as sigpipe's profile_folder
finds it), or a synthetic one's, the records a drawing of the modeling folder made (its
RECORDS_FOLDER, sigpipe's write_line's); each profile by its name alone (profile_folder: the one
way to a profile's folder), a name both hold refused; and read by sigpipe (load_profile)."""

from pathlib import Path

from pac.io.drawings import RECORDS_FOLDER
from pac.io.paths import MODELING_DIR, RECORDS_DIR
from pac.models.processing import ListedProfile, RecordKind
from sigpipe.io.profile_folder import ProfileError, profile_names, read_profile
from sigpipe.objects.acquisition.profile import Profile


def listed_profiles() -> list[ListedProfile]:
    """The profiles: the field profiles (the records folder's, as sigpipe's profile_names lists
    them), then the synthetic ones (the drawings that made their records), each by name."""
    fields = profile_names(RECORDS_DIR) if RECORDS_DIR.is_dir() else []
    drawings = profile_names(MODELING_DIR) if MODELING_DIR.is_dir() else []
    return [
        *(ListedProfile(name=name, record_kind="field") for name in fields),
        *(
            ListedProfile(name=name, record_kind="synthetic")
            for name in drawings
            if (MODELING_DIR / name / RECORDS_FOLDER).is_dir()
        ),
    ]


def record_kinds() -> dict[str, RecordKind | None]:
    """The kind of the records of each listed profile, by its name, in the listing's order: None
    where a field profile and a synthetic one both have the name, which profile_folder refuses."""
    kinds: dict[str, RecordKind | None] = {}
    for profile in listed_profiles():
        kinds[profile.name] = None if profile.name in kinds else profile.record_kind
    return kinds


def profile_folder(name: str) -> Path:
    """The folder of profile `name`: a field profile's in the records folder, a synthetic one's
    in its drawing's folder. sigpipe's ProfileError where no profile has that name, or where a
    field profile and a synthetic one both have it."""
    kinds = record_kinds()
    if name not in kinds:
        available = ", ".join(kinds) or "none"
        raise ProfileError(f"Unknown profile '{name}'. Available profiles: {available}.")
    match kinds[name]:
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
        held = _PROFILES[folder] = (listing, read_profile(folder, name))
    return folder, held[1]
