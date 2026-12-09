"""The profiles PAC's processing pages read (masw.io.profiles): the field profiles of the records
folder and the synthetic ones its drawings made, each found by its name alone and listed with its
records; a name both hold, or none, refused."""

import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from masw.api.main import app
from masw.io.drawings import RECORDS_FOLDER
from masw.io.paths import RECORDS_DIR
from masw.io.profiles import load_profile, profile_folder, records_by_profile
from sigpipe.io.profile_folder import ProfileError

client = TestClient(app)


def _synthetic(modeling_folder: Path, name: str) -> Path:
    """Drawing `name`'s records: a copy of the field profile shots."""
    folder = modeling_folder / name / RECORDS_FOLDER
    shutil.copytree(RECORDS_DIR / "shots", folder)
    return folder


def test_a_field_profile_is_found_in_the_records_folder() -> None:
    assert profile_folder("shots") == RECORDS_DIR / "shots"
    assert load_profile("shots")[1].name == "shots"
    assert client.get("/acquisitions/shots").json()["name"] == "shots"


def test_a_synthetic_profile_is_found_in_its_drawings_folder_named_as_the_drawing(
    modeling_folder: Path,
) -> None:
    folder = _synthetic(modeling_folder, "made")

    path, profile = load_profile("made")

    assert profile_folder("made") == path == folder and profile.name == "made"
    assert client.get("/acquisitions/made").json()["name"] == "made"


def test_a_name_both_hold_is_refused_its_records_none(modeling_folder: Path) -> None:
    _synthetic(modeling_folder, "shots")
    assert records_by_profile()["shots"] is None
    said = "both a field profile and a drawing's synthetic records: rename one"
    with pytest.raises(ProfileError, match=said):
        profile_folder("shots")
    reply = client.get("/acquisitions/shots")
    assert reply.status_code == 404 and said in reply.json()["detail"]


def test_a_name_no_profile_has_is_refused_naming_the_profiles(modeling_folder: Path) -> None:
    _synthetic(modeling_folder, "made")
    (modeling_folder / "drawn").mkdir()  # a drawing whose records are not made
    for name in ("missing", "drawn", "../records", "made/records"):
        with pytest.raises(ProfileError) as refused:
            profile_folder(name)
        said = f"Unknown profile '{name}'. Available profiles: noise, shots, made."
        assert str(refused.value) == said


def test_the_profiles_are_listed_with_their_records(modeling_folder: Path) -> None:
    _synthetic(modeling_folder, "made")
    _synthetic(modeling_folder, "another")
    (modeling_folder / "drawn").mkdir()

    assert client.get("/profiles").json() == [
        {"name": "noise", "records": "field"},
        {"name": "shots", "records": "field"},
        {"name": "another", "records": "synthetic"},
        {"name": "made", "records": "synthetic"},
    ]
    assert records_by_profile() == {
        "noise": "field",
        "shots": "field",
        "another": "synthetic",
        "made": "synthetic",
    }
